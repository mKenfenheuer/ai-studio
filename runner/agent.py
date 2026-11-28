"""The runner agent.

Connects OUTBOUND to the controller and holds the socket open. That direction
matters: GPU boxes routinely sit behind NAT, on a laptop's wifi, or inside a
container with no routable address. Dialing out means a runner needs no inbound
port, no fixed IP and no firewall rule -- it only needs to reach the controller.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

import httpx
import websockets

from . import artifacts, capabilities, checkpoints, inference, native, shared
from . import limits as gpu_limits
from .jobs import (evaluate, export_gguf, generate_data, lora_llm, scratch_llm, upload, vision_cls)

HEARTBEAT_S = 15
LIVENESS_FILE = os.environ.get("AI_STUDIO_LIVENESS", "/tmp/ai-studio-runner.alive")
RECONNECT_MIN_S = 2
# Ten, not thirty. The backoff exists so a runner does not hammer a
# controller that is gone; it is not a reason to stay dark for half a minute
# after one that came back. A controller restart takes a few seconds, and the
# old ceiling meant the studio showed "no machines are connected" for up to
# thirty of them afterwards -- one connection attempt every ten seconds to a
# machine on the same network costs nothing to weigh against that.
RECONNECT_MAX_S = 10

def _sane_max_len(tok) -> int | None:
    """The tokenizer's own context limit, when it states a believable one.

    Many publish `model_max_length` as a sentinel the size of a 64-bit int,
    which is not a context length and must not be shown to anybody as one.
    """
    n = getattr(tok, "model_max_length", None)
    return int(n) if isinstance(n, int) and 0 < n <= 1_000_000 else None


JOB_HANDLERS = {
    "finetune_llm": lora_llm.run,
    "pretrain_llm": scratch_llm.run,
    # Writing a dataset with a model is a GPU job of hours that wants
    # progress, logs and a stop button, so it is a job like the others rather
    # than a script bolted to the side.
    "generate_dataset": generate_data.run,
    # Same reasoning: scoring ten models on fifty prompts is an hour of GPU
    # time, and it belongs in the queue with everything else competing for
    # the same card.
    "evaluate": evaluate.run,
    # The first trainer that reads pictures. Its imports are lazy, so a
    # machine without an image library still starts and reports that it
    # cannot take this kind of work rather than failing to import at all.
    "finetune_vision_cls": vision_cls.run,
    # Merging is no longer a job: a fine-tune merges its own adapter as the
    # last step of the run that produced it, while the base is still in
    # memory. See runner/jobs/merge.py, now a library.
    # Sending a model to Hugging Face: no GPU, but twenty minutes of network
    # and every bit as much in need of a progress bar and a stop button.
    "upload": upload.run,
    # Turning a finished model into the one file everything outside this
    # studio wants. No GPU: it reads tensors and writes a smaller file, so it
    # belongs on whichever machine is free.
    "export_gguf": export_gguf.run,
}


# How long a force stop waits for the job to end politely before ending the
# whole process. Long enough for a run that is merely between steps to save and
# exit; short enough that somebody who pressed "force" is not left watching.
FORCE_GRACE_S = 20


class JobContext:
    """Handed to a training job so it can report progress.

    The job runs in a worker thread; the websocket lives on the event loop.
    Messages cross that boundary through a thread-safe queue, which the loop
    drains. No asyncio primitives are touched from the training thread.
    """

    def __init__(self, job_id: str, outbox: queue.Queue, workdir: str,
                 caps: dict, hf_token: str | None,
                 controller_url: str = "", runner_token: str = "",
                 limits: dict | None = None):
        self.job_id = job_id
        self.workdir = workdir
        self.capabilities = caps
        self.hf_token = hf_token
        # How much of the card this run may use. The memory share is applied to
        # the whole process before the job starts; the compute share is a duty
        # cycle the training loop honours itself, which is what the throttle is
        # for. Both are explained in runner/limits.py.
        self.limits = gpu_limits.clean(limits)
        self.throttle = gpu_limits.Throttle(self.limits)
        # A job that generates data has to load a finished model, which means
        # fetching it from the controller exactly as the playground does.
        self.controller_url = controller_url
        self.runner_token = runner_token
        self._outbox = outbox
        self._cancel = threading.Event()
        self.preempted = False
        # Set alongside the cancel flag, never after it: a training loop that
        # reads "should I stop" and "should I keep it" as two separate events
        # can see the first before the second is written, and quietly throw
        # away a model the user asked to keep. Written first, read second.
        self._save_on_stop = False
        self._last_metric_step = -1

    def cancel(self, save: bool = False) -> None:
        self._save_on_stop = bool(save)
        self._cancel.set()

    def preempt(self) -> None:
        """Stop, keeping the checkpoints, so the run continues on another machine.

        Not a cancel: a cancelled run is over (and, saved, ends with a partial
        model). A preempted one is paused -- the studio puts it back in the queue
        and the next machine carries on from its last checkpoint. Used when a
        rented GPU has to be given back mid-run: the day's budget, its maximum
        lifetime.
        """
        self.preempted = True
        self._save_on_stop = False
        self._cancel.set()

    def should_cancel(self) -> bool:
        return self._cancel.is_set()

    def should_save(self) -> bool:
        """Whether a stop was asked to keep the half-trained model."""
        return self._save_on_stop

    def _put(self, msg: dict) -> None:
        msg["job_id"] = self.job_id
        self._outbox.put(msg)

    def log(self, line: str, level: str = "info") -> None:
        for part in str(line).splitlines() or [""]:
            self._put({"type": "job_log", "level": level, "line": part})

    def metric(self, step: int, data: dict) -> None:
        self._put({"type": "job_metric", "step": step,
                   "data": {k: v for k, v in data.items() if v is not None}})

    def progress(self, step: int, total: int, stage: str = "") -> None:
        self._put({"type": "job_progress", "step": step, "total": total, "stage": stage})

    def emit_meta(self, meta: dict) -> None:
        self._put({"type": "job_meta", "meta": meta})

    def sample(self, step: int, kind: str = "text", text: str = "",
               prompt: str = "", path: str | None = None,
               caption: str = "") -> None:
        """Show something the model produced, in the panel on the run page.

        Text goes straight through. Anything else -- a grid of what a
        classifier got wrong, a clip a speech model produced -- is a file,
        put in the studio's store first under this run's name and then
        announced by id; the page draws it by kind. The upload is small and
        synchronous, and a failure to store it is logged rather than raised:
        a sample is a courtesy, and a run must not die of one.
        """
        meta: dict = {"step": int(step), "kind": kind, "text": text,
                      "prompt": prompt, "caption": caption}
        if path:
            try:
                with open(path, "rb") as fh:
                    r = httpx.post(
                        "%s/api/assets/from-runner/%s/sample"
                        % (self.controller_url, self.job_id),
                        files={"file": (os.path.basename(path), fh)},
                        headers={"X-Runner-Token": self.runner_token},
                        timeout=120.0)
                r.raise_for_status()
                meta["asset_id"] = r.json().get("id", "")
            except Exception as e:  # noqa: BLE001 - see the docstring
                self.log("Could not store a sample to show (%s)." % e, "warn")
                return
        self.emit_meta({"sample": meta})


class Runner:
    def __init__(self, controller_url: str, token: str, name: str | None = None,
                 runner_id: str | None = None):
        self.controller_url = controller_url.rstrip("/")
        self.token = token
        self.name = name or capabilities.platform.node()
        self.runner_id = runner_id or self._stable_id()
        self.caps: dict = {}
        self.outbox: queue.Queue = queue.Queue()
        self.current: JobContext | None = None
        self._busy = threading.Lock()
        # Serving a finished model is a second job this runner does. It shares
        # the GPU with training, so it is deliberately kept out of the way of
        # a run in progress rather than competing with it for memory.
        self.host: inference.ModelHost | None = None
        self.generating = False
        self.generating_since = 0.0
        # What this machine's own configuration says it may give. The
        # controller may narrow it further and says so on connect; until it
        # does, this is what holds -- so a machine that is lent out on
        # conditions keeps them even against a controller that has never
        # heard of it.
        self.limits = gpu_limits.from_env()
        # Tokenizers, kept between requests. A few megabytes each, and the
        # alternative is downloading one every time somebody adjusts a
        # context length on the review step.
        self._tokenizers: dict = {}
        # llama-server and whisper-server processes, served as they are (see
        # runner/native.py). Separate from `host` on purpose: they answer
        # requests side by side, each in its own process, rather than one
        # message at a time through this one.
        self.native = native.NativeHost(self.outbox.put, self.controller_url,
                                        self.token)

    # Runs that never touch the card. Stopping somebody's voice assistant to
    # upload a model or to have a hosted model write a dataset would be a
    # price paid for nothing.
    _NO_CARD_KINDS = ("upload", "generate_dataset", "export_gguf")

    def _needs_card(self, job: Any) -> bool:
        kind = job.get("kind") if isinstance(job, dict) else getattr(job, "kind", None)
        return kind not in self._NO_CARD_KINDS

    def _probe(self) -> dict:
        """The capability report, measured in a process of its own.

        The probe benchmarks the card with torch, and a process that has
        touched the card through torch keeps a CUDA context on it until it
        exits -- a few hundred MiB that this agent would then hold for good,
        doing nothing. On a 24 GB card nobody notices. On a 6 GB card holding
        a language model, a speech model and a recogniser (runner/native.py)
        it is the difference between all three fitting and one of them
        falling back to the processor. A job that needs the card still opens
        its own context when it starts; an idle runner holds none.

        Falls back to probing here when the subprocess cannot report, so a
        machine is never left without capabilities.
        """
        caps = None
        if os.environ.get("AI_STUDIO_PROBE_IN_PROCESS", "").strip() not in ("1", "true"):
            out = Path(tempfile.mkstemp(prefix="ai-studio-probe-", suffix=".json")[1])
            try:
                proc = subprocess.run(
                    [sys.executable, "-m", "runner", "--probe-only",
                     "--probe-out", str(out)],
                    timeout=1800, cwd=str(Path(__file__).resolve().parent.parent))
                if proc.returncode == 0 and out.stat().st_size:
                    caps = json.loads(out.read_text(encoding="utf-8"))
            except (OSError, ValueError, subprocess.TimeoutExpired) as e:
                print("[runner] the probe in its own process failed (%s); "
                      "probing here instead" % type(e).__name__)
            finally:
                out.unlink(missing_ok=True)
        if not caps:
            caps = capabilities.probe()
        try:
            caps["native"] = native.available()
        except Exception as e:  # noqa: BLE001 - never lose the capabilities
            caps["native"] = {"error": str(e)[:200]}
        return caps

    def _stable_id(self) -> str:
        """Reuse the same identity across restarts so the controller shows one
        runner reconnecting, not a new stranger every time the process bounces."""
        state = Path(os.environ.get("AI_STUDIO_RUNNER_STATE",
                                    Path.home() / ".ai-studio-runner-id"))
        try:
            if state.exists():
                return state.read_text(encoding="utf-8").strip()
            rid = "run_" + uuid.uuid4().hex[:12]
            state.parent.mkdir(parents=True, exist_ok=True)
            state.write_text(rid, encoding="utf-8")
            return rid
        except OSError:
            return "run_" + uuid.uuid4().hex[:12]

    # ------------------------------------------------------------------
    @property
    def ws_url(self) -> str:
        base = self.controller_url.replace("https://", "wss://").replace("http://", "ws://")
        return base + "/api/runner/ws"

    async def start(self) -> None:
        if dropped := checkpoints.prune():
            print("[runner] forgot %d checkpoint(s) nobody came back for: %s"
                  % (len(dropped), ", ".join(dropped)))
        print("[runner] probing hardware, this takes a moment...")
        self.caps = await asyncio.get_event_loop().run_in_executor(None, self._probe)
        print("[runner] %s | %s | %s" % (
            self.caps.get("device_name"), self.caps.get("backend"),
            self.caps.get("arch") or "-"))
        for w in self.caps.get("warnings", []):
            print("[runner] note: %s" % w)
        self.host = inference.host_for(self.controller_url, self.token, self.caps)

        backoff = RECONNECT_MIN_S
        while True:
            try:
                await self._session()
                backoff = RECONNECT_MIN_S
            except (OSError, websockets.WebSocketException) as e:
                print("[runner] disconnected (%s); retrying in %ss" % (type(e).__name__, backoff))
            except Exception as e:  # noqa: BLE001 - never let the agent die
                print("[runner] unexpected error: %r; retrying in %ss" % (e, backoff))
            # Also while reconnecting, not only while connected. The liveness
            # file answers "is this process alive", and a runner between
            # sockets is very much alive -- usually it is halfway through a
            # merge, which is exactly why the socket dropped. Touched only in
            # the heartbeat, the file went stale after two minutes of
            # reconnecting and the container reported unhealthy for a machine
            # doing the most useful work on the box.
            self._touch_liveness()
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, RECONNECT_MAX_S)

    async def _session(self) -> None:
        # Ninety seconds to answer a ping, not twenty. A runner is not a web
        # browser: it is the machine doing the work, and the work is a merge
        # writing fourteen gigabytes or a training step that owns every core.
        # When the box is oversubscribed -- one runner training on the GPU, one
        # merging on the CPU, four cores between them -- this event loop can go
        # twenty seconds without a time slice while nothing at all is wrong.
        # The old timeout read that as a dead connection and reconnected, on
        # both ends, every couple of minutes for the length of the job.
        #
        # A genuinely lost machine is still noticed: silence past that shows it
        # offline, and the scheduler stops handing it work.
        async with websockets.connect(self.ws_url, max_size=8 * 1024 * 1024,
                                      ping_interval=30, ping_timeout=90,
                                      close_timeout=10) as ws:
            await ws.send(json.dumps({
                "type": "register",
                "token": self.token,
                "runner_id": self.runner_id,
                "name": self.name,
                "capabilities": self.caps,
                # Which interrupted runs this machine can carry on. Sent on
                # every connect, because the controller has no other way to
                # know: a checkpoint is a directory on this disk, and sending
                # the work to a machine that does not have it means starting
                # from noise.
                "checkpoints": checkpoints.list_ids(),
                # With their steps, so a run the controller gave up waiting
                # for can be handed back before it is sent somewhere else.
                "checkpoint_detail": checkpoints.describe(),
                # And what it is training right now, which on a fresh start is
                # nothing. The controller needs this at connect time, not at
                # the next heartbeat: a container that restarts and dials back
                # in within the heartbeat deadline is never silent long enough
                # to be noticed any other way, and its job would sit marked
                # "running" on a machine that has forgotten it.
                "busy": self.current is not None,
                "job_id": self.current.job_id if self.current else None,
            }))
            first = json.loads(await ws.recv())
            if first.get("type") == "error":
                print("[runner] controller rejected us: %s" % first.get("message"))
                raise SystemExit(1)
            if note := shared.confirm(first.get("share")):
                print(note)
            print("[runner] connected to %s as %s" % (self.controller_url, self.runner_id))
            self._touch_liveness()

            await asyncio.gather(
                self._recv_loop(ws),
                self._send_loop(ws),
                self._heartbeat(ws),
            )

    async def _recv_loop(self, ws) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            kind = msg.get("type")
            if kind == "job_assign":
                self._start_job(msg["job"])
            elif kind == "job_cancel":
                if self.current and self.current.job_id == msg.get("job_id"):
                    self.current.cancel(save=bool(msg.get("save")))
            elif kind == "job_preempt":
                if self.current and self.current.job_id == msg.get("job_id"):
                    self.current.preempt()
            elif kind == "checkpoint_upload":
                # Off the socket thread: a checkpoint is tens of megabytes to
                # gigabytes, and the socket has heartbeats to answer meanwhile.
                threading.Thread(target=self._upload_checkpoint,
                                 args=(msg.get("job_id") or "",), daemon=True,
                                 name="checkpoint-upload").start()
            elif kind == "job_kill":
                # Off the socket thread: this blocks, and may end the process.
                threading.Thread(target=self._force_kill,
                                 args=(msg.get("job_id"),), daemon=True,
                                 name="force-kill").start()
            elif kind == "limits":
                # Sent on connect and whenever somebody changes it. Applied to
                # the next job rather than the running one: taking memory away
                # from a run that was sized for it is how you turn a setting
                # into a crash four hours in.
                self.limits = gpu_limits.clean(msg.get("limits"))
                if note := gpu_limits.describe(self.limits):
                    print("[runner] this machine may use %s" % note)
            elif kind == "reprobe":
                self.caps = await asyncio.get_event_loop().run_in_executor(
                    None, self._probe)
                self.outbox.put({"type": "capabilities", "capabilities": self.caps})
            elif kind == "tokenize":
                # How many tokens these rows actually are, with the tokenizer
                # the run will use. The controller has no tokenizer and cannot
                # have one -- it installs four pure-Python packages on purpose
                # -- so it has been estimating at four characters a token,
                # which is out by a third on code and much worse on a language
                # that does not put spaces between words. It is the number
                # that decides whether the end of every long example is
                # silently cut off, so it is worth asking somebody who knows.
                threading.Thread(target=self._tokenize, args=(msg,),
                                 daemon=True, name="tokenize").start()
            elif kind == "classify":
                # One picture, every label with its probability. Off the
                # socket thread for the same reason tokenize is: the first
                # call fetches the model.
                threading.Thread(target=self._classify, args=(msg,),
                                 daemon=True, name="classify").start()
            elif kind == "preload":
                # Put a model on the card and keep it there. Off the socket
                # thread: this fetches gigabytes and then loads them, and a
                # socket that stops reading for four minutes is a socket the
                # controller decides is dead.
                threading.Thread(target=self._preload, args=(msg,), daemon=True,
                                 name="preload-%s" % msg.get("deployment_id")).start()
            elif kind == "generate":
                self._start_generation(msg)
            elif kind == "native_start":
                # A server to hold, as the Home Assistant apps hold theirs.
                # Off the socket thread: it downloads gigabytes, then loads.
                if self.current is not None and self._needs_card(self.current):
                    spec = msg.get("spec") or {}
                    self.outbox.put({
                        "type": "deployment_state",
                        "deployment_id": msg.get("deployment_id"),
                        "job_id": spec.get("key"), "state": "pending",
                        "detail": "This machine is training. The server "
                                  "starts when the run is over."})
                else:
                    msg.setdefault("spec", {}).setdefault(
                        "hf_token", os.environ.get("HF_TOKEN") or None)
                    threading.Thread(target=self.native.start, args=(msg,),
                                     daemon=True, name="native-start").start()
            elif kind == "native_stop":
                threading.Thread(target=self.native.stop,
                                 args=(msg.get("key") or "",), daemon=True,
                                 name="native-stop").start()
            elif kind == "native_http":
                self.native.http(msg)
            elif kind == "native_http_cancel":
                self.native.cancel(msg.get("request_id") or "")
            elif kind == "generate_cancel":
                if self.host:
                    self.host.cancel()
            elif kind == "unload_model":
                if self.host and not self.generating:
                    self.host.unload(msg.get("job_id"))
            elif kind == "purge_model":
                # The run was deleted. Drop the cached copy so the disk space
                # actually comes back, and let go of it first if it happens to
                # be the model currently loaded. Its checkpoint goes too --
                # keeping the ability to resume a run that no longer exists
                # would be several gigabytes held for nothing.
                if gone := msg.get("job_id"):
                    if self.host:
                        self.host.unload(gone)
                    inference.clear_cache(gone)
                checkpoints.discard(msg.get("job_id") or "")
            elif kind == "discard_checkpoint":
                checkpoints.discard(msg.get("job_id") or "")

    def _classify(self, msg: dict) -> None:
        rid = msg.get("request_id")
        try:
            from runner import classify as clf
            out = clf.classify(self.controller_url, self.token,
                               msg.get("job_id") or "", msg.get("image_b64") or "",
                               top=int(msg.get("top") or 5))
            self.outbox.put({"type": "classify_done", "request_id": rid,
                             "runner": self.name, **out})
        except Exception as e:  # noqa: BLE001 - any failure is the answer
            self.outbox.put({"type": "classify_error", "request_id": rid,
                             "error": _friendly_error(e)})

    def _tokenize(self, msg: dict) -> None:
        """Count the tokens in some texts, with a named tokenizer.

        No GPU and no model weights: a tokenizer is a few megabytes of JSON,
        so a CPU-only runner answers this as well as a card does. Off the
        socket thread because the first call for a given tokenizer downloads
        it, and a socket that stops reading for ten seconds looks like a
        machine that has gone away.
        """
        rid = msg.get("request_id")
        try:
            from transformers import AutoTokenizer
            name = msg.get("tokenizer") or ""
            tok = self._tokenizers.get(name)
            if tok is None:
                tok = AutoTokenizer.from_pretrained(
                    name, token=os.environ.get("HF_TOKEN") or None,
                    trust_remote_code=False)
                # A handful, kept: somebody checking three candidate models
                # against one dataset should not download each twice.
                if len(self._tokenizers) > 3:
                    self._tokenizers.clear()
                self._tokenizers[name] = tok
            texts = [t for t in (msg.get("texts") or []) if isinstance(t, str)]
            lengths = [len(ids) for ids in
                       tok(texts, add_special_tokens=True,
                           truncation=False)["input_ids"]] if texts else []
            self.outbox.put({"type": "tokenize_done", "request_id": rid,
                             "lengths": lengths,
                             "model_max_length": _sane_max_len(tok)})
        except Exception as e:  # noqa: BLE001 - any failure is the answer
            self.outbox.put({"type": "tokenize_error", "request_id": rid,
                             "error": str(e)[:300]})

    async def _send_loop(self, ws) -> None:
        """Drain the training thread's outbox onto the socket.

        A bare blocking `outbox.get()` in an executor would never return when
        this task is cancelled on disconnect, stranding one pool thread per
        reconnect until the pool is exhausted. Polling with a timeout gives
        cancellation a place to land.
        """
        loop = asyncio.get_event_loop()

        def _next():
            try:
                return self.outbox.get(timeout=0.5)
            except queue.Empty:
                return None

        while True:
            msg = await loop.run_in_executor(None, _next)
            if msg is None:
                continue
            try:
                await ws.send(json.dumps(msg))
            except Exception:
                # The socket died with this message already off the queue.
                # Without this it is simply gone -- which is how restarting
                # the controller during a run punched a single-step hole in
                # that run's loss curve, found by counting the rows rather
                # than by anything going wrong at the time.
                #
                # Re-queued at the tail, so it can arrive after messages that
                # were produced later. Harmless here: metrics are stored
                # against their own step number, and log lines carry their own
                # timestamp, so neither depends on arrival order.
                self.outbox.put(msg)
                raise

    async def _heartbeat(self, ws) -> None:
        while True:
            await asyncio.sleep(HEARTBEAT_S)
            # What this machine is holding, so the controller can send a
            # conversation to the runner that already has the model instead of
            # to the one that happened to train it. `loaded` is on the card and
            # answers immediately; `cached` is on disk and needs no network.
            # Nothing is unloaded on a timer: a model stays until the card
            # needs the room, because throwing it away is what made the
            # playground slow.
            await ws.send(json.dumps({
                "type": "heartbeat",
                "busy": self.current is not None,
                "job_id": self.current.job_id if self.current else None,
                "loaded": (self.host.loaded_ids() if self.host else [])
                          + self.native.keys(),
                # Which of those are here because somebody deployed them, as
                # opposed to being left over from a conversation. The
                # controller reconciles against this: anything it believes is
                # deployed and this list does not mention is put back. A
                # native server is only ever here because it was deployed.
                "pinned": (self.host.pinned_ids() if self.host else [])
                          + self.native.keys(),
                # How each native server is running: on the card or not, and
                # what it costs there.
                "native": self.native.describe(),
                "cached": artifacts.cached_ids(),
                "disk": artifacts.usage(),
                "checkpoints": checkpoints.list_ids(),
                # What each one is and what it costs to keep. The ids alone
                # were enough to route a resume, and told nobody that this
                # machine is holding forty gigabytes of snapshots for runs
                # that finished a fortnight ago.
                "checkpoint_detail": checkpoints.describe(),
            }))
            self._touch_liveness()

    @staticmethod
    def _touch_liveness() -> None:
        """Record that the agent is alive and connected.

        The container healthcheck reads this file's age instead of importing
        torch and opening a second HIP context. Initialising the GPU again
        every 60s, while the agent already holds it, is both wasteful and
        unreliable on consumer cards -- it reports 'unhealthy' for a runner
        that is training perfectly well.
        """
        try:
            Path(LIVENESS_FILE).write_text(str(int(time.time())), encoding="utf-8")
        except OSError:
            pass

    # ------------------------------------------------------------------
    def _start_job(self, job: dict) -> None:
        if self.current is not None:
            self.outbox.put({"type": "job_rejected", "job_id": job["id"],
                             "reason": "runner already busy",
                             "current_job": self.current.job_id})
            return
        if self.host and not self.generating:
            # A model kept resident for the playground is holding VRAM the run
            # about to start has been sized to use. Letting both sit on the
            # card is how a plan that fitted becomes an out-of-memory crash
            # two minutes in.
            #
            # Done whether or not one is resident: with nothing loaded this
            # still collects and returns what an earlier run left behind, and
            # the run about to start was sized against an empty card.
            #
            # Everything, not the least recently used one: a training run is
            # the single case where the whole card is wanted, and it is the
            # reason the playground is allowed to keep models otherwise.
            # `force` takes deployed models too, for the same reason -- the run
            # was sized against an empty card. The controller notices the
            # deployment is gone and puts it back when the run is over.
            self.host.unload_all(force=True)
        if self._needs_card(job):
            # The native servers too, for the same reason, and back the same
            # way: the controller sees them gone from the heartbeat and starts
            # them again when the run is over. A machine reserved for serving
            # is never sent a run, which is how a voice assistant stays up.
            self.native.stop_all("Stopped while this machine trains; it "
                                 "starts again when the run is over.")
        workdir = tempfile.mkdtemp(prefix="aistudio_%s_" % job["id"])
        # Trailing `or None` is required, not decorative: docker-compose renders
        # an unset HF_TOKEN as an empty string, and passing "" to huggingface_hub
        # builds the header "Bearer " and fails every download with
        # "Illegal header value". Absent must mean None, not "".
        token = (job.get("hf_token") or os.environ.get("HF_TOKEN") or "").strip() or None
        ctx = JobContext(job["id"], self.outbox, workdir, self.caps, token,
                         self.controller_url, self.token, self.limits)
        ctx.kind = job.get("kind")
        self.current = ctx
        threading.Thread(target=self._run_job, args=(job, ctx, workdir),
                         daemon=True, name="job-%s" % job["id"]).start()

    # ------------------------------------------------------------ chat
    def _start_generation(self, msg: dict) -> None:
        rid = msg.get("request_id")
        if self.current is not None:
            self.outbox.put({
                "type": "generate_error", "request_id": rid,
                "error": "This machine is training right now. Wait for the run "
                         "to finish, or use another machine.",
            })
            return
        if self.generating:
            # How long, not just "busy". This machine answers one message at a
            # time and a long reply takes minutes on it, so "still answering"
            # without a number reads as a hang rather than as a queue.
            waited = int(time.time() - (self.generating_since or time.time()))
            self.outbox.put({
                "type": "generate_error", "request_id": rid,
                "error": "This machine is still writing the previous reply "
                         "(%ds so far). It answers one message at a time; wait "
                         "for it, or press Stop on that one." % waited,
            })
            return
        self.generating = True
        self.generating_since = time.time()
        threading.Thread(target=self._generate, args=(msg,), daemon=True,
                         name="gen-%s" % rid).start()

    def _preload(self, msg: dict) -> None:
        """Load a model and hold it, reporting each stage as it happens.

        A deployment is minutes of fetching and loading and there is a person
        watching it, so this says where it has got to rather than going quiet
        and then announcing an outcome. The states it reports are the ones the
        controller stores: loading, then ready or failed.
        """
        did = msg.get("deployment_id")
        spec = msg.get("spec") or {}
        spec.setdefault("hf_token", os.environ.get("HF_TOKEN") or None)
        job_id = spec.get("job_id") or ""
        started = time.time()

        def say(state: str, detail: str) -> None:
            self.outbox.put({"type": "deployment_state", "deployment_id": did,
                             "job_id": job_id, "state": state, "detail": detail,
                             "load_s": round(time.time() - started, 1)})

        if self.current is not None:
            say("failed", "This machine is training right now. Deploy to it "
                          "once the run has finished, or reserve it for "
                          "serving so runs stop being sent here.")
            return
        if not self.host:
            say("failed", "This machine has no model host -- it is not one "
                          "that can serve.")
            return
        if self.caps.get("backend") == "cpu" and not self.caps.get("cpu_serving"):
            # A deployment outlives the setting that allowed it. The lab's
            # was made while this runner served in 4-bit; switched to llama.cpp
            # on an image whose server could not start, it fell back to
            # float32 and the reconciler put the Mistral-7B back -- 28.7 of
            # the box's 31.5 GB, with no swap and the controller beside it.
            say("failed", "This machine has no card and is not set to serve "
                          "models compressed (AI_STUDIO_CPU_QUANTIZATION), so "
                          "holding one would take four bytes a parameter. "
                          "Check its warnings on the Machines page.")
            return
        say("loading", "Fetching and loading the model.")
        try:
            self.host.ensure_loaded(spec, lambda line: say("loading", line))
            # Pinned after the load, not before: a failed load that left a pin
            # behind would protect a model that is not on the card from an
            # eviction that would never happen to it.
            self.host.pin(job_id)
            say("ready", "On the card, and held there.")
        except Exception as e:  # noqa: BLE001 - the reason is the whole point
            self.host.unpin(job_id)
            say("failed", _friendly_error(e))

    def _generate(self, msg: dict) -> None:
        rid = msg.get("request_id")
        spec = msg.get("spec") or {}
        spec.setdefault("hf_token", os.environ.get("HF_TOKEN") or None)

        def log(line: str) -> None:
            self.outbox.put({"type": "generate_status", "request_id": rid,
                             "status": line})

        def on_token(delta: str, channel: str = "content") -> None:
            # Which half of the reply this belongs to, decided by the runner
            # where the format is known. The browser shows a model's working
            # in the reasoning panel from the first token rather than typing
            # it into the answer and taking it back at the end.
            self.outbox.put({"type": "generate_delta", "request_id": rid,
                             "delta": delta, "channel": channel})

        try:
            messages = msg.get("messages")
            if not messages:
                messages = [{"role": "user", "content": msg.get("prompt", "")}]
            result = self.host.generate(spec, messages,
                                        msg.get("params") or {}, on_token, log)
            if result.get("off_template"):
                # Not an error -- the answer is complete and was kept. But a
                # model that closes its reasoning block twice learned to from
                # somewhere, and that somewhere is its training data.
                print("[runner] %s left its reasoning format and was cut short; "
                      "check the dataset for reasoning fields containing their "
                      "own </think> tags." % spec.get("job_id"), flush=True)
            # `job_id` is on the frame as well as inside the spec because the
            # controller files what the reply cost against the run, and had to
            # guess which run that was from a request id it may no longer be
            # holding.
            self.outbox.put({"type": "generate_done", "request_id": rid,
                             "job_id": spec.get("job_id"), **result})
        except Exception as e:  # noqa: BLE001
            # A chat is deliberately never written down, which until now meant
            # a failed one left nothing at all behind: the reader got a
            # sentence and everybody else got a 502 with no traceback, no
            # sizes, and no way to tell an out-of-memory from a broken
            # template. The reply still is not stored -- the *failure* is.
            facts = {}
            try:
                facts = self.host.diagnostics() if self.host else {}
            except Exception:  # noqa: BLE001 - never fail while failing
                pass
            trace = traceback.format_exc()
            print("[runner] generation failed (%s): %s" % (
                ", ".join("%s=%s" % kv for kv in sorted(facts.items())) or "-", e))
            print(trace[-2000:], flush=True)
            self.outbox.put({"type": "generate_error", "request_id": rid,
                             "job_id": spec.get("job_id"),
                             "error": _friendly_error(e, "serve"),
                             "detail": ("%s: %s" % (type(e).__name__, e))[:400],
                             # Set only by a failure that is the request's
                             # fault rather than the machine's -- see
                             # inference.ContextTooLong -- so the API can
                             # answer it as one.
                             "code": getattr(e, "code", None),
                             "diagnostics": facts})
        finally:
            self.generating = False

    def _force_kill(self, job_id: str) -> None:
        """Stop a job that will not stop being asked.

        Cancelling is cooperative: the trainer checks `should_cancel` between
        steps, which is right, because a step that is allowed to finish leaves
        a model worth keeping. It only works while steps finish. A run wedged
        *inside* one -- a model too large for the card, spilling to host memory
        with the allocator at 99% -- never reaches the check, so the button did
        nothing and went on doing nothing, twice.

        Python cannot kill a thread. The honest option is to end the process:
        one job runs per runner, the container is restarted by the supervisor
        within seconds, and everything it had in flight is lost. That is what
        force means, and it is why it is a separate button.

        The controller has already written the job off by the time this
        arrives, so nothing here needs to report anything -- and nothing here
        could, since the socket goes with the process.
        """
        ctx = self.current
        if ctx and ctx.job_id == job_id:
            # Ask nicely first and give it a moment. A run between steps stops
            # on its own, keeps whatever it was told to keep, and the process
            # survives -- which is much better than restarting it.
            ctx.cancel(save=False)
        deadline = time.time() + FORCE_GRACE_S
        while time.time() < deadline:
            if self.current is None or self.current.job_id != job_id:
                print("[runner] force stop: the job ended on its own.", flush=True)
                return
            time.sleep(0.5)
        print("[runner] force stop: job %s did not respond in %ds, so this "
              "runner is restarting to end it. Anything in flight is lost."
              % (job_id, FORCE_GRACE_S), flush=True)
        # Flushed, then straight out. sys.exit only raises in this thread, and
        # this thread is not the one that is stuck.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(9)

    def _run_job(self, job: dict, ctx: JobContext, workdir: str) -> None:
        jid = job["id"]
        try:
            if (held := job.get("checkpoint")) and not checkpoints.peek(jid):
                self._fetch_checkpoint(jid, held, ctx)
            # The step this attempt begins at travels with the "started"
            # message, before any of the heavy machinery is imported. The
            # controller uses it to decide whether the measurements already on
            # the chart describe this run or an abandoned one, and it has to
            # know that before the first new metric arrives.
            state = checkpoints.peek(jid) or {}
            self.outbox.put({"type": "job_started", "job_id": jid,
                             "resume_step": int(state.get("step") or 0)})
            # Before any of it: a run that has been told to use part of a card
            # has to be confined to that part before it allocates anything.
            if note := gpu_limits.apply_memory(ctx.limits):
                ctx.log(note)
            if ctx.throttle.active:
                ctx.log("This machine is set to use about %d%% of its card's "
                        "time, so the run pauses between steps and takes "
                        "roughly %.1fx as long."
                        % (ctx.throttle.pct, 100.0 / ctx.throttle.pct))
            handler = JOB_HANDLERS.get(job["kind"])
            if handler is None:
                raise ValueError("this runner cannot handle job type %r" % job["kind"])
            result = handler(job["config"], ctx)

            # One run can leave two things now: a fine-tune keeps the merged
            # model *and* the adapter it was merged from. The merged model
            # travels under no kind at all -- it is the primary artifact, the
            # one every existing reader on the controller already expects.
            paths = result.pop("artifact_paths", None) or {}
            if path := result.pop("artifact_path", None):
                paths.setdefault("model", path)
            for artifact_kind, path in paths.items():
                if not path:
                    continue
                ctx.log("Uploading %s to the controller..."
                        % ("result" if artifact_kind == "model" else artifact_kind))
                self._upload(jid, path, kind=artifact_kind)
            # A run that was stopped and saved returns normally and has a real
            # model behind it, but it is not a run that finished. Reporting it
            # as "succeeded" would put a half-trained model beside fully
            # trained ones with nothing to tell them apart, so it keeps the
            # stopped status and carries its summary with it.
            # The result is uploaded and the run is over, so the safety net
            # is now the largest thing on this disk with no purpose.
            checkpoints.discard(jid)
            if result.get("stopped_early"):
                self.outbox.put({"type": "job_cancelled", "job_id": jid,
                                 "summary": result, "saved": True})
            else:
                self.outbox.put({"type": "job_done", "job_id": jid, "summary": result})
        except lora_llm.Cancelled:
            if ctx.preempted:
                state = checkpoints.peek(jid) or {}
                self.outbox.put({"type": "job_preempted", "job_id": jid,
                                 "step": int(state.get("step") or 0)})
            else:
                checkpoints.discard(jid)
                self.outbox.put({"type": "job_cancelled", "job_id": jid, "saved": False})
        except Exception as e:  # noqa: BLE001
            # Deliberately kept. A failure is the case a checkpoint is most
            # worth having: an out-of-memory crash six hours in, a disk that
            # filled, a library that raised on one bad batch. Throwing the
            # checkpoint away here would make the one recoverable failure mode
            # unrecoverable.
            state = checkpoints.peek(jid)
            if state:
                self.outbox.put({
                    "type": "job_log", "job_id": jid, "level": "warn",
                    "line": "There is a checkpoint from step %d on this "
                            "machine. Fix what went wrong and start the run "
                            "again to carry on from there rather than from "
                            "the beginning." % int(state.get("step") or 0)})
            self.outbox.put({
                "type": "job_failed", "job_id": jid,
                "error": _friendly_error(e, job.get("kind")),
                "traceback": traceback.format_exc()[-4000:],
            })
        finally:
            self.current = None
            shutil.rmtree(workdir, ignore_errors=True)
            # A result packed into the share and never handed over: a run that
            # failed after packing, or a controller that refused it.
            if shared.active():
                for leftover in shared.incoming_dir().glob(jid + "-*"):
                    leftover.unlink(missing_ok=True)
            # Give the card back before anything else asks for it. A finished
            # run's model is unreachable but not yet collected, and until it is
            # the allocator holds every block it was using -- which is how the
            # playground came to run out of memory on a machine that was doing
            # nothing at all.
            if self.host:
                self.host.unload_all()
            _release_accelerator()

    def _upload_checkpoint(self, job_id: str) -> None:
        """Hand a run's checkpoints to the studio, so the run can continue elsewhere.

        Asked for when this machine is about to go away for good -- a rented GPU
        being given back. One tar of the job's checkpoint directory (resume state,
        best adapter), uncompressed: safetensors do not compress, and the time
        would come out of the drain.
        """
        import tarfile
        folder = checkpoints.CHECKPOINT_DIR / job_id
        if not job_id or not (folder / "state.json").exists():
            self.outbox.put({"type": "checkpoint_uploaded", "job_id": job_id, "ok": False,
                             "error": "no checkpoint on this machine"})
            return
        fd, tmp = tempfile.mkstemp(suffix=".tar")
        os.close(fd)
        try:
            with tarfile.open(tmp, "w") as tar:
                tar.add(str(folder), arcname=".")
            total = os.path.getsize(tmp)

            def chunks():
                with open(tmp, "rb") as fh:
                    while block := fh.read(1 << 20):
                        yield block

            r = httpx.put(_checkpoint_url(self.controller_url, job_id), content=chunks(),
                          timeout=httpx.Timeout(connect=30.0, pool=30.0, write=1800.0, read=600.0),
                          headers={"X-Runner-Token": self.token, "Content-Type": "application/x-tar",
                                   "Content-Length": str(total)})
            r.raise_for_status()
            self.outbox.put({"type": "checkpoint_uploaded", "job_id": job_id, "ok": True, "bytes": total})
        except Exception as e:  # noqa: BLE001 -- reported; the drain decides
            self.outbox.put({"type": "checkpoint_uploaded", "job_id": job_id, "ok": False,
                             "error": "%s: %s" % (e.__class__.__name__, e)})
        finally:
            with contextlib.suppress(OSError):
                os.remove(tmp)

    def _fetch_checkpoint(self, job_id: str, held: dict, ctx: Any) -> None:
        """Download the checkpoint the studio holds for this run and unpack it.

        The run was interrupted on a machine that is gone (a rented GPU given
        back); its checkpoint travelled to the studio, and this machine carries
        on from it instead of from the beginning. A failed download is not fatal:
        the run then starts over, as it would have without the checkpoint.
        """
        import tarfile
        ctx.log("Fetching this run's checkpoint (step %d) from the studio..." % int(held.get("step") or 0))
        fd, tmp = tempfile.mkstemp(suffix=".tar")
        os.close(fd)
        folder = checkpoints.CHECKPOINT_DIR / job_id
        try:
            with httpx.stream("GET", _checkpoint_url(self.controller_url, job_id),
                              headers={"X-Runner-Token": self.token},
                              timeout=httpx.Timeout(connect=30.0, pool=30.0, write=60.0, read=600.0)) as r:
                r.raise_for_status()
                with open(tmp, "wb") as fh:
                    for block in r.iter_bytes(1 << 20):
                        fh.write(block)
            folder.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tmp) as tar:
                try:
                    tar.extractall(str(folder), filter="data")
                except TypeError:      # a Python without extraction filters
                    tar.extractall(str(folder))  # noqa: S202 -- our own studio's tar
            ctx.log("Checkpoint in place; the run carries on from it.")
        except Exception as e:  # noqa: BLE001
            shutil.rmtree(folder, ignore_errors=True)
            ctx.log("The checkpoint could not be fetched (%s), so the run starts from the "
                    "beginning." % e.__class__.__name__, "warn")
        finally:
            with contextlib.suppress(OSError):
                os.remove(tmp)

    def _upload(self, job_id: str, path: str, kind: str = "model") -> None:
        """Send the finished thing to the controller.

        Two things here are deliberate, and both are scars.

        A raw PUT rather than a multipart POST, because multipart makes the
        controller buffer the whole body to a temp file before it can write it
        anywhere -- see put_artifact. And a read timeout of hours rather than
        ten minutes, because the deadline has to cover the far end writing
        fourteen gigabytes to disk before it can answer, on a machine that is
        also busy. When that took longer than ten minutes the upload was
        abandoned and the run was marked failed, having produced a perfectly
        good model that was then deleted with the working directory.
        """
        url = "%s/api/jobs/%s/artifact" % (self.controller_url, job_id)
        # No parameter for the primary artifact, so an older controller -- one
        # that has never heard of a second one -- still stores the model.
        params = None if kind in (None, "", "model") else {"kind": kind}

        # Packed straight into the shared directory: nothing to send, only to
        # say it is complete. Should the controller refuse, the same file is
        # still here and goes over HTTP like any other.
        if shared.is_incoming(path):
            try:
                r = httpx.post(url + "/shared",
                               params={**(params or {}), "name": Path(path).name},
                               headers={"X-Runner-Token": self.token},
                               timeout=httpx.Timeout(120.0))
                r.raise_for_status()
                return
            except httpx.HTTPError as e:
                print("[runner] the controller did not take %s from the shared "
                      "directory (%s); sending it over HTTP." % (Path(path).name, e))
        timeout = httpx.Timeout(connect=30.0, pool=30.0, write=1800.0, read=7200.0)
        total = os.path.getsize(path)

        # Read in megabytes rather than in the 64 KB httpx uses when it is
        # handed a file object. Fourteen gigabytes at 64 KB is two hundred and
        # twenty thousand read-and-send round trips, and on a busy box the
        # syscall overhead alone is a measurable fraction of the transfer --
        # the CPU spends its time in the kernel instead of on the wire. The
        # chunk size is the one knob here that costs nothing to turn.
        def chunks():
            with open(path, "rb") as fh:
                while block := fh.read(1 << 20):
                    yield block

        # Content-Length stated explicitly, which keeps this a plain sized
        # body. Handed a generator and no length, httpx would switch to
        # chunked transfer-encoding -- which works, but means every proxy in
        # between re-frames the stream and none of them can report progress.
        r = httpx.put(url, content=chunks(), params=params, timeout=timeout,
                      headers={"X-Runner-Token": self.token,
                               "Content-Type": "application/zip",
                               "Content-Length": str(total)})
        r.raise_for_status()


def _checkpoint_url(controller_url: str, job_id: str) -> str:
    return "%s/api/runner/checkpoints/%s/checkpoint.tar" % (controller_url, job_id)


def _release_accelerator() -> None:
    """Hand the GPU back after a job, whether it finished or failed.

    `unload_all` above returns what the *serving* host is holding. A training
    run's model is not there: it is a local in the job function, and when that
    function raises, the traceback keeps its frame -- and therefore the model,
    and therefore every block the allocator gave it -- reachable well past the
    point the run is over.

    The consequence is not a slow leak but an immediately broken machine. A 7B
    that ran out of memory at 6144 tokens left 15.4 GB of a 16 GB card still
    occupied, and the next run was refused before it began: the fit check reads
    the card rather than the arithmetic, found 97% of it gone, and correctly
    said there was no room to train. Two runs failed for the cost of one, and
    the second failure named the model rather than the corpse of the first.

    Collect first, then empty: the cache cannot release blocks that something
    still points at, so emptying without collecting frees nothing at all.
    """
    import gc
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    for empty in (getattr(getattr(torch, "cuda", None), "empty_cache", None),
                  getattr(getattr(torch, "mps", None), "empty_cache", None)):
        if empty is None:
            continue
        try:
            empty()
        except Exception:  # noqa: BLE001 - a backend that is not present here
            pass


def _friendly_error(e: Exception, kind: str | None = None) -> str:
    """Translate the errors beginners actually hit into plain language."""
    text = str(e)
    low = text.lower()
    # Something closer to the failure has already said this better than the
    # rules below can -- it knows what was tried. See inference.OutOfRoom.
    if getattr(e, "already_explained", False):
        return text
    if "out of memory" in low or "hip out of memory" in low:
        if kind == "serve":
            # Nothing this person can change is on the training screen. What
            # they *can* do is ask for less at once.
            return ("The GPU ran out of memory while the model was answering. "
                    "The conversation's history is held on the card as it "
                    "runs, so a long exchange costs more than a short one: "
                    "start a new conversation, or lower the length limit in "
                    "the generation settings.")
        if kind == "pretrain_llm":
            return ("The GPU ran out of memory. Training every parameter needs "
                    "far more memory than fine-tuning does. Choose a smaller "
                    "size, or turn on gradient checkpointing in the advanced "
                    "settings to trade speed for memory.")
        return ("The GPU ran out of memory. Try a smaller model, a shorter "
                "sequence length, or reduce the batch size to 1.")
    if "401" in text and "huggingface" in low:
        return ("Hugging Face refused the download. This model is probably "
                "gated -- accept its licence on the model page, then add your "
                "Hugging Face token in Settings.")
    if "403" in text and "gated" in low:
        return ("This model is gated. Accept its licence on Hugging Face and "
                "add an access token in Settings.")
    if "does not appear to have a file named" in low or "not a local folder" in low:
        return ("That model ID was not found on Hugging Face. Check the "
                "spelling -- it should look like 'owner/model-name'.")
    if "trust_remote_code" in low:
        return ("This model needs custom code to run, which is disabled for "
                "safety. Pick a model built on a standard architecture.")
    return text[:600]

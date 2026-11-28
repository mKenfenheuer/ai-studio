"""Serving models the way llama.cpp and whisper.cpp serve them, unchanged.

The rest of serving on a runner renders the prompt itself, reads the reply
token by token and parses it again: that is what makes a run trained here talk
the way it was trained. It is also a second implementation of everything a
llama-server already does, and for one kind of client it is the wrong one.

The Home Assistant voice stack (github.com/mKenfenheuer/homeassistant-llm)
was written against the servers themselves. Its integration posts to
llama-server's own `/v1/chat/completions` with `cache_prompt`, relies on the
model's own chat template (`--jinja`) and `--cache-reuse` to answer the
second command in a second, reads `/props` and streams `/tts` from a
llama-server holding a speech model, and posts recordings to whisper-server's
`/inference`. Its three apps fit on a 6 GB GTX 1060 because each is one
process with nothing beside it.

So this host does not reinterpret anything. A *native* deployment is one
server process on loopback, started with the same arguments the apps start it
with, from the same pinned builds. The controller forwards HTTP requests to it
over the runner's socket and the bytes come back as the server wrote them.
What the studio adds is the part around it: fetching and checking the files,
holding the server, restarting it when it dies, putting it back after a
training run, and saying how much of the card it uses.

Why it needs a card of its own, nearly: each server holds its own CUDA
context, its weights and its key/value cache. The figures the apps measured
(LLM about 2300 MiB, TTS 2600, Whisper 900-1100) are these servers' figures,
and they are what this host reproduces -- which is also why the runner no
longer probes the card from its own process (see agent.Runner._probe): a
torch context idling in the agent is a few hundred MiB the voice stack does
not have on a 6 GB card.
"""
from __future__ import annotations

import base64
import hashlib
import io
import os
import re
import shlex
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable

import httpx

from . import artifacts, paths


def _find(env: str, *candidates: str, name: str) -> str | None:
    """A server binary: from the environment, the image, or PATH."""
    if explicit := (os.environ.get(env) or "").strip():
        return explicit
    for path in candidates:
        if os.path.exists(path):
            return path
    return shutil.which(name)


# The servers. The images build them at the versions the Home Assistant apps
# pin (llama.cpp b12063, whisper.cpp v1.9.5) into directories of their own:
# /opt/llama.cpp is the converter's llama.cpp, pinned separately for the GGUF
# export, and older than the text-to-speech endpoint. A runner installed by
# hand finds them on PATH (Homebrew's llama.cpp and whisper-cpp, for one).
LLAMA_SERVER = _find("AI_STUDIO_NATIVE_LLAMA_SERVER",
                     "/opt/llama-native/llama-server",
                     "/opt/llama.cpp/llama-server", name="llama-server")
WHISPER_SERVER = _find("AI_STUDIO_WHISPER_SERVER",
                       "/opt/whisper.cpp/whisper-server", name="whisper-server")

# Where the files live. Not in the model cache: that is evicted to make room
# for the next download, and a voice assistant whose model went to make room
# for somebody's fine-tune would be found out at the next "turn the light on".
MODEL_DIR = paths.ensure(paths.data_root() / "native")

# The CUDA driver compiles GPU code that is not prebuilt for the card (Pascal,
# when a build leaves it out) on first use. Kept across restarts, as the apps
# keep it, so that is once per machine and not once per start.
CUDA_CACHE = paths.data_root() / "cuda-cache"

# How long a server may take to load. It memory-maps the file, so seconds on a
# warm disk; the allowance is for a cold one and a first CUDA compile.
START_TIMEOUT_S = float(os.environ.get("AI_STUDIO_NATIVE_START_S") or 600)

# How long one reply may take. The LLM's first request with a hundred entities
# reads a few thousand tokens; on a processor without AVX2 the apps measured
# nineteen minutes for it. A card does it in seconds -- this is the ceiling,
# not the expectation.
REQUEST_TIMEOUT_S = float(os.environ.get("AI_STUDIO_NATIVE_REQUEST_S") or 1800)

# The size of one relayed chunk. The socket to the controller takes messages
# of 8 MB and every chunk is base64 in JSON; a quarter of a megabyte keeps
# each frame small and a streamed sentence of audio in a handful of them.
CHUNK = 256 * 1024

# Headers passed back to the caller. Content-Type carries the sample rate of
# streamed speech ("audio/pcm;rate=24000"), which is how the integration knows
# how to play it; the rest are the server's business.
PASS_HEADERS = ("content-type", "content-disposition", "cache-control")

# Headers passed to the server. Everything about the connection to the
# controller (Host, Content-Length, Connection, cookies) is dropped.
FORWARD_HEADERS = ("content-type", "accept")

# Restarted when it dies, up to this many times in this many seconds. After
# that it is reported failed: a server that cannot stay up is a fault somebody
# has to look at, not a loop to run for ever.
RESTARTS = 3
RESTART_WINDOW_S = 600.0

_DEVICE_LINE = re.compile(
    r"^\s+([A-Za-z]+)(\d+):\s*(.*?)\s*\((\d+)\s*MiB,\s*(\d+)\s*MiB free\)")
# Which backend's devices to use when a build has more than one: an NVIDIA
# card is listed by CUDA *and* by Vulkan, and loading a model through both
# would hold it twice.
_BACKEND_ORDER = ("CUDA", "ROCm", "HIP", "Vulkan", "MTL", "Metal", "SYCL")


def _env() -> dict:
    env = dict(os.environ)
    env.setdefault("CUDA_CACHE_PATH", str(CUDA_CACHE))
    env.setdefault("CUDA_CACHE_MAXSIZE", str(2 << 30))
    return env


# ---------------------------------------------------------------- the machine

def list_devices(binary: str | None = None) -> list[dict]:
    """The accelerators llama-server can see, with their free memory.

    Asked of llama-server rather than of torch, on purpose: it is the process
    that will hold the model, its backends are the ones it was built with, and
    asking costs a context that is released when it exits -- torch would keep
    its context in the agent for good.
    """
    binary = binary or LLAMA_SERVER
    if not binary:
        return []
    try:
        out = subprocess.run([binary, "--list-devices"], capture_output=True,
                             text=True, timeout=60, env=_env())
    except (OSError, subprocess.TimeoutExpired):
        return []
    return parse_devices((out.stdout or "") + "\n" + (out.stderr or ""))


def parse_devices(text: str) -> list[dict]:
    """`--list-devices` output, as the devices of one backend."""
    found: dict[str, list[dict]] = {}
    for line in text.splitlines():
        m = _DEVICE_LINE.match(line)
        if not m:
            continue
        backend, index, name, total, free = m.groups()
        found.setdefault(backend, []).append({
            "id": "%s%s" % (backend, index), "backend": backend,
            "name": name, "total_mib": int(total), "free_mib": int(free)})
    for backend in _BACKEND_ORDER:
        if backend in found:
            return found[backend]
    return next(iter(found.values()), [])


def _version(binary: str) -> str:
    try:
        out = subprocess.run([binary, "--version"], capture_output=True,
                             text=True, timeout=60, env=_env())
    except (OSError, subprocess.TimeoutExpired):
        return ""
    text = (out.stdout or "") + (out.stderr or "")
    # "version: 0.8.0-dev (build 1, commit 2cbca38)". The commit is the part
    # that identifies a build: a shallow clone, as the images make, counts
    # one build whatever the tag.
    m = re.search(r"version:\s*(\S+)(?:\s*\((?:build \d+, )?(?:commit )?(\w+)\))?", text)
    if m:
        return m.group(1) + (" (%s)" % m.group(2) if m.group(2) else "")
    return ""


def available() -> dict:
    """What this machine can serve natively. Reported with the capabilities.

    `llama_server` serves language models and speech synthesis, and
    `whisper_server` speech recognition. Either may be missing: a runner
    image from before this existed has neither, and the controller says so
    rather than sending a deployment that cannot start.
    """
    out: dict[str, Any] = {"llama_server": None, "whisper_server": None,
                           "devices": []}
    if LLAMA_SERVER and os.path.exists(LLAMA_SERVER):
        out["llama_server"] = {"path": LLAMA_SERVER,
                               "version": _version(LLAMA_SERVER)}
        out["devices"] = list_devices(LLAMA_SERVER)
    if WHISPER_SERVER and os.path.exists(WHISPER_SERVER):
        out["whisper_server"] = {"path": WHISPER_SERVER}
    return out


# ------------------------------------------------------------------ the files

def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-") or "model"


def folder_for(key: str) -> Path:
    return MODEL_DIR / _safe(key)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, sha256: str | None, size: int | None,
             token: str | None, log: Callable[[str], None]) -> Path:
    """One file, resumably, checked against its SHA-256 before it is used.

    What the apps do with curl, for the same reasons: an interrupted download
    of two gigabytes carries on where it stopped, and a file that does not
    match its checksum is deleted rather than loaded.
    """
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if size:
        have = part.stat().st_size if part.exists() else 0
        artifacts.ensure_room(max(0, size - have) + (1 << 30), log=log)
    headers = {}
    if token and "huggingface.co" in url:
        headers["Authorization"] = "Bearer " + token
    for attempt in range(1, 6):
        offset = part.stat().st_size if part.exists() else 0
        if size and offset >= size:
            break
        h = dict(headers)
        if offset:
            h["Range"] = "bytes=%d-" % offset
        try:
            with httpx.stream("GET", url, headers=h, follow_redirects=True,
                              timeout=httpx.Timeout(60.0, connect=20.0)) as r:
                if r.status_code == 416:            # already complete
                    break
                if r.status_code not in (200, 206):
                    raise RuntimeError("HTTP %d for %s" % (r.status_code, url))
                mode = "ab" if r.status_code == 206 else "wb"
                total = size or int(r.headers.get("content-length") or 0) + (
                    offset if mode == "ab" else 0)
                if mode == "wb":
                    offset = 0
                log("Downloading %s%s…" % (
                    dest.name, " (%.1f GB)" % (total / 1e9) if total else ""))
                shown = -1
                with open(part, mode) as f:
                    for block in r.iter_bytes(1 << 20):
                        f.write(block)
                        offset += len(block)
                        if total:
                            pct = int(offset * 100 / total) // 10 * 10
                            if pct != shown:
                                shown = pct
                                log("Downloading %s: %d%%" % (dest.name, pct))
            break
        except (httpx.HTTPError, OSError) as e:
            if attempt == 5:
                raise RuntimeError("The download of %s failed: %s"
                                   % (dest.name, e)) from e
            log("The download stopped (%s); carrying on in %d s."
                % (type(e).__name__, attempt * 10))
            time.sleep(attempt * 10)
    if sha256:
        log("Checking the SHA-256 of %s." % dest.name)
        if sha256_of(part) != sha256.lower():
            part.unlink(missing_ok=True)
            raise RuntimeError("%s does not match its SHA-256 and was deleted. "
                               "Deploying again downloads it again." % dest.name)
    part.rename(dest)
    return dest


def fetch_files(spec: dict, controller_url: str, runner_token: str,
                log: Callable[[str], None]) -> dict[str, Path]:
    """The files a spec names, on this disk: {"model": path, "mmproj": path}.

    Two sources. A file on the Hugging Face Hub (or any URL) is downloaded
    into this deployment's folder and checked; a GGUF exported by a run in
    this studio is fetched like every other artifact, which is how a model
    fine-tuned here is served the way the apps serve theirs.
    """
    files = spec.get("files") or {}
    out: dict[str, Path] = {}
    if job := spec.get("studio_job"):
        folder = artifacts.fetch(controller_url, runner_token, job, log,
                                 kind=spec.get("studio_kind") or "gguf")
        ggufs = sorted(folder.rglob("*.gguf"))
        wanted = files.get("model", {}).get("name")
        model = next((p for p in ggufs if p.name == wanted), None) or next(
            (p for p in ggufs if not p.name.startswith("mmproj")), None)
        if model is None:
            raise ValueError("Run %s left no GGUF file to serve." % job)
        out["model"] = model
        if wanted_mm := (files.get("mmproj") or {}).get("name"):
            if mm := next((p for p in ggufs if p.name == wanted_mm), None):
                out["mmproj"] = mm
        return out
    folder = folder_for(spec["key"])
    for role, f in files.items():
        if not f or not f.get("url"):
            continue
        name = _safe(f.get("name") or Path(f["url"].split("?")[0]).name)
        out[role] = download(f["url"], folder / name, f.get("sha256"),
                             f.get("size"), spec.get("hf_token"), log)
    if "model" not in out:
        raise ValueError("This deployment names no model file.")
    return out


def cleanup(key: str, keep: dict[str, Path]) -> list[str]:
    """Remove the files of earlier versions of this deployment, as the apps do
    after an update. Only inside the deployment's own folder."""
    folder = folder_for(key)
    kept = {p.resolve() for p in keep.values()}
    gone = []
    if not folder.is_dir():
        return gone
    for p in folder.iterdir():
        if p.is_file() and p.resolve() not in kept:
            p.unlink(missing_ok=True)
            gone.append(p.name)
    return gone


# ------------------------------------------------------------- the arguments

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def modes(spec: dict, devices: list[dict]) -> list[str]:
    """The start attempts, in order, exactly as the apps make them.

    If another server is still loading, the card is briefly fuller than it
    will be: wait and try the GPU again, then with as many layers as fit
    (llama.cpp --fit), at last on the processor rather than not at all.
    """
    opts = spec.get("options") or {}
    if not devices or opts.get("gpu") is False or (
            spec.get("engine") == "llama" and int(opts.get("gpu_layers", 99)) == 0):
        return ["cpu"]
    if spec.get("engine") == "whisper":
        return ["gpu", "gpu", "gpu", "cpu"]
    if int(opts.get("gpu_memory") or 0):
        # With a budget, fewer layers mean the budget does not fit at all.
        return ["gpu", "gpu", "gpu", "cpu"]
    return ["gpu", "gpu", "gpu", "fit", "cpu"]


def llama_args(spec: dict, files: dict[str, Path], port: int, mode: str,
               devices: list[dict]) -> list[str]:
    """llama-server's arguments, as HA LLM Inference and HA TTS pass them."""
    opts = spec.get("options") or {}
    role = spec.get("role")
    args = ["-m", str(files["model"]), "--host", "127.0.0.1",
            "--port", str(port), "--alias", spec.get("alias") or "model",
            "--parallel", str(int(opts.get("parallel") or 1))]
    if role == "tts":
        # A fixed context: without it llama-server takes the model's 128k
        # tokens and as much memory as is free. A sentence needs far less.
        args += ["-mm", str(files["mmproj"]),
                 "--ctx-size", str(int(opts.get("ctx_size") or 4096))]
    else:
        args += ["--ctx-size", str(int(opts.get("ctx_size") or 8192)),
                 "--jinja", "--cache-reuse", str(int(opts.get("cache_reuse", 256)))]
        if mm := files.get("mmproj"):
            args += ["-mm", str(mm)]
    if threads := int(opts.get("threads") or 0):
        args += ["--threads", str(threads)]
    args += gpu_args(spec, mode, devices)
    args += shlex.split(opts.get("extra_args") or "")
    return args


def gpu_args(spec: dict, mode: str, devices: list[dict]) -> list[str]:
    opts = spec.get("options") or {}
    if mode == "cpu" or not devices:
        return ["--device", "none"] if devices else []
    # One card unless told otherwise: a 3B split over two cards is slower
    # than on one, and holds a context on both.
    dev = opts.get("device") or devices[0]["id"]
    if mode == "fit":
        return ["--device", dev, "--fit", "on"]
    budget = int(opts.get("gpu_memory") or 0)
    if budget:
        free = next((d["free_mib"] for d in devices if d["id"] == dev),
                    devices[0]["free_mib"])
        # --fit keeps the target free and fills the rest, so everything but
        # the budget is left free. It does not count the ~300 MiB of the CUDA
        # or Vulkan context.
        target = max(256, free - budget + 300)
        return ["--device", dev, "--fit", "on", "--fit-target", str(target)]
    return ["--device", dev, "--n-gpu-layers", str(int(opts.get("gpu_layers", 99)))]


def whisper_args(spec: dict, files: dict[str, Path], port: int,
                 mode: str) -> list[str]:
    """whisper-server's arguments, as HA Whisper passes them."""
    opts = spec.get("options") or {}
    args = ["-m", str(files["model"]), "--host", "127.0.0.1",
            "--port", str(port), "-l", opts.get("language") or "auto"]
    if threads := int(opts.get("threads") or 0):
        args += ["-t", str(threads)]
    if mode == "cpu":
        args += ["-ng"]
    args += shlex.split(opts.get("extra_args") or "")
    return args


def silence_wav(seconds: float = 1.0, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(int(rate * seconds) * 2))
    return buf.getvalue()


# ----------------------------------------------------------------- one server

class NativeServer:
    """One server process holding one model on loopback."""

    def __init__(self, spec: dict, files: dict[str, Path]):
        self.spec = spec
        self.key = spec["key"]
        self.files = files
        self.engine = spec.get("engine") or "llama"
        self.binary = WHISPER_SERVER if self.engine == "whisper" else LLAMA_SERVER
        self.proc: subprocess.Popen | None = None
        self.port = 0
        self.mode = ""
        self.started_at = 0.0
        self.vram_mib: int | None = None
        # Whether there was a card to try at all: "on the processor" means
        # "it did not fit" only on a machine that has one.
        self.had_card = False
        self.stopping = False
        self._log = tempfile.NamedTemporaryFile(
            "w+", prefix="native-%s-" % _safe(self.key), suffix=".log",
            delete=False)

    @property
    def url(self) -> str:
        return "http://127.0.0.1:%d" % self.port

    def tail(self, lines: int = 15) -> str:
        try:
            with open(self._log.name, encoding="utf-8", errors="replace") as f:
                return "\n".join(f.read().splitlines()[-lines:])
        except OSError:
            return ""

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _health_path(self) -> str:
        return "/" if self.engine == "whisper" else "/health"

    def _wait_ready(self) -> bool:
        deadline = time.time() + START_TIMEOUT_S
        while time.time() < deadline:
            if not self.alive():
                return False
            try:
                if httpx.get(self.url + self._health_path(),
                             timeout=5).status_code == 200:
                    return True
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        self._kill()
        return False

    def _kill(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=15)

    def start(self, log: Callable[[str], None]) -> None:
        """Start it, retrying the way the apps do. Raises if it never comes up."""
        if not self.binary or not os.path.exists(self.binary):
            raise RuntimeError(
                "This machine has no %s. Its runner image is older than "
                "native serving, or the server was not installed."
                % ("whisper-server" if self.engine == "whisper" else "llama-server"))
        # whisper-server has no way to list what it sees; it is built against
        # the same backends, so llama-server's answer stands for both, as it
        # does in the apps.
        devices = list_devices()
        attempts = modes(self.spec, devices)
        self.had_card = attempts[0] != "cpu"
        before = devices[0]["free_mib"] if devices else None
        for attempt, mode in enumerate(attempts, 1):
            self.port = _free_port()
            if self.engine == "whisper":
                args = whisper_args(self.spec, self.files, self.port, mode)
            else:
                args = llama_args(self.spec, self.files, self.port, mode, devices)
            log("Starting %s (%s): %s" % (Path(self.binary).name, mode,
                                          " ".join(args)))
            self._log.seek(0)
            self._log.truncate()
            self.proc = subprocess.Popen([self.binary, *args], stdout=self._log,
                                         stderr=subprocess.STDOUT, env=_env())
            if self._wait_ready():
                self.mode = mode
                self.started_at = time.time()
                self._warm_up(log)
                if before is not None and mode != "cpu":
                    after = list_devices()
                    if after:
                        self.vram_mib = max(0, before - after[0]["free_mib"])
                return
            reason = self.tail(6)
            if attempt < len(attempts):
                wait = attempt * 15
                log("It did not start (attempt %d of %d); trying again in %d s. "
                    "%s" % (attempt, len(attempts), wait, reason[-300:]))
                time.sleep(wait)
                devices = list_devices() if devices else devices
        raise RuntimeError("The server did not start:\n%s" % self.tail())

    def _warm_up(self, log: Callable[[str], None]) -> None:
        """A first request, so the first person does not wait for GPU code.

        The same ones the apps send: a short sentence for speech synthesis,
        one second of silence for recognition. A language model is not warmed
        here -- its first real request carries the house, which no warm-up
        could have read in advance.
        """
        role = self.spec.get("role")
        t0 = time.time()
        try:
            if role == "tts":
                httpx.post(self.url + "/tts", json={"input": "Hello.", "lang": "en"},
                           timeout=300)
            elif role == "stt":
                httpx.post(self.url + "/inference", timeout=300,
                           files={"file": ("warmup.wav", silence_wav(), "audio/wav")})
            else:
                return
            log("Warmed up in %.1f s." % (time.time() - t0))
        except httpx.HTTPError:
            pass

    def close(self) -> None:
        self.stopping = True
        self._kill()
        self._log.close()
        try:
            os.unlink(self._log.name)
        except OSError:
            pass

    def describe(self) -> dict:
        return {"key": self.key, "role": self.spec.get("role"),
                "engine": self.engine, "mode": self.mode,
                "vram_mib": self.vram_mib, "started_at": self.started_at,
                "version": self.spec.get("version") or "",
                "model": self.files.get("model").name if self.files.get("model") else ""}


# ------------------------------------------------------------------- the host

class NativeHost:
    """The native servers on this machine, and the requests relayed to them.

    `put` is the runner's outbox. Everything this host says -- a deployment's
    state, the head and body of a relayed reply -- goes out through it.
    """

    def __init__(self, put: Callable[[dict], None], controller_url: str = "",
                 runner_token: str = ""):
        self.put = put
        self.controller_url = controller_url
        self.runner_token = runner_token
        self.servers: dict[str, NativeServer] = {}
        self.deployment_of: dict[str, str] = {}      # key -> deployment id
        self._starting: set[str] = set()
        self._crashes: dict[str, list[float]] = {}
        self._relays: dict[str, httpx.Client] = {}
        self._cancelled: set[str] = set()
        self._lock = threading.Lock()
        # One server loads at a time. Three deployments sent at once would
        # otherwise load side by side, each finding the card fuller than it
        # will be and falling back to the processor for nothing.
        self._start_lock = threading.Lock()
        self._monitor: threading.Thread | None = None

    # ---- state
    def keys(self) -> list[str]:
        with self._lock:
            return [k for k, s in self.servers.items() if s.alive()]

    def describe(self) -> list[dict]:
        with self._lock:
            return [s.describe() for s in self.servers.values() if s.alive()]

    def _say(self, deployment_id: str, key: str, state: str, detail: str,
             started: float | None = None) -> None:
        msg = {"type": "deployment_state", "deployment_id": deployment_id,
               "job_id": key, "state": state, "detail": detail}
        if started is not None:
            msg["load_s"] = round(time.time() - started, 1)
        self.put(msg)

    # ---- starting and stopping
    def start(self, msg: dict) -> None:
        """Hold the server a deployment describes. Runs on its own thread.

        Asked again with the same files, it says ready at once. Asked with
        different ones -- an update, or changed options -- the new files are
        fetched while the old server keeps answering, and only then is it
        replaced: the apps update the same way, so a new model costs the
        house a few seconds and not a download.
        """
        did = msg.get("deployment_id") or ""
        spec = dict(msg.get("spec") or {})
        key = spec.get("key") or ""
        started = time.time()

        def log(line: str) -> None:
            self._say(did, key, "loading", line[-600:])

        with self._lock:
            if key in self._starting:
                return
            self._starting.add(key)
            self.deployment_of[key] = did
        try:
            current = self.servers.get(key)
            if current and current.alive() and current.spec == spec:
                self._say(did, key, "ready", self._ready_text(current), started)
                return
            log("Fetching the model files.")
            files = fetch_files(spec, self.controller_url, self.runner_token, log)
            with self._start_lock:
                if current is not None:
                    log("Replacing the running server with the new version.")
                    current.close()
                    with self._lock:
                        self.servers.pop(key, None)
                server = NativeServer(spec, files)
                server.start(log)
            with self._lock:
                self.servers[key] = server
            if not spec.get("studio_job"):
                if gone := cleanup(key, files):
                    log("Removed the files of the earlier version: %s."
                        % ", ".join(gone))
            self._crashes.pop(key, None)
            self._ensure_monitor()
            self._say(did, key, "ready", self._ready_text(server), started)
        except Exception as e:  # noqa: BLE001 - the reason is the point
            self._say(did, key, "failed", str(e)[-900:], started)
        finally:
            with self._lock:
                self._starting.discard(key)

    @staticmethod
    def _ready_text(server: NativeServer) -> str:
        where = {"gpu": "on the card", "fit": "partly on the card (as many "
                 "layers as fit)", "cpu": "on the processor"}.get(server.mode,
                                                                   server.mode)
        text = "Running %s" % where
        if server.vram_mib:
            text += ", about %s MiB of video memory" % f"{server.vram_mib:,}"
        if server.had_card and server.mode in ("fit", "cpu"):
            text += ". There was not enough free video memory for all of it; " \
                    "taking the deployment down and up again tries the card again"
        return text + "."

    def stop(self, key: str) -> None:
        with self._lock:
            server = self.servers.pop(key, None)
            self.deployment_of.pop(key, None)
        if server:
            server.close()

    def stop_all(self, reason: str = "") -> list[str]:
        """Stop every server, saying why to each deployment. Returns the keys."""
        with self._lock:
            servers = dict(self.servers)
            self.servers.clear()
        for key, server in servers.items():
            server.close()
            if reason and (did := self.deployment_of.get(key)):
                self._say(did, key, "pending", reason)
        return list(servers)

    # ---- watching
    def _ensure_monitor(self) -> None:
        if self._monitor and self._monitor.is_alive():
            return
        self._monitor = threading.Thread(target=self._watch, daemon=True,
                                         name="native-watch")
        self._monitor.start()

    def _watch(self) -> None:
        while True:
            time.sleep(5)
            with self._lock:
                dead = [(k, s) for k, s in self.servers.items()
                        if not s.alive() and not s.stopping]
            for key, server in dead:
                self._restart(key, server)

    def _restart(self, key: str, server: NativeServer) -> None:
        did = self.deployment_of.get(key, "")
        code = server.proc.returncode if server.proc else None
        tail = server.tail(8)
        now = time.time()
        recent = [t for t in self._crashes.get(key, []) if now - t < RESTART_WINDOW_S]
        recent.append(now)
        self._crashes[key] = recent
        with self._lock:
            self.servers.pop(key, None)
        server.close()
        if len(recent) > RESTARTS:
            self._say(did, key, "failed",
                      "The server stopped %d times in %d minutes (exit %s). "
                      "Last words:\n%s" % (len(recent), RESTART_WINDOW_S // 60,
                                           code, tail[-600:]))
            return
        self._say(did, key, "loading",
                  "The server stopped (exit %s); starting it again." % code)
        threading.Thread(target=self.start, daemon=True,
                         name="native-restart-%s" % _safe(key),
                         args=({"deployment_id": did, "spec": server.spec},)).start()

    # ---- relaying
    def http(self, msg: dict) -> None:
        """Relay one HTTP request to a server. Returns at once."""
        threading.Thread(target=self._relay, args=(msg,), daemon=True,
                         name="native-http-%s" % msg.get("request_id")).start()

    def cancel(self, request_id: str) -> None:
        self._cancelled.add(request_id)
        if client := self._relays.get(request_id):
            try:
                client.close()
            except Exception:  # noqa: BLE001 - closing is best effort
                pass

    def _relay(self, msg: dict) -> None:
        rid = msg.get("request_id") or ""
        key = msg.get("key") or ""

        def fail(status: int, error: str) -> None:
            self.put({"type": "native_http_error", "request_id": rid,
                      "status": status, "error": error})

        with self._lock:
            server = self.servers.get(key)
        if server is None or not server.alive():
            fail(503, "The server for this deployment is not running on this "
                      "machine right now.")
            return
        path = "/" + (msg.get("path") or "").lstrip("/")
        url = server.url + path + ("?" + msg["query"] if msg.get("query") else "")
        body = base64.b64decode(msg.get("body") or "")
        headers = {k: v for k, v in (msg.get("headers") or {}).items()
                   if k.lower() in FORWARD_HEADERS}
        client = httpx.Client(timeout=httpx.Timeout(REQUEST_TIMEOUT_S, connect=10.0))
        self._relays[rid] = client
        try:
            with client.stream(msg.get("method") or "GET", url, content=body,
                               headers=headers) as r:
                self.put({"type": "native_http_head", "request_id": rid,
                          "status": r.status_code,
                          "headers": {k: v for k, v in r.headers.items()
                                      if k.lower() in PASS_HEADERS}})
                for data in r.iter_raw():
                    for i in range(0, len(data), CHUNK):
                        self.put({"type": "native_http_chunk", "request_id": rid,
                                  "data": base64.b64encode(
                                      data[i:i + CHUNK]).decode()})
            self.put({"type": "native_http_end", "request_id": rid})
        except Exception as e:  # noqa: BLE001 - told, not raised
            if rid not in self._cancelled:
                fail(502, "The server dropped the request: %s" % e)
        finally:
            self._relays.pop(rid, None)
            self._cancelled.discard(rid)
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass

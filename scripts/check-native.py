#!/usr/bin/env python
"""Check native serving: the Home Assistant voice stack, served as it is.

Run it with `python scripts/check-native.py` from the repository root. No
GPU, no llama.cpp and no network: the servers are a stand-in script that
answers the way llama-server and whisper-server answer, and Hugging Face is a
mock transport.

What is checked, and why each is worth a check that runs:

**The servers are started the way the apps start them.** The point of native
serving is that the integration talks to the same server with the same
arguments it was written against -- `--jinja`, `--cache-reuse 256`, a fixed
4096-token context for speech, `-ng` for a recogniser without a card -- and an
argument that drifts is a voice assistant that is slower or answers
differently, with nothing to say why.

**Files are checked before they are used.** A download that does not match
its SHA-256 is deleted, not loaded; a manifest naming a file outside the shape
the app accepts is refused before anything is downloaded.

**A request comes back as the server wrote it.** Status, Content-Type (which
carries the sample rate of streamed speech) and every byte of the body,
relayed over the runner's socket. And the address is the credential: a
malformed or unknown token is refused without touching the table's contents.

**A deployment is a promise about a card.** Asking twice is one deployment
that keeps its address; a training run stops the servers and says so; a
server that dies is started again, and one that keeps dying is reported.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import shutil
import socket
import stat
import sys
import tempfile
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_TMP = Path(tempfile.mkdtemp(prefix="ai-studio-native-"))
os.environ["AI_STUDIO_DATA"] = str(_TMP)
os.environ["AI_STUDIO_NATIVE_START_S"] = "30"

import httpx  # noqa: E402

from controller import db, native  # noqa: E402
from controller.scheduler import Fleet  # noqa: E402

FAILED: list[str] = []


def ok(label: str, condition: bool, note: str = "") -> None:
    print("  %s  %s %s" % ("ok  " if condition else "FAIL", label, note))
    if not condition:
        FAILED.append(label)


def refused(fn, *args, **kwargs) -> str:
    try:
        fn(*args, **kwargs)
    except native.Invalid as e:
        return str(e)
    return ""


# ------------------------------------------------------------------ options
print("Options, against the bounds of the apps' own schemas")

GPU_CAPS = {"backend": "cuda", "native": {"llama_server": {"version": "b12063"},
                                          "whisper_server": {"path": "x"},
                                          "devices": [{"id": "CUDA0"}]}}
CPU_CAPS = {"backend": "cpu", "native": {"llama_server": {"version": "b12063"},
                                         "whisper_server": {"path": "x"},
                                         "devices": []}}

o = native.options_for("ha-llm", {}, GPU_CAPS)
ok("the conversation model defaults to the app's settings",
   (o["ctx_size"], o["gpu_layers"], o["language"], o["alias"], o["cache_reuse"],
    o["auto_update"], o["update_interval"]) == (8192, 99, "de", "ha-llm", 256, True, 6),
   str(o))
ok("a context outside 2048..32768 is refused",
   "between" in refused(native.options_for, "ha-llm", {"ctx_size": 100}))
ok("a language with no released model is refused",
   "released" in refused(native.options_for, "ha-llm", {"language": "pl"}))
ok("extra server arguments are an administrator's",
   "administrator" in refused(native.options_for, "ha-llm",
                              {"extra_args": "--host 0.0.0.0"}, GPU_CAPS, False))
ok("...and accepted from one",
   native.options_for("ha-llm", {"extra_args": "-fa on"}, GPU_CAPS, True)["extra_args"] == "-fa on")
ok("Whisper auto is large-v3-turbo on a card",
   native.options_for("whisper", {}, GPU_CAPS)["model"] == "large-v3-turbo")
ok("...and small on a processor, as the app decides",
   native.options_for("whisper", {}, CPU_CAPS)["model"] == "small")
ok("speech synthesis gets the fixed 4096-token context",
   native.options_for("tts", {}, GPU_CAPS)["ctx_size"] == 4096)
ok("a Hub GGUF path cannot climb out of its repository",
   bool(refused(native.options_for, "gguf-hub", {"repo": "a/b", "file": "../x.gguf"})))
ok("an unknown kind is refused", bool(refused(native.options_for, "nope", {})))

keys = {native.key_for("ha-llm", native.options_for("ha-llm", {"language": l}))
        for l in ("de", "en")}
ok("German and English are two deployments on one machine", len(keys) == 2, str(keys))
ok("speech-to-text is one per machine",
   native.key_for("whisper", {"model": "small"}) == native.key_for("whisper", {"model": "large-v3"}))


# ---------------------------------------------------------------- resolving
print("\nFiles, looked up on Hugging Face with their checksums")

SHA_DE = "a" * 64
MANIFEST = {"languages": {
    "de": {"file": "de/qwen2.5-3b-ha-v19-Q4_K_M.gguf", "sha256": SHA_DE,
           "version": "v19", "schema": 7},
    "en": {"file": "../../etc/passwd", "sha256": SHA_DE, "version": "v19"},
    "fr": {"file": "fr/x.gguf", "sha256": "b" * 64, "version": "v20", "schema": 9},
}}
TREES = {
    native.HA_LLM_REPO: [{"type": "file", "path": "de/qwen2.5-3b-ha-v19-Q4_K_M.gguf",
                          "size": 1929, "lfs": {"oid": SHA_DE}}],
    native.WHISPER_REPO: [{"type": "file", "path": "ggml-large-v3-turbo-q5_0.bin",
                           "size": 574, "lfs": {"oid": "c" * 64}},
                          {"type": "file", "path": "ggml-small-q5_1.bin",
                           "size": 190, "lfs": {"oid": "d" * 64}}],
    "ggml-org/LFM3-Omni-2B-GGUF": [
        {"type": "file", "path": "LFM3-Omni-2B-Q4_K_M.gguf", "size": 1, "lfs": {"oid": "e" * 64}},
        {"type": "file", "path": "mmproj-LFM3-Omni-2B-Q8_0.gguf", "size": 1, "lfs": {"oid": "f" * 64}}],
}


def hub(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path.endswith("/resolve/main/models.json"):
        return httpx.Response(200, json=MANIFEST)
    if path.startswith("/api/models/"):
        repo = path[len("/api/models/"):].split("/tree/")[0]
        if repo in TREES:
            return httpx.Response(200, json=TREES[repo])
        return httpx.Response(404, json={})
    return httpx.Response(404)


async def resolve(kind, opts):
    async with httpx.AsyncClient(transport=httpx.MockTransport(hub)) as c:
        return await native.resolve(kind, opts, client=c)


def resolve_sync(kind, raw, caps=GPU_CAPS):
    return asyncio.run(resolve(kind, native.options_for(kind, raw, caps)))


r = resolve_sync("ha-llm", {"language": "de"})
m = r["files"]["model"]
ok("the current German model comes from models.json",
   (r["version"], m["name"], m["sha256"], r["schema"]) ==
   ("v19", "qwen2.5-3b-ha-v19-Q4_K_M.gguf", SHA_DE, 7), str(r))
ok("...at its download URL", m["url"].endswith(
    "/mkenfenheuer/qwen2.5-3b-homeassistant-GGUF/resolve/main/de/qwen2.5-3b-ha-v19-Q4_K_M.gguf"))
ok("a manifest naming a path outside the app's pattern is refused",
   "invalid" in refused(lambda: resolve_sync("ha-llm", {"language": "en"})))
ok("a model needing a newer prompt schema than allowed is refused",
   "schema 9" in refused(lambda: resolve_sync("ha-llm", {"language": "fr", "max_schema": 7})))
ok("...and followed when no limit is set",
   resolve_sync("ha-llm", {"language": "fr"})["version"] == "v20")
w = resolve_sync("whisper", {})
ok("Whisper large-v3-turbo is the q5_0 file, checked",
   (w["files"]["model"]["name"], w["files"]["model"]["sha256"]) ==
   ("ggml-large-v3-turbo-q5_0.bin", "c" * 64))
ok("the small model is the q5_1 file",
   resolve_sync("whisper", {}, CPU_CAPS)["files"]["model"]["name"] == "ggml-small-q5_1.bin")
t = resolve_sync("tts", {})
ok("LFM3-Omni brings its audio projector",
   sorted(t["files"]) == ["mmproj", "model"]
   and t["files"]["mmproj"]["name"] == "mmproj-LFM3-Omni-2B-Q8_0.gguf")
ok("a repository Hugging Face does not have is said so",
   "no repository" in refused(lambda: resolve_sync(
       "gguf-hub", {"repo": "nobody/nothing", "file": "x.gguf"})))


# --------------------------------------------------------------- deployments
print("\nA native deployment, in the table")

db.upsert_runner("run_gpu", "gtx1060", GPU_CAPS)
cfg = native.build("ha-llm", native.options_for("ha-llm", {}), r)
key = native.key_for("ha-llm", cfg["options"])
row = db.create_native_deployment(key, "run_gpu", cfg, owner_id="usr_a")
again = db.create_native_deployment(key, "run_gpu", cfg, owner_id="usr_a")
ok("asking twice is one deployment", row["id"] == again["id"])
ok("...that keeps its address", row["token"] == again["token"] and len(row["token"]) == 32)
ok("the address finds it", db.deployment_by_token(row["token"])["id"] == row["id"])
ok("a malformed token is not even looked up",
   db.deployment_by_token("' OR 1=1 --") is None and db.deployment_by_token("") is None)
ok("an unknown token finds nothing", db.deployment_by_token("0" * 32) is None)

spec = native.spec_for(row)
ok("the runner is told the key, the files and the app's options",
   spec["key"] == key and spec["files"]["model"]["sha256"] == SHA_DE
   and spec["options"]["ctx_size"] == 8192 and spec["alias"] == "ha-llm", str(spec))
tts_row = db.create_native_deployment(
    "native:tts:lfm3-omni", "run_gpu",
    native.build("tts", native.options_for("tts", {}), t))
ok("speech synthesis is named after its model, which the integration reads from /props",
   native.spec_for(tts_row)["alias"] == "lfm3-omni")
ok("describing it gives the address", native.describe(row)["path"] == "/native/" + row["token"])
ok("...and the app's measured memory as the estimate",
   native.describe(row)["vram_estimate_mib"] == 2300)
ok("a machine without whisper-server is refused speech-to-text",
   "whisper-server" in (native.requirement("whisper", {"native": {"llama_server": {}}}) or ""))


class FakeSocket:
    """A runner's connection, as far as the fleet can tell. Answers relayed
    requests the way runner/native.py does, through the fleet's handler."""

    def __init__(self, fleet: Fleet, runner_id: str):
        self.fleet, self.runner_id = fleet, runner_id
        self.sent: list[dict] = []

    async def send_text(self, text: str) -> None:
        msg = json.loads(text)
        self.sent.append(msg)
        if msg["type"] == "native_http":
            asyncio.get_running_loop().create_task(self._answer(msg))

    async def _answer(self, msg: dict) -> None:
        rid = msg["request_id"]
        body = base64.b64decode(msg["body"] or "")
        handle = self.fleet.handle_runner_message
        if msg["path"] == "tts":
            await handle(self.runner_id, {"type": "native_http_head", "request_id": rid,
                                          "status": 200,
                                          "headers": {"content-type": "audio/pcm;rate=24000"}})
            for piece in (b"\x00\x01", b"\x02\x03", b"\x04"):
                await handle(self.runner_id, {"type": "native_http_chunk", "request_id": rid,
                                              "data": base64.b64encode(piece).decode()})
            await handle(self.runner_id, {"type": "native_http_end", "request_id": rid})
        elif msg["path"] == "broken":
            await handle(self.runner_id, {"type": "native_http_error", "request_id": rid,
                                          "status": 502, "error": "it fell over"})
        else:
            echo = json.dumps({"path": msg["path"], "query": msg["query"],
                               "method": msg["method"], "body": body.decode() or None,
                               "type": msg["headers"].get("content-type")}).encode()
            await handle(self.runner_id, {"type": "native_http_head", "request_id": rid,
                                          "status": 200,
                                          "headers": {"content-type": "application/json"}})
            await handle(self.runner_id, {"type": "native_http_chunk", "request_id": rid,
                                          "data": base64.b64encode(echo).decode()})
            await handle(self.runner_id, {"type": "native_http_end", "request_id": rid})


async def relay_checks() -> None:
    from fastapi import FastAPI

    from controller.api import native as native_api

    print("\nA request through the address, and back")
    fleet = Fleet()
    sock = FakeSocket(fleet, "run_gpu")
    fleet.connections["run_gpu"] = sock
    native_api.FLEET = fleet
    app = FastAPI()
    app.include_router(native_api.router)
    base = "/native/" + row["token"]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://studio") as c:
        r1 = await c.get(base + "/health")
        ok("a deployment that is not up yet answers 503, as a loading server does",
           r1.status_code == 503 and r1.json()["error"]["type"] == "unavailable_error")

        fleet.pinned["run_gpu"] = [key]
        r2 = await c.post(base + "/v1/chat/completions?x=1",
                          json={"model": "ha-llm", "cache_prompt": True})
        got = r2.json()
        ok("the request reaches the server as it was sent",
           got["path"] == "v1/chat/completions" and got["query"] == "x=1"
           and json.loads(got["body"])["cache_prompt"] is True
           and got["type"] == "application/json", str(got))
        r3 = await c.post(base + "/tts", json={"input": "Hallo.", "stream": True})
        ok("streamed speech comes back byte for byte", r3.content == b"\x00\x01\x02\x03\x04")
        ok("...with the sample rate in its Content-Type",
           r3.headers.get("content-type", "").startswith("audio/pcm;rate=24000"))
        r4 = await c.get(base + "/broken")
        ok("a server's failure is passed on with its status", r4.status_code == 502)
        r5 = await c.get("/native/" + "f" * 32 + "/health")
        ok("an unknown address is a 404", r5.status_code == 404)
        r6 = await c.post(base + "/inference", content=b"x" * (native_api.MAX_BODY + 1))
        ok("a request larger than the socket takes is refused", r6.status_code == 413)
        ok("nothing is left waiting", not fleet.native_waiters, str(fleet.native_waiters))

    print("\nThe fleet sends a native deployment as a server to start")
    sock.sent.clear()
    await fleet.send_deployment(db.get_deployment(row["id"]))
    sent = sock.sent[-1] if sock.sent else {}
    ok("as native_start, with the spec", sent.get("type") == "native_start"
       and sent["spec"]["key"] == key, str(sent)[:200])
    ok("and the row says it is loading", db.get_deployment(row["id"])["state"] == "loading")
    # The machine says it is ready, as runner/native.py does.
    fleet.pinned["run_gpu"] = []
    await fleet.handle_runner_message("run_gpu", {
        "type": "deployment_state", "deployment_id": row["id"], "job_id": key,
        "state": "ready", "detail": "Running on the card.", "load_s": 3.0})
    ok("ready is recorded, and the key counts as held",
       db.get_deployment(row["id"])["state"] == "ready" and key in fleet.pinned["run_gpu"])

    print("\nA newer released model is followed")
    MANIFEST["languages"]["de"] = {"file": "de/qwen2.5-3b-ha-v20-Q4_K_M.gguf",
                                   "sha256": "9" * 64, "version": "v20", "schema": 7}
    async with httpx.AsyncClient(transport=httpx.MockTransport(hub)) as c:
        changed = await native.check_update(db.get_deployment(row["id"]), client=c)
        unchanged = await native.check_update(db.get_deployment(row["id"]), client=c)
    cfg2 = db.native_config(db.get_deployment(row["id"]))
    ok("a new file in models.json is an update", changed and cfg2["resolved"]["version"] == "v20")
    ok("...and the same one again is not", not unchanged)
    ok("the version it replaced is remembered", cfg2["previous"]["version"] == "v19")
    ok("an update is due after its interval",
       native.due_for_update({**cfg2, "checked_at": time.time() - 7 * 3600})
       and not native.due_for_update(cfg2))

    print("\nA machine that leaves mid-reply")
    q: asyncio.Queue = asyncio.Queue()
    fleet.native_waiters["nat_x"] = (q, "run_gpu")
    await fleet.detach("run_gpu")
    ok("the caller is told, not left to time out",
       not q.empty() and q.get_nowait()["type"] == "native_http_error")
    fleet.native_waiters.clear()


asyncio.run(relay_checks())


# ------------------------------------------------------------ the runner side
print("\nThe runner: devices, start attempts and arguments")

from runner import native as rn  # noqa: E402

LIST = textwrap.dedent("""\
    ggml_cuda_init: found 1 CUDA devices
    Available devices:
      CUDA0: NVIDIA GeForce GTX 1060 6GB (6072 MiB, 5890 MiB free)
      Vulkan0: NVIDIA GeForce GTX 1060 6GB (6144 MiB, 6000 MiB free)
    """)
devs = rn.parse_devices(LIST)
ok("an NVIDIA card listed by CUDA and Vulkan is used through CUDA only",
   [d["id"] for d in devs] == ["CUDA0"] and devs[0]["free_mib"] == 5890, str(devs))
ok("Metal is found on a Mac", rn.parse_devices(
    "Available devices:\n  MTL0: Apple M3 (16384 MiB, 16383 MiB free)\n")[0]["id"] == "MTL0")
ok("no devices means the processor", rn.parse_devices("Available devices:\n") == [])

llm_spec = {"key": "native:llm:ha-llm-de", "role": "llm", "engine": "llama",
            "alias": "ha-llm", "options": {"ctx_size": 8192, "gpu_layers": 99,
                                           "cache_reuse": 256}}
ok("the conversation model tries the card three times, then fits, then the processor",
   rn.modes(llm_spec, devs) == ["gpu", "gpu", "gpu", "fit", "cpu"])
ok("with a budget, fitting fewer layers is not tried",
   rn.modes({**llm_spec, "options": {"gpu_memory": 2000}}, devs) == ["gpu", "gpu", "gpu", "cpu"])
ok("without a card, the processor straight away", rn.modes(llm_spec, []) == ["cpu"])
ok("gpu: false means the processor",
   rn.modes({"engine": "whisper", "options": {"gpu": False}}, devs) == ["cpu"])

files = {"model": Path("/m/model.gguf")}
a = rn.llama_args(llm_spec, files, 9000, "gpu", devs)
ok("llama-server gets what HA LLM Inference gives it",
   all(x in " ".join(a) for x in ("--alias ha-llm", "--ctx-size 8192", "--parallel 1",
                                    "--jinja", "--cache-reuse 256", "--device CUDA0",
                                    "--n-gpu-layers 99", "--host 127.0.0.1")), " ".join(a))
b = rn.llama_args({**llm_spec, "options": {"gpu_memory": 2300}}, files, 9000, "gpu", devs)
ok("a 2300 MiB budget leaves the rest free (--fit-target = free - budget + 300)",
   "--fit-target %d" % (5890 - 2300 + 300) in " ".join(b), " ".join(b))
c = rn.llama_args(llm_spec, files, 9000, "cpu", devs)
ok("on the processor the card is not touched", "--device none" in " ".join(c))
tts = rn.llama_args({"role": "tts", "alias": "lfm3-omni", "options": {}},
                    {"model": Path("/m/t.gguf"), "mmproj": Path("/m/mm.gguf")}, 9001, "gpu", devs)
ok("speech synthesis gets its projector and 4096 tokens, and no --jinja",
   "-mm /m/mm.gguf" in " ".join(tts) and "--ctx-size 4096" in " ".join(tts)
   and "--jinja" not in tts and "--alias lfm3-omni" in " ".join(tts), " ".join(tts))
wa = rn.whisper_args({"options": {"language": "de", "threads": 4}}, files, 9002, "cpu")
ok("whisper-server without a card gets -ng, with its language and threads",
   wa[-1] == "-ng" and "-l de" in " ".join(wa) and "-t 4" in " ".join(wa), " ".join(wa))

wav = rn.silence_wav()
ok("the warm-up recording is one second of 16 kHz silence", len(wav) == 44 + 32000)


# ---------------------------------------------------- downloading, for real
print("\nA download is resumed, checked, and thrown away if it is wrong")

payload = os.urandom(300_000)
good_sha = hashlib.sha256(payload).hexdigest()


class Files(BaseHTTPRequestHandler):
    def log_message(self, *_a):
        pass

    def do_GET(self):  # noqa: N802 - the http.server API
        start = 0
        if rng := self.headers.get("Range"):
            start = int(rng.split("=")[1].split("-")[0])
        data = payload[start:]
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


httpd = ThreadingHTTPServer(("127.0.0.1", 0), Files)
threading.Thread(target=httpd.serve_forever, daemon=True).start()
url = "http://127.0.0.1:%d/model.gguf" % httpd.server_address[1]
dest = _TMP / "dl" / "model.gguf"
dest.parent.mkdir(parents=True)
(dest.parent / "model.gguf.part").write_bytes(payload[:100_000])
lines: list[str] = []
rn.download(url, dest, good_sha, None, None, lines.append)
ok("an interrupted download carries on to the right file",
   dest.read_bytes() == payload and not (dest.parent / "model.gguf.part").exists())
bad = _TMP / "dl" / "bad.gguf"
try:
    rn.download(url, bad, "0" * 64, None, None, lines.append)
    raised = False
except RuntimeError:
    raised = True
ok("a file that does not match its checksum is refused and deleted",
   raised and not bad.exists() and not (bad.parent / "bad.gguf.part").exists())


# -------------------------------------------------------- a server, for real
print("\nThe host: start, relay, restart, stop")

FAKE = _TMP / "fake-llama-server"
FAKE.write_text("#!%s\n" % sys.executable + textwrap.dedent('''\
    import json, os, sys, time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    a = sys.argv[1:]
    if "--version" in a:
        print("version: 12063 (2cbca38)"); sys.exit(0)
    if "--list-devices" in a:
        print("Available devices:"); sys.exit(0)
    port = int(a[a.index("--port") + 1])
    with open(os.environ["FAKE_ARGS"], "a") as f:
        f.write(json.dumps(a) + "\\n")
    class H(BaseHTTPRequestHandler):
        def log_message(self, *x): pass
        def do_GET(self):
            if self.path == "/die":
                os._exit(3)
            body = json.dumps({"status": "ok", "model_alias": a[a.index("--alias") + 1]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers()
            self.wfile.write(body)
        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            req = self.rfile.read(n)
            if self.path == "/tts":
                self.send_response(200); self.send_header("Content-Type", "audio/pcm;rate=24000")
                self.end_headers()
                for i in range(3):
                    self.wfile.write(bytes([i]) * 4); self.wfile.flush(); time.sleep(0.05)
                return
            body = json.dumps({"echo": json.loads(req or b"{}")}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers()
            self.wfile.write(body)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
'''))
FAKE.chmod(FAKE.stat().st_mode | stat.S_IEXEC)
os.environ["FAKE_ARGS"] = str(_TMP / "fake-args.jsonl")
rn.LLAMA_SERVER = str(FAKE)
rn.RESTART_WINDOW_S = 600.0

out: list[dict] = []
host = rn.NativeHost(out.append)
model_sha = good_sha
spec = {"key": "native:tts:lfm3-omni", "role": "tts", "engine": "llama",
        "alias": "lfm3-omni", "options": {"ctx_size": 4096},
        "files": {"model": {"name": "t.gguf", "url": url, "sha256": model_sha},
                  "mmproj": {"name": "mm.gguf", "url": url, "sha256": model_sha}}}
host.start({"deployment_id": "dep_1", "spec": spec})
states = [m for m in out if m["type"] == "deployment_state"]
ok("the server starts and the deployment says ready",
   states and states[-1]["state"] == "ready", (states[-1] if states else {}).get("detail", ""))
ok("...on the processor, because this machine lists no card",
   "processor" in (states[-1]["detail"] if states else ""))
ok("its key is reported as held", host.keys() == ["native:tts:lfm3-omni"])
first_args = json.loads(Path(os.environ["FAKE_ARGS"]).read_text().splitlines()[0])
ok("it was started with its projector", "-mm" in first_args)

out.clear()
host.start({"deployment_id": "dep_1", "spec": spec})
ok("asked again with the same spec, it is ready at once without a restart",
   out[-1]["state"] == "ready" and len(Path(os.environ["FAKE_ARGS"]).read_text().splitlines()) == 1)


def relay(path: str, method: str = "POST", body: dict | None = None) -> list[dict]:
    got: list[dict] = []
    done = threading.Event()

    def put(m: dict) -> None:
        got.append(m)
        if m["type"] in ("native_http_end", "native_http_error"):
            done.set()
    host.put = put
    raw = json.dumps(body or {}).encode()
    host.http({"request_id": "nat_1", "key": "native:tts:lfm3-omni", "method": method,
               "path": path, "query": "", "headers": {"content-type": "application/json",
                                                     "host": "evil"},
               "body": base64.b64encode(raw).decode()})
    done.wait(10)
    host.put = out.append
    return got


got = relay("tts", body={"input": "Hallo.", "stream": True})
data = b"".join(base64.b64decode(m["data"]) for m in got if m["type"] == "native_http_chunk")
ok("a streamed reply is relayed in order, all of it",
   got[0]["type"] == "native_http_head" and got[-1]["type"] == "native_http_end"
   and data == b"\x00" * 4 + b"\x01" * 4 + b"\x02" * 4, str([m["type"] for m in got]))
ok("...with its Content-Type", got[0]["headers"].get("content-type") == "audio/pcm;rate=24000")
props = relay("props", "GET")
ok("/props says the model the integration chooses its languages by",
   json.loads(b"".join(base64.b64decode(m["data"]) for m in props
                       if m["type"] == "native_http_chunk"))["model_alias"] == "lfm3-omni")
missing = []
host.put = missing.append
host.http({"request_id": "nat_2", "key": "native:llm:nothing", "method": "GET", "path": "health"})
time.sleep(0.5)
host.put = out.append
ok("a request for a server that is not running is a 503",
   missing and missing[0]["type"] == "native_http_error" and missing[0]["status"] == 503)

print("\n...and when it dies")
out.clear()
try:
    httpx.get(host.servers["native:tts:lfm3-omni"].url + "/die", timeout=2)
except httpx.HTTPError:
    pass
deadline = time.time() + 30
while time.time() < deadline and not any(
        m.get("state") == "ready" for m in out if m["type"] == "deployment_state"):
    time.sleep(0.2)
restarted = [m for m in out if m["type"] == "deployment_state"]
ok("a server that stops is started again",
   any("stopped" in m["detail"] for m in restarted) and restarted[-1]["state"] == "ready",
   str([m["detail"][:40] for m in restarted]))

print("\n...and when the card is wanted for training")
out.clear()
stopped = host.stop_all("Stopped while this machine trains.")
ok("every server stops and each deployment is told why",
   stopped == ["native:tts:lfm3-omni"] and not host.keys()
   and out and out[-1]["state"] == "pending" and "trains" in out[-1]["detail"])

print("\nA new version replaces the old files")
spec2 = {**spec, "files": {"model": {"name": "t2.gguf", "url": url, "sha256": model_sha},
                           "mmproj": spec["files"]["mmproj"]}}
host.start({"deployment_id": "dep_1", "spec": spec2})
folder = rn.folder_for("native:tts:lfm3-omni")
ok("the old model file is removed once the new one runs",
   sorted(p.name for p in folder.iterdir()) == ["mm.gguf", "t2.gguf"],
   str(sorted(p.name for p in folder.iterdir())))
host.stop_all()

httpd.shutdown()
shutil.rmtree(_TMP, ignore_errors=True)
print()
if FAILED:
    print("%d check(s) failed:" % len(FAILED))
    for f in FAILED:
        print("  -", f)
    sys.exit(1)
print("All native serving checks passed.")

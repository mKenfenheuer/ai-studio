"""The address a native deployment answers at: `/native/<token>/...`.

Everything after the token is the server's own API, relayed unchanged to the
machine holding it -- llama-server's `/v1/chat/completions`, `/health`,
`/props` and `/tts`, whisper-server's `/` and `/inference`. The Home Assistant
integration is pointed at `https://studio/native/<token>` where it was
pointed at `http://<app>:8080`, and nothing else about it changes.

**The token is the credential.** The integration sends no key of its own --
it was written for an app on the same host -- so the address carries a
128-bit secret instead, the way a webhook URL does. It can be replaced from
the operations page, which breaks every client that has the old one, and that
is the point of replacing it. Only well-formed tokens are looked up.

**Nothing is buffered on the way back.** The head is sent when the server
sends it, and each piece of the body as it arrives, so speech streamed from
`/tts` starts playing while the sentence is still being synthesised, as it
does from the app.
"""
from __future__ import annotations

import asyncio
import base64

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .. import db

router = APIRouter()

# Set by the application once the fleet exists.
FLEET = None

# The largest request relayed. Thirty seconds of the 16 kHz recording the
# integration sends is under a megabyte, and a reference voice for Qwen3-TTS
# a few hundred kilobytes; the socket to the runner takes 8 MB messages and
# this goes as base64 inside one.
MAX_BODY = 4 * 1024 * 1024

# How long to wait for the server to begin answering. The first request of a
# house with a hundred entities is read in seconds on a card and in minutes on
# a processor; this is the ceiling, matched to the runner's own.
HEAD_TIMEOUT_S = 1800.0

# How long to wait for the next piece of a reply already under way.
CHUNK_TIMEOUT_S = 600.0

METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]


def _unavailable(message: str, status: int = 503) -> JSONResponse:
    """llama-server's own shape for "not ready", which the integration's setup
    reads as "up, still loading" rather than as a wrong address."""
    return JSONResponse({"error": {"code": status, "message": message,
                                   "type": "unavailable_error"}},
                        status_code=status)


def _serving(row: dict) -> bool:
    """Whether the machine says the server is up. During an update the row
    says `loading` while the old version still answers, so the machine's own
    report is what decides."""
    if FLEET is None or row["runner_id"] not in FLEET.connections:
        return False
    return row["job_id"] in (FLEET.pinned.get(row["runner_id"]) or []) \
        or row["state"] == "ready"


@router.api_route("/native/{token}", methods=METHODS)
@router.api_route("/native/{token}/{path:path}", methods=METHODS)
async def relay(request: Request, token: str, path: str = "") -> Response:
    row = db.deployment_by_token(token)
    if not row:
        return JSONResponse({"error": {"code": 404, "message": "No such address.",
                                       "type": "not_found_error"}}, status_code=404)
    if FLEET is None or row["runner_id"] not in FLEET.connections:
        return _unavailable("The machine serving this is not connected to the "
                            "studio right now.")
    if not _serving(row):
        return _unavailable("Loading: %s" % (row.get("detail") or row["state"]))

    declared = int(request.headers.get("content-length") or 0)
    if declared > MAX_BODY:
        return _unavailable("The request is larger than %d MB." % (MAX_BODY >> 20), 413)
    body = await request.body()
    if len(body) > MAX_BODY:
        return _unavailable("The request is larger than %d MB." % (MAX_BODY >> 20), 413)

    rid = db.new_id("nat")
    queue: asyncio.Queue = asyncio.Queue()
    runner_id = row["runner_id"]
    FLEET.native_waiters[rid] = (queue, runner_id)
    sent = await FLEET.send_to_runner(runner_id, {
        "type": "native_http", "request_id": rid, "key": row["job_id"],
        "method": request.method, "path": path, "query": request.url.query,
        "headers": {k: v for k, v in request.headers.items()
                    if k.lower() in ("content-type", "accept")},
        "body": base64.b64encode(body).decode() if body else "",
    })
    if not sent:
        FLEET.native_waiters.pop(rid, None)
        return _unavailable("The machine serving this dropped off just now.")

    def cancel() -> None:
        FLEET.native_waiters.pop(rid, None)
        # Not awaited: this runs while the response is being torn down,
        # possibly inside a cancellation, and the runner only needs to hear it.
        asyncio.ensure_future(FLEET.send_to_runner(
            runner_id, {"type": "native_http_cancel", "request_id": rid}))

    try:
        head = await asyncio.wait_for(queue.get(), HEAD_TIMEOUT_S)
    except asyncio.TimeoutError:
        cancel()
        return _unavailable("The server did not begin answering within %d "
                            "minutes." % (HEAD_TIMEOUT_S // 60), 504)
    if head.get("type") == "native_http_error":
        FLEET.native_waiters.pop(rid, None)
        return _unavailable(head.get("error") or "The server failed.",
                            int(head.get("status") or 502))

    async def pieces():
        finished = False
        try:
            while True:
                msg = await asyncio.wait_for(queue.get(), CHUNK_TIMEOUT_S)
                kind = msg.get("type")
                if kind == "native_http_chunk":
                    yield base64.b64decode(msg.get("data") or "")
                elif kind == "native_http_end":
                    finished = True
                    return
                else:
                    # Too late for a status: the head has gone. Ending the
                    # body short is what the client can still be told.
                    finished = True
                    return
        except asyncio.TimeoutError:
            return
        finally:
            if finished:
                FLEET.native_waiters.pop(rid, None)
            else:
                cancel()

    headers = {k: v for k, v in (head.get("headers") or {}).items()
               if k.lower() != "content-type"}
    return StreamingResponse(pieces(), status_code=int(head.get("status") or 200),
                             headers=headers,
                             media_type=(head.get("headers") or {}).get(
                                 "content-type") or (head.get("headers") or {}).get(
                                 "Content-Type"))

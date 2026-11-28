"""Native deployments: llama.cpp and whisper.cpp servers, served as they are.

What the Home Assistant voice stack (github.com/mKenfenheuer/homeassistant-llm)
runs as three apps, a machine in this studio can run as three deployments:

* **Conversation** -- llama-server with the Home Assistant model, a fine-tune
  of Qwen2.5-3B in Q4_K_M, about 2300 MiB of video memory. Either the released
  model, followed on Hugging Face through the repository's `models.json` just
  as the app follows it, or a GGUF exported by a run in this studio: the model
  was trained here, and a new version is served the moment it is exported.
* **Speech-to-text** -- whisper-server with a quantised Whisper model, about
  900 to 1100 MiB for large-v3-turbo.
* **Text-to-speech** -- llama-server with LFM3-Omni or Qwen3-TTS and its audio
  projector, about 2600 MiB.

Together they fit a 6 GB GTX 1060, as the apps do, because each is the same
server at the same version with the same arguments (runner/native.py). Each
deployment has an address of its own, `/native/<token>`, under which the
server's own API answers -- `/v1/chat/completions`, `/health`, `/props`,
`/tts`, `/inference` -- so the integration is pointed at the studio by
changing its URL and nothing else.

This module is the catalogue and the bookkeeping: what each kind of
deployment is, which options it takes, which files it needs with which
checksums, and when a newer released model should replace the one running.
"""
from __future__ import annotations

import re
import time
from typing import Any

import httpx

from . import config, db

HF = "https://huggingface.co"

# The released conversation models: one repository, every language, and a
# manifest saying which file is current for each.
HA_LLM_REPO = "mkenfenheuer/qwen2.5-3b-homeassistant-GGUF"
HA_LANGUAGES = ("de", "en", "es", "fr", "it", "nl")

TTS_MODELS = {
    "lfm3-omni": {
        "label": "LFM3-Omni 2B",
        "repo": "ggml-org/LFM3-Omni-2B-GGUF",
        "model": "LFM3-Omni-2B-Q4_K_M.gguf",
        "mmproj": "mmproj-LFM3-Omni-2B-Q8_0.gguf",
        "vram_mib": 2600,
    },
    "qwen3-tts": {
        "label": "Qwen3-TTS 1.7B (voice cloning)",
        "repo": "ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF",
        "model": "Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf",
        "mmproj": "mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf",
        "vram_mib": None,
    },
}

WHISPER_REPO = "ggerganov/whisper.cpp"
WHISPER_MODELS = ("tiny", "base", "small", "medium", "large-v3-turbo", "large-v3")
# What the app measured, where it measured it. Shown as "about", and replaced
# by the machine's own measurement as soon as the server is running.
WHISPER_VRAM = {"large-v3-turbo": 1000}

# What each kind of native deployment is. `role` decides the server: llm and
# tts run llama-server, stt runs whisper-server.
KINDS = {
    "ha-llm": {"role": "llm", "engine": "llama",
               "label": "Home Assistant conversation model (Hugging Face)",
               "vram_mib": 2300},
    "gguf-run": {"role": "llm", "engine": "llama",
                 "label": "A GGUF exported by a run in this studio",
                 "vram_mib": None},
    "gguf-hub": {"role": "llm", "engine": "llama",
                 "label": "A GGUF file on Hugging Face",
                 "vram_mib": None},
    "whisper": {"role": "stt", "engine": "whisper",
                "label": "Speech-to-text (whisper.cpp)", "vram_mib": None},
    "tts": {"role": "tts", "engine": "llama",
            "label": "Text-to-speech (llama.cpp)", "vram_mib": None},
}

ROLE_LABELS = {"llm": "Conversation", "stt": "Speech-to-text",
               "tts": "Text-to-speech"}


class Invalid(ValueError):
    """An option somebody chose that cannot be served. Said as a sentence."""


# -------------------------------------------------------------------- options

def _int(opts: dict, name: str, default: int, lo: int, hi: int) -> int:
    raw = opts.get(name, default)
    if raw in (None, ""):
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise Invalid("%s must be a whole number." % name) from None
    if not lo <= value <= hi:
        raise Invalid("%s must be between %d and %d." % (name, lo, hi))
    return value


def _bool(opts: dict, name: str, default: bool) -> bool:
    raw = opts.get(name, default)
    if isinstance(raw, str):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return bool(raw)


def _has_card(caps: dict) -> bool:
    native = caps.get("native") or {}
    return bool(native.get("devices")) or caps.get("backend") in ("cuda", "rocm", "mps")


def options_for(kind: str, raw: dict | None, caps: dict | None = None,
                admin: bool = False) -> dict:
    """The options of one deployment, checked against the same bounds the
    apps' configuration schemas set. Unknown options are dropped.

    `extra_args` goes onto the server's command line, and a server can be
    told to listen on every interface or to serve files from a directory --
    so it is an administrator's option, like the apps' own.
    """
    if kind not in KINDS:
        raise Invalid("Unknown kind of deployment %r." % kind)
    raw = dict(raw or {})
    caps = caps or {}
    role = KINDS[kind]["role"]
    out: dict[str, Any] = {
        "threads": _int(raw, "threads", 0, 0, 128),
        "gpu": _bool(raw, "gpu", True),
    }
    extra = str(raw.get("extra_args") or "").strip()
    if extra and not admin:
        raise Invalid("Extra server arguments can only be set by an "
                      "administrator.")
    if len(extra) > 500:
        raise Invalid("Extra server arguments are limited to 500 characters.")
    out["extra_args"] = extra
    if role in ("llm", "tts"):
        out["gpu_memory"] = _int(raw, "gpu_memory", 0, 0, 262144)
    if role == "llm":
        out["ctx_size"] = _int(raw, "ctx_size", 8192, 2048, 32768)
        out["gpu_layers"] = _int(raw, "gpu_layers", 99, 0, 999)
        out["parallel"] = _int(raw, "parallel", 1, 1, 8)
        out["cache_reuse"] = _int(raw, "cache_reuse", 256, 0, 4096)
        alias = str(raw.get("alias") or "ha-llm").strip()
        if not re.fullmatch(r"[A-Za-z0-9._:-]{1,64}", alias):
            raise Invalid("The model name may use letters, digits and . _ : -")
        out["alias"] = alias
    if kind == "ha-llm":
        lang = str(raw.get("language") or "de").strip().lower()
        if lang not in HA_LANGUAGES:
            raise Invalid("The Home Assistant model is released in %s."
                          % ", ".join(HA_LANGUAGES))
        out["language"] = lang
        out["auto_update"] = _bool(raw, "auto_update", True)
        out["update_interval"] = _int(raw, "update_interval", 6, 1, 168)
        # The prompt schema the integration in the house understands. A
        # released model for a newer schema needs a newer integration, so the
        # app pins the schema it shipped with; here it is the person's to set,
        # 0 meaning "follow every release".
        out["max_schema"] = _int(raw, "max_schema", 0, 0, 1000)
    elif kind == "gguf-run":
        job = str(raw.get("job_id") or "").strip()
        if not job:
            raise Invalid("Choose the GGUF export run to serve.")
        out["job_id"] = job
    elif kind == "gguf-hub":
        repo = str(raw.get("repo") or "").strip()
        fname = str(raw.get("file") or "").strip()
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
            raise Invalid("The repository is owner/name, as on Hugging Face.")
        if not re.fullmatch(r"([\w.-]+/)*[\w.-]+\.gguf", fname) or ".." in fname:
            raise Invalid("The file is a .gguf path inside that repository.")
        out["repo"], out["file"] = repo, fname
        if mm := str(raw.get("mmproj") or "").strip():
            if not re.fullmatch(r"([\w.-]+/)*[\w.-]+\.gguf", mm) or ".." in mm:
                raise Invalid("The projector is a .gguf path inside that repository.")
            out["mmproj"] = mm
    elif kind == "whisper":
        model = str(raw.get("model") or "auto").strip()
        if model == "auto":
            # As the app decides it: the large turbo model on a card, the
            # small one on a processor.
            model = "large-v3-turbo" if _has_card(caps) and out["gpu"] else "small"
        if model not in WHISPER_MODELS:
            raise Invalid("Whisper comes as %s." % ", ".join(WHISPER_MODELS))
        out["model"] = model
        lang = str(raw.get("language") or "auto").strip().lower()
        if not re.fullmatch(r"auto|[a-z]{2,3}", lang):
            raise Invalid("The language is auto or a two-letter code.")
        out["language"] = lang
    elif kind == "tts":
        model = str(raw.get("model") or "lfm3-omni").strip()
        if model not in TTS_MODELS:
            raise Invalid("Speech synthesis comes as %s." % ", ".join(TTS_MODELS))
        out["model"] = model
        out["ctx_size"] = 4096
    return out


def key_for(kind: str, opts: dict) -> str:
    """What stands where a run id stands: one deployment of this per machine."""
    if kind == "ha-llm":
        return "native:llm:ha-llm-%s" % opts["language"]
    if kind == "gguf-run":
        return "native:llm:%s" % opts["job_id"]
    if kind == "gguf-hub":
        slug = re.sub(r"[^A-Za-z0-9.-]+", "-", "%s/%s" % (opts["repo"], opts["file"]))
        return "native:llm:%s" % slug.strip("-")[:120]
    if kind == "whisper":
        return "native:stt:whisper"
    return "native:tts:%s" % opts["model"]


# ------------------------------------------------------------------ the files

def _headers(token: str | None) -> dict:
    return {"Authorization": "Bearer " + token} if token else {}


async def _tree(client: httpx.AsyncClient, repo: str,
                token: str | None) -> dict[str, dict]:
    """Every file of a Hub repository, with its size and SHA-256."""
    r = await client.get("%s/api/models/%s/tree/main" % (HF, repo),
                         params={"recursive": "true"}, headers=_headers(token))
    if r.status_code == 404:
        raise Invalid("Hugging Face has no repository %s (or it is private and "
                      "the studio has no token for it)." % repo)
    r.raise_for_status()
    out = {}
    for f in r.json():
        if f.get("type") == "file":
            out[f["path"]] = {"size": f.get("size"),
                              "sha256": ((f.get("lfs") or {}).get("oid") or "").lower()}
    return out


def _file(repo: str, path: str, tree: dict[str, dict]) -> dict:
    meta = tree.get(path)
    if meta is None:
        raise Invalid("%s has no file %s." % (repo, path))
    if not re.fullmatch(r"[0-9a-f]{64}", meta.get("sha256") or ""):
        raise Invalid("Hugging Face reports no SHA-256 for %s/%s, so it "
                      "cannot be checked after the download." % (repo, path))
    return {"name": path.rsplit("/", 1)[-1],
            "url": "%s/%s/resolve/main/%s" % (HF, repo, path),
            "sha256": meta["sha256"], "size": meta.get("size")}


async def _manifest(client: httpx.AsyncClient, token: str | None) -> dict:
    r = await client.get("%s/%s/resolve/main/models.json" % (HF, HA_LLM_REPO),
                         headers=_headers(token), follow_redirects=True)
    r.raise_for_status()
    return r.json()


async def resolve(kind: str, opts: dict, token: str | None = None,
                  client: httpx.AsyncClient | None = None) -> dict:
    """The files a deployment needs, with checksums, and what version they are.

    Asked of Hugging Face on the controller, once, rather than by the runner
    every time it starts: the runner is then handed exact files and exact
    checksums, and a model that changed on the Hub is a decision made here
    (an update) rather than something that happened on a restart.
    """
    token = token or config.HF_TOKEN
    own = client is None
    client = client or httpx.AsyncClient(timeout=30.0, follow_redirects=True)
    try:
        if kind == "ha-llm":
            manifest = await _manifest(client, token)
            entry = (manifest.get("languages") or {}).get(opts["language"])
            if not entry:
                raise Invalid("models.json of %s has no model for %s."
                              % (HA_LLM_REPO, opts["language"]))
            path, sha = str(entry.get("file") or ""), str(entry.get("sha256") or "").lower()
            # The same checks the app makes before it downloads anything a
            # manifest names.
            if not re.fullmatch(r"([a-z]{2,3}/)?[A-Za-z0-9._-]+\.gguf", path) \
                    or not re.fullmatch(r"[0-9a-f]{64}", sha):
                raise Invalid("models.json of %s names an invalid file." % HA_LLM_REPO)
            schema = int(entry.get("schema") or 0)
            if opts.get("max_schema") and schema > opts["max_schema"]:
                raise Invalid(
                    "The current %s model (%s) needs prompt schema %d, and this "
                    "deployment is set to at most %d. Update the integration, "
                    "then raise the limit." % (opts["language"], entry.get("version"),
                                               schema, opts["max_schema"]))
            size = None
            try:
                size = (await _tree(client, HA_LLM_REPO, token)).get(path, {}).get("size")
            except (httpx.HTTPError, Invalid):
                pass
            return {"files": {"model": {
                        "name": path.rsplit("/", 1)[-1],
                        "url": "%s/%s/resolve/main/%s" % (HF, HA_LLM_REPO, path),
                        "sha256": sha, "size": size}},
                    "version": str(entry.get("version") or ""),
                    "schema": schema, "source": "%s/%s" % (HA_LLM_REPO, path)}
        if kind == "gguf-hub":
            tree = await _tree(client, opts["repo"], token)
            files = {"model": _file(opts["repo"], opts["file"], tree)}
            if opts.get("mmproj"):
                files["mmproj"] = _file(opts["repo"], opts["mmproj"], tree)
            return {"files": files, "version": "",
                    "source": "%s/%s" % (opts["repo"], opts["file"])}
        if kind == "whisper":
            model = opts["model"]
            name = "ggml-%s-%s.bin" % (
                model, "q5_1" if model in ("tiny", "base", "small") else "q5_0")
            tree = await _tree(client, WHISPER_REPO, token)
            return {"files": {"model": _file(WHISPER_REPO, name, tree)},
                    "version": model, "source": "%s/%s" % (WHISPER_REPO, name)}
        if kind == "tts":
            m = TTS_MODELS[opts["model"]]
            tree = await _tree(client, m["repo"], token)
            return {"files": {"model": _file(m["repo"], m["model"], tree),
                              "mmproj": _file(m["repo"], m["mmproj"], tree)},
                    "version": opts["model"], "source": m["repo"]}
        if kind == "gguf-run":
            return resolve_run(opts["job_id"])
        raise Invalid("Unknown kind of deployment %r." % kind)
    except httpx.HTTPError as e:
        raise Invalid("Hugging Face could not be asked for the files (%s). "
                      "Try again when the studio is online." % e) from e
    finally:
        if own:
            await client.aclose()


def resolve_run(job_id: str) -> dict:
    """A GGUF export in this studio: the run, and the file it wrote."""
    job = db.get_job(job_id)
    if not job:
        raise Invalid("No such run.")
    if job["kind"] != "export_gguf":
        raise Invalid("That run is not a GGUF export. Export the fine-tune to "
                      "GGUF first (Q4_K_M, as the released model), then serve "
                      "the export.")
    if job["status"] != "succeeded":
        raise Invalid("That export has not finished.")
    summary = job.get("summary") or {}
    what = (job.get("config") or {}).get("what") or summary.get("what")
    if what == "adapter" or "lora" in str(summary.get("filename") or "").lower():
        raise Invalid("That export is an adapter on its own; serve an export "
                      "of the whole model.")
    files: dict[str, dict] = {"model": {"name": summary.get("filename") or ""}}
    if summary.get("mmproj"):
        files["mmproj"] = {"name": summary["mmproj"]}
    return {"files": files, "studio_job": job_id,
            "version": job.get("name") or job_id, "source": "run %s" % job_id}


# ------------------------------------------------------------- the runner side

def build(kind: str, opts: dict, resolved: dict) -> dict:
    """The stored configuration of a native deployment."""
    return {"kind": kind, "role": KINDS[kind]["role"],
            "engine": KINDS[kind]["engine"], "options": opts,
            "resolved": resolved, "checked_at": time.time()}


def spec_for(row: dict) -> dict | None:
    """What the runner is sent: the key, the server, its files and options."""
    cfg = db.native_config(row)
    if not cfg:
        return None
    opts = dict(cfg.get("options") or {})
    resolved = cfg.get("resolved") or {}
    alias = opts.get("alias") or "ha-llm"
    if cfg.get("role") == "tts":
        # The integration reads the model from `/props` (model_alias) to
        # decide which languages it can speak, so the alias is the model.
        alias = opts.get("model") or "lfm3-omni"
    elif cfg.get("role") == "stt":
        alias = "whisper"
    spec = {
        "key": row["job_id"], "role": cfg.get("role"),
        "engine": cfg.get("engine"), "alias": alias,
        "files": resolved.get("files") or {},
        "version": resolved.get("version") or "",
        "options": {k: v for k, v in opts.items()
                    if k in ("threads", "gpu", "gpu_memory", "ctx_size",
                             "gpu_layers", "parallel", "cache_reuse",
                             "extra_args", "language", "model", "device")},
    }
    if resolved.get("studio_job"):
        spec["studio_job"] = resolved["studio_job"]
        spec["studio_kind"] = "gguf"
    if config.HF_TOKEN:
        spec["hf_token"] = config.HF_TOKEN
    return spec


def requirement(cfg_or_kind: dict | str, caps: dict) -> str | None:
    """Why this machine cannot run it, or None. Said before anything is sent."""
    kind = cfg_or_kind if isinstance(cfg_or_kind, str) else cfg_or_kind.get("kind")
    engine = KINDS.get(kind, {}).get("engine")
    native = caps.get("native") or {}
    if engine == "whisper" and not native.get("whisper_server"):
        return ("That machine has no whisper-server. Runner images from this "
                "version on bring one; a runner installed by hand needs "
                "whisper.cpp's server on its PATH.")
    if engine == "llama" and not native.get("llama_server"):
        return ("That machine has no llama-server to serve with. Runner images "
                "from this version on bring one; a runner installed by hand "
                "needs llama.cpp's server on its PATH.")
    return None


# --------------------------------------------------------------------- updates

def due_for_update(cfg: dict, now: float | None = None) -> bool:
    opts = cfg.get("options") or {}
    if cfg.get("kind") != "ha-llm" or not opts.get("auto_update", True):
        return False
    interval = float(opts.get("update_interval") or 6) * 3600
    return (now or time.time()) - float(cfg.get("checked_at") or 0) >= interval


async def check_update(row: dict, client: httpx.AsyncClient | None = None) -> bool:
    """Look for a newer released model. Returns whether the files changed.

    The app checks every `update_interval` hours and switches once the new
    file is downloaded, and so does this: the runner fetches the new file
    while the old server keeps answering, then replaces it.
    """
    cfg = db.native_config(row) or {}
    opts = cfg.get("options") or {}
    try:
        fresh = await resolve(cfg.get("kind"), opts, client=client)
    except Invalid as e:
        cfg["checked_at"] = time.time()
        cfg["update_note"] = str(e)
        db.set_deployment_native(row["id"], cfg)
        return False
    old = ((cfg.get("resolved") or {}).get("files") or {}).get("model", {})
    new = (fresh.get("files") or {}).get("model", {})
    cfg["checked_at"] = time.time()
    cfg.pop("update_note", None)
    changed = old.get("sha256") != new.get("sha256")
    if changed:
        cfg["previous"] = {k: (cfg.get("resolved") or {}).get(k)
                           for k in ("version", "source")}
        cfg["resolved"] = fresh
    db.set_deployment_native(row["id"], cfg)
    return changed


# ---------------------------------------------------------------- describing

def describe(row: dict) -> dict:
    """The native half of a deployment, as the operations page shows it."""
    cfg = db.native_config(row) or {}
    opts = cfg.get("options") or {}
    resolved = cfg.get("resolved") or {}
    kind = cfg.get("kind") or ""
    model = (resolved.get("files") or {}).get("model") or {}
    label = KINDS.get(kind, {}).get("label") or kind
    estimate = KINDS.get(kind, {}).get("vram_mib")
    if kind == "tts":
        estimate = TTS_MODELS.get(opts.get("model"), {}).get("vram_mib")
        label = "Text-to-speech: %s" % TTS_MODELS.get(opts.get("model"), {}).get(
            "label", opts.get("model"))
    elif kind == "whisper":
        estimate = WHISPER_VRAM.get(opts.get("model"))
        label = "Speech-to-text: Whisper %s" % opts.get("model")
    elif kind == "ha-llm":
        label = "Conversation: Home Assistant model (%s)" % opts.get("language")
    elif kind == "gguf-run":
        label = "Conversation: %s" % (resolved.get("version") or opts.get("job_id"))
    return {
        "kind": kind, "role": cfg.get("role"),
        "role_label": ROLE_LABELS.get(cfg.get("role"), cfg.get("role")),
        "label": label, "options": opts,
        "file": model.get("name") or "", "version": resolved.get("version") or "",
        "schema": resolved.get("schema"), "source": resolved.get("source") or "",
        "studio_job": resolved.get("studio_job"),
        "checked_at": cfg.get("checked_at"), "update_note": cfg.get("update_note"),
        "previous": cfg.get("previous"), "vram_estimate_mib": estimate,
        "path": "/native/%s" % row.get("token") if row.get("token") else "",
    }


def catalogue() -> dict:
    """What the deploy dialog offers."""
    return {
        "kinds": {k: {"role": v["role"], "label": v["label"],
                      "vram_mib": v["vram_mib"]} for k, v in KINDS.items()},
        "ha_languages": list(HA_LANGUAGES),
        "ha_repo": HA_LLM_REPO,
        "whisper_models": list(WHISPER_MODELS),
        "whisper_vram": WHISPER_VRAM,
        "tts_models": {k: {"label": v["label"], "vram_mib": v["vram_mib"]}
                       for k, v in TTS_MODELS.items()},
    }

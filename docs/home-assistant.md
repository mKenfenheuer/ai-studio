# The Home Assistant voice stack, served by the studio

The apps of [HA LLM](https://github.com/mKenfenheuer/homeassistant-llm) run
three servers: llama-server with the Home Assistant conversation model,
whisper-server for speech-to-text and llama-server with LFM3-Omni or
Qwen3-TTS for text-to-speech. A machine in this studio can run the same three,
at the same versions (llama.cpp b12063, whisper.cpp v1.9.5) and with the same
arguments, as **native deployments** (`runner/native.py`,
`controller/native.py`).

## Deploying

**Operations → Home Assistant voice.** Choose the machine, then for each part:

| Part | Model | Video memory (measured by the apps) |
|------|-------|-------------------------------------|
| Conversation | the released model of a language (follows `models.json` on Hugging Face, like the app's `auto_update`), a GGUF exported by a run here, or any GGUF on the Hub | about 2300 MiB |
| Speech-to-text | Whisper, `auto` = large-v3-turbo on a card, small on a processor | 900 to 1100 MiB |
| Text-to-speech | LFM3-Omni 2B or Qwen3-TTS 1.7B | about 2600 MiB |

All three fit a 6 GB GTX 1060. The runner image must be from this version or
later. Its hardware probe now runs in a subprocess, so the agent holds no CUDA
context of its own while it serves. Reserve the machine for serving
(Machines tab): a training run stops the servers and they start again
afterwards.

Each deployment has an address, `https://<studio>/native/<token>`, shown on
the Deployments tab. Enter it in the **HA LLM Agent** integration
(Reconfigure → URL) in place of the app's `http://<app>:8080`. The path after
the token is the server's own API, relayed unchanged: `/v1/chat/completions`,
`/health`, `/props`, `/tts`, `/inference`. The token is the credential, because
the integration sends none. 🔑 on the row replaces it.

## Fine-tuning

The conversation model is trained in a studio project (`finetune_llm`, see
`scripts/studio_lang_run.py` in the HA LLM repository). Export the run to GGUF
(Q4_K_M, importance matrix and chat template as in
`scripts/studio_export.py`), then choose "Exported here: …" as the
conversation model. The export is served the way the released model is.

## Building for a GTX 1060

`docker-compose.cuda.yml` passes `CUDA_ARCHS` from `.env` to the image
(default `80;86;89;90;120`). For a Pascal card, add `61`, for example
`CUDA_ARCHS=61;86`.

# model-service

An OpenAI-compatible endpoint in front of local inference engines. A model is
loaded on its first request, kept in VRAM while in use, and unloaded after it
has been idle (30 minutes by default) or when another model needs the space.

It is not an inference engine. Each engine is a stock or forked server build
installed in the image under `/opt/engines/<name>/` and run as a child process;
the service starts it, waits for its health check, and proxies requests to it.

## API

| Route | Behaviour |
|---|---|
| `GET /health` | Service liveness; loads nothing |
| `GET /v1/models` | Configured models, in config order |
| `POST /v1/chat/completions`, `POST /v1/completions` | Loads the model named in `model` if needed, then streams the engine's response unchanged |

Errors use the OpenAI error shape: `404 model_not_found`, `503
model_load_failed` and `503 engine_unavailable`. A request for a model that is
still loading waits up to `load_timeout_secs`.

## Configuration

Copy `config/example.toml` to `config/config.toml` and `.env.example` to `.env`
(both gitignored) and adjust paths. The file is read from `--config`, `MODEL_SERVICE_CONFIG`, or
`/etc/model-service/config.toml`.

- `[engines.NAME]`: `command`, optional `env`, `listen_args` (default
  `["--host", "127.0.0.1", "--port", "{port}"]`) and `health_path` (default
  `/health`).
- `[[models]]`: `id`, `engine`, engine `args`, `vram_mib`, and an optional
  `idle_unload_secs` override (`0` keeps the model loaded).
- `[gpu] vram_budget_mib`: models are admitted against this budget using their
  declared `vram_mib`. Idle models are evicted least recently used first; a
  model with requests in flight is never evicted, so a request that needs its
  space waits.

VRAM accounting is declarative: the service does not query the GPU and does not
see other processes' usage.

## Running

```sh
cp .env.example .env
cp config/example.toml config/config.toml
docker compose up -d --build
curl http://127.0.0.1:8090/v1/models
```

The NVIDIA Container Toolkit is required. The llama.cpp engines are built for
CUDA architecture 86 (RTX 30 series); override the `CUDA_ARCHITECTURES` build
argument for other GPUs.

The image always contains engine `llamacpp`. The other engines are built only
when their switch is set to `on` in `.env`: `ENGINE_LLAMACPP_SENSENOVA_LOOP`,
`ENGINE_LIGHTLLM_SENSENOVA_LOOP` and `ENGINE_TENSORFOLD`. A model whose engine
was not built fails to load.

## Models

4-bit is the default quantization level for every model here: Q4_K_M for GGUF,
AWQ or NVFP4 4-bit for safetensors, and a 4-bit KV cache where the engine has
one. It is the sweet spot between speed, VRAM and quality, so add a model at
4 bits first and use a larger quant only when there is a measured reason to.

### Qwen4 35B-A3B (`qwen4-35b-a3b`)

Runs the `UD-IQ4_XS` files from `unsloth/Qwen4-35B-A3B-GGUF`: download the
`UD-IQ4_XS/` directory to `$MODEL_DIR/qwen4/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/`.
It is a two-file split, a 20.5 GB model and an 11.5 GB n-gram embedding table.
llama.cpp keeps the table memory-mapped from disk, so it uses neither VRAM nor
process memory; keep it on an SSD and do not add `--mlock`. The standard
Q4_K_M model file is 23.7 GB and leaves no room for context on a 24 GB GPU,
which is why this entry uses IQ4_XS. Text only.

Engine `llamacpp` is upstream llama.cpp at the commit pinned in the
`Dockerfile`. The KV cache is 4-bit (`q4_0`) and the MTP head embedded in the
model file drafts tokens (`--spec-type draft-mtp`). Sampling defaults follow
the model card's thinking-mode settings.

Measured on an RTX 3090, 23.1 GB with the single 200,000-token slot allocated:

| Filled context | Decode | Cold prefill |
|---|---|---|
| 2K | 153 tok/s | 2,774 tok/s |
| 105K | 100 tok/s | 3,203 tok/s |
| 188K | 80 tok/s | 2,913 tok/s |

With MTP the GPU holds about 235,000 tokens in total, so two 110,000-token
slots (`-c 220000 -np 2`) also fit: 237 tok/s in total for two short requests
and 136 tok/s at 105K each. Without MTP the same GPU holds 380,000 tokens in total (for example
`-c 380000 -np 4`) at 121 tok/s for a short prompt and 69 tok/s at 94K; MTP
needs about 3 KB more per token of context. Output quality with the 4-bit KV
cache has not been measured.

### Qwen4 35B-A3B OBLITERATED (`qwen4-35b-a3b-obliterated`)

Runs `Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf` from
`$MODEL_DIR/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED/` on engine `llamacpp` with a
4-bit KV cache. The file has no MTP head, so the entry sets no `--spec-type`;
with `draft-mtp` llama.cpp aborts at load ("MTP block missing"). Text only.

Measured on an RTX 3090 without drafts: 135 tok/s at 2K of filled context, 106
at 31K, 68 at 105K and 48 at 190K. The GPU holds about 290,000 tokens in total,
so `-c 288000 -np 4` gives four 72,000-token slots (304 tok/s in total for four
short requests, 120 at 70K each).

### Qwen3.8 27B OBLITERATED on TensorFold (`qwen3.8-27b-obliterated`)

Runs `Honkware/Qwen3.8-27B-OBLITERATED-exl3-4.0bpw` on engine `tensorfold`
(release binary pinned in the `Dockerfile`, built with `ENGINE_TENSORFOLD=on`)
with the stock `z-lab/Qwen3.8-27B-DFlash2` drafter, an FP8 KV cache, one
160,000-token stream, tool calls and image input (PNG, JPEG, WebP).

The published checkpoint does not serve images as it is:

- Its vision tower is EXL3-quantized, which TensorFold does not load.
  `vision-transplant` writes a copy with the unquantized tower of the stock
  model. Where the checkpoint keeps vision tensors unquantized they equal the
  stock ones, so the tower is not part of the OBLITERATED edit; the language
  model is copied unchanged.
- Its chat template has no image or tool-call path, so the entry passes the
  stock template with `--chat-template`.

To prepare the files (the stock tower and template come from
`TensorFold/Qwen3.8-27B-MLX-4bit`):

```sh
cargo run --release --bin vision-transplant -- \
    <Honkware snapshot dir> <TensorFold MLX snapshot dir> /tmp/stockvis
cp -rL /tmp/stockvis "$MODEL_DIR/tensorfold/qwen3.8-27b-oblit-exl3-stockvis"
cp <TensorFold MLX snapshot dir>/chat_template.jinja \
    "$MODEL_DIR/tensorfold/qwen3.8-27b-oblit-exl3-stockvis/chat_template.stock.jinja"
cp -rL <DFlash2 snapshot dir> "$MODEL_DIR/tensorfold/Qwen3.8-27B-DFlash2"
```

`vision-transplant` links the files it does not rewrite, so `cp -rL` is what
makes the result self-contained.

On an RTX 3090 the model takes 15.79 GiB with the vision tower (14.25 GiB
without) and the 160,000-token stream 5.78 GiB: 22,317 MiB in total. TensorFold
also keeps a prompt cache in host memory, 4 GiB here. Replies reason by default;
a request can send `chat_template_kwargs {"enable_thinking": false}`.

### SenseNova Loop 9B (`sensenova-loop-9b`)

Runs the official GGUF files from `sensenova/SenseNova-Loop-9B-GGUF`, including
the vision projector and the embedded MTP head for speculative decoding.

Engine `llamacpp-sensenova-loop` is llama.cpp built from the unmerged upstream
pull request [#32588](https://github.com/ggml-org/llama.cpp/pull/32588) at the
commit pinned in the `Dockerfile`. That commit requires the canonical GGUF
metadata keys, so GGUF files exported before the pull request settled may need
re-downloading. The pull request adds no CUDA-specific kernels and its authors
have not verified full numerical parity with the reference implementation.

### SenseNova Loop 9B on LightLLM (`sensenova-loop-9b-lightllm`)

Runs the official AWQ 4-bit checkpoint `sensenova/SenseNova-Loop-9B-AWQ`.
Download the whole repository, including its `mtp/` directory, to
`$MODEL_DIR/sensenova/SenseNova-Loop-9B-AWQ`. Text only: vision and audio are
disabled.

Engine `lightllm-sensenova-loop` is LightLLM built from the unmerged pull
request [#1757](https://github.com/ModelTC/LightLLM/pull/1757) at the commit
pinned in the `Dockerfile`, with `engines/lightllm-sensenova-loop/int4-kv.patch`
applied. The patch lets this model use LightLLM's existing 4-bit KV cache and
passes `--llm_kv_quant_group_size` through; groups of 32 store 4.5 bits per
value.

Measured on an RTX 3090 with MTP at 4 draft tokens and 4 concurrent requests,
400-token generations:

| KV cache | Context per request | VRAM | 1 request | 4 parallel (total) |
|---|---|---|---|---|
| FP8 | 114,688 | 22.3 GB | 137 tok/s | 283 tok/s |
| 4-bit, groups of 8 | 163,840 | 23.0 GB | 125 tok/s | 246 tok/s |
| 4-bit, groups of 32 (shipped) | 204,800 | 22.1 GB | 125 tok/s | 257 tok/s |

The FP8 row needs changes not included here: LightLLM's FP8 KV kernels require
an RTX 40 series or newer GPU.

These speeds are for short prompts. With real 105K-token contexts the 4-bit KV
cache falls to 15 tok/s for one request and 17 tok/s total for four, against 62
and 99 for FP8: LightLLM's 4-bit attention kernel is slow once the cache is
full. The KV cache is one pool shared by all requests
(`--max_total_token_num`); `--max_req_total_len` caps a single request. Loading
takes about 40 seconds. The engine adds roughly 15 GB to the image.

Measurements for every model and engine tried, including speed at filled context lengths, are in
[docs/benchmarks.md](docs/benchmarks.md).

## Adding an engine

Add a build stage to the `Dockerfile` that installs into `/opt/engine`, copy it
to `/opt/engines/<name>/` in the final stage, and add an `[engines.<name>]`
entry. Anything that serves the OpenAI routes over HTTP on a given port and
exposes a health endpoint fits.

## Development

```sh
cargo test --features test-support
```

The integration tests drive the service against a mock engine binary; no GPU
is needed.

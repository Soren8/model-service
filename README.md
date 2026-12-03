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

Copy `config/example.toml` to `config/config.toml` (gitignored) and adjust
paths. The file is read from `--config`, `MODEL_SERVICE_CONFIG`, or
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
cp compose.example.yaml compose.yaml
cp config/example.toml config/config.toml
MODEL_DIR=/path/to/models docker compose up -d --build
curl http://127.0.0.1:8090/v1/models
```

The NVIDIA Container Toolkit is required. The image is built for CUDA
architecture 86 (RTX 30 series); override the `CUDA_ARCHITECTURES` build
argument for other GPUs.

## Models

### SenseNova Loop 9B (`sensenova-loop-9b`)

Runs the official GGUF files from `sensenova/SenseNova-Loop-9B-GGUF`, including
the vision projector and the embedded MTP head for speculative decoding.

Engine `llamacpp-sensenova-loop` is llama.cpp built from the unmerged upstream
pull request [#32588](https://github.com/ggml-org/llama.cpp/pull/32588) at the
commit pinned in the `Dockerfile`. That commit requires the canonical GGUF
metadata keys, so GGUF files exported before the pull request settled may need
re-downloading. The pull request adds no CUDA-specific kernels and its authors
have not verified full numerical parity with the reference implementation.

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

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
- `[[models]]`: `id`, `engine`, engine `args`, `vram_mib`, and optionally
  `idle_unload_secs` (`0` keeps the model loaded), `aliases` (other names
  requests may use; the request reaches the engine unchanged, so the engine
  must accept them as well) and `env` (set on top of the engine's `env`).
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
`ENGINE_LIGHTLLM_SENSENOVA_LOOP`, `ENGINE_TENSORFOLD`, `ENGINE_VLLM_QWEN4` and
`ENGINE_VLLM_MUSE` (default `on`). A model whose engine was not built fails to
load.

## Models

4-bit is the default quantization level for every model here: Q4_K_M for GGUF,
AWQ or NVFP4 4-bit for safetensors, and a 4-bit KV cache where the engine has
one. It is the sweet spot between speed, VRAM and quality, so add a model at
4 bits first and use a larger quant only when there is a measured reason to.

### Muse Glimmer 1.5 30B uncensored (`muse-glimmer-1.5-uncensored` & `muse-glimmer-1.5-uncensored-tp2`)

The default model (`muse-glimmer-1.5-uncensored`, single-GPU RTX 3090): first
in `config/example.toml`, and it answers to `local`, `local-model`, and `local-uncensored`. Engine
`vllm-muse` is built with `ENGINE_VLLM_MUSE=on` (the default in `.env.example`
and `compose.yaml`) from the pinned nightly vLLM wheel
`0.36.0rc1.dev648+g1d6fc7f9a` (`wheels.vllm.ai`, SHA-256 verified) with
`engines/vllm-muse/sm86-fp8-splitkv.patch` applied:

- custom SM86 FP8 `e5m2` Split-KV Triton kernel (`sm120_swa_splitkv.py`) with
  bit-exact `(u8 << 8)` E5M2→FP16 unpack, folded KV scales, and full-rate
  142 TFLOPs FP16 PV accumulation (exact FP32 QK logits by default;
  `VLLM_SM86_FP8_QK_FP16=1` opts into FP16 QK MMA);
- zero-sync FlashInfer decode routing (`flashinfer.py`) with FULL CUDA graphs
  enabled for both the target model and the non-causal DFlash-2 drafter;
- `attention.py` guard relaxed to allow `fp8_e5m2` KV on weight-only NVFP4
  checkpoints, and `qwen3_dflash.py` patched to skip the redundant 2.51 GiB
  draft `lm_head` allocation so vision fits on a single 24 GB GPU with zero CPU
  offload;
- `shmfix/sitecustomize.py` + `VLLM_MQ_MAX_CHUNK_BYTES_MB=1` + `NCCL_CUMEM_*`
  so tensor parallel fits within container `/dev/shm`.

Weights are `d3vilbug/Muse-Glimmer-1.5-30B-Uncensored-NVFP4` under
`$HF_CACHE_DIR/models/muse-glimmer-1.5-uncensored-nvfp4` with Meta's official
`Muse-Glimmer-1.5-30B-NVFP4-assistant` DFlash-2 drafter (`K=7`) under
`$HF_CACHE_DIR/models/muse-glimmer-1.5-nvfp4-assistant`, `HummingNvFp4` W4A16
backend, `fp8_e5m2` KV cache, `FLASHINFER` backend, block size 128, vision
encoder on GPU (`{"image":4,"video":0}`), and `204,800`-token window.

- **Single-GPU (`muse-glimmer-1.5-uncensored`, `-tp 1`, utilization `0.92`):**
  `271,523`-token KV pool (1 sequence up to 204,800 tokens). 5-category mean
  decode (`prose, code, json, math, qa`, 350W RTX 3090): **165.4 / 177.4 /
  152.4 / 143.0 / 129.7 tok/s** at `4K / 16K / 65K / 120K / 200K` (`24.3–29.2
  ms/step`, cold prefill `1,366 → 933 tok/s`).
- **Dual-GPU (`muse-glimmer-1.5-uncensored-tp2`, `-tp 2`, `MODEL_SERVICE_GPU=0,1`,
  `--max-num-seqs 4`, utilization `0.80`):** `2,181,867`-token KV pool
  (`10.65×` 200K beside a desktop on GPU 0; ~2.9M headless at `0.92`). Move
  `aliases = ["local", "local-model", "local-uncensored"]` (and `--served-model-name`) to this
  entry to make dual-GPU the default. Measured at 2× 350W (`0.0s` thermal
  slowdown):

  | Concurrency | 4K | 32K | 120K | 200K |
  |---|---:|---:|---:|---:|
  | 1× agent (tok/s) | 198.9 | 200.6 | 185.0 | 153.1 |
  | 2× agents (each / agg) | 167.3 / 334.7 | 152.3 / 304.6 | 137.9 / 275.7 | 137.9 / 275.8 |
  | 4× agents (each / agg) | 128.6 / 514.4 | 129.0 / 516.1 | 107.7 / 430.7 | 94.9 / 379.7 |

  Cold aggregate prefill: `1,795 / 1,739 / 1,490 / 1,325 tok/s` across `4K /
  32K / 120K / 200K`. Details in [docs/benchmarks.md](docs/benchmarks.md).

### Qwen3.8-27B Coletti uncensored (`qwen3.8-27b-coletti`)

Engine `vllm` is the unpatched vLLM tree of the
[`vllm-qwen4`](#vllm-for-qwen4-on-two-rtx-3090s-vllm-qwen4) build, without its
overlays or KV patches, so it needs `ENGINE_VLLM_QWEN4=on` and both GPUs
(`MODEL_SERVICE_GPU=0,1`).

Tensor parallel over both cards, FP8 KV, two requests of up to 131,072 tokens.
Reasoning effort is `medium` unless a request sends `chat_template_kwargs:
{"reasoning_effort": "xhigh"|"medium"|"low"}`. Vision and tool calls work with
the drafter on.

Weights are `leminkozey/Qwen3.8-27B-Uncensored-W4A16-AutoRound` (AutoRound
W4A16, group 128, 22.1 GB). Its embedding and LM head are packed 4-bit, which
this vLLM cannot load (`There is no module or parameter named
'embed_tokens.weight_packed'`). The repository keeps the BF16 originals
(`model-00006-of-00007.safetensors.bak_embed`,
`model-00007-of-00007.safetensors.bak`) and the pre-quantization
`config.json.bak-quant` and `model.safetensors.index.json.bak-quant`. The entry
serves `$HF_CACHE_DIR/local/qwen38-27b-coletti-w4a16/`, a folder of relative
symlinks into that repository's snapshot, built by hand:

- `model-00001-of-00007.safetensors` to `model-00005-of-00007.safetensors` and
  `model_extra_tensors.safetensors`: linked unchanged;
- `config.json` -> `config.json.bak-quant`;
- `embed-bf16.safetensors` -> `model-00006-of-00007.safetensors.bak_embed`;
- `lm_head-bf16.safetensors` -> `model-00007-of-00007.safetensors.bak`;
- every non-weight file (tokenizer, chat template, processor and generation
  config, `quantization_config.json`): linked unchanged;
- `norm.safetensors`, a real file: the one tensor
  `model.language_model.norm.weight` copied out of shard 6, whose other content
  is the packed embedding;
- `model.safetensors.index.json`, a real file: the repository's index with the
  packed embedding and LM head keys dropped and
  `model.language_model.embed_tokens.weight`, `lm_head.weight` and
  `model.language_model.norm.weight` mapped to the three files above.

The drafter is `z-lab/Qwen3.8-27B-DFlash2` at 7 drafts, from the Hugging Face
cache. It was trained on stock Qwen3.8-27B; no drafter trained on Coletti's
model exists (`wyattearp/Qwen3.8-27B-DFlash2` is byte-identical to z-lab's).

Measured on two RTX 3090s, one request, generation on a cached prompt and cold
prompt reading:

| Filled context | 2K | 31K | 75K | 126K |
|---|---|---|---|---|
| DFlash2 (tok/s) | 153.8 | 108.2 | 101.1 | 93.1 |
| No drafter (tok/s) | 69.1 | 65.7 | 61.6 | 57.3 |
| Prompt reading (tok/s) | ~1,700 | ~1,580 | ~1,370 | ~1,150 |

Aider polyglot (225 exercises, whole edit format, 2 tries, effort medium):
148/225 (65.8%). Details in [docs/benchmarks.md](docs/benchmarks.md).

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

| Filled context | Decode | Cold prefill † |
|---|---|---|
| 2K | 153 tok/s | 2,774 tok/s |
| 105K | 100 tok/s | 3,203 tok/s |
| 188K | 80 tok/s | 2,913 tok/s |

† Inflated past 2K: each longer prompt reused the previous one's cached prefix. To be re-measured.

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

### TensorFold engine (`tensorfold`)

Built with `ENGINE_TENSORFOLD=on` from the release binary pinned in the
`Dockerfile`, with what its image input (`--vision`) loads at run time:
cuBLASLt 13 and the JPEG and WebP decoders. `config/example.toml` has the
engine entry and no model for it. A model entry passes the checkpoint as the
first of its `args`.

`vision-transplant SRC_DIR STOCK_DIR DST_DIR` prepares EXL3 checkpoints whose
vision tower is EXL3-quantized, which TensorFold does not load: it writes a
copy with the unquantized `vision_tower.*` tensors of a stock MLX checkpoint in
place of `model.visual.*`. It links the files it does not rewrite, so copy the
result with `cp -rL`. `docs/benchmarks.md` has the case it was written for.

### vLLM for Qwen4 on two RTX 3090s (`vllm-qwen4`)

Built with `ENGINE_VLLM_QWEN4=on`; it adds about 10 GB to the image. vLLM
`0.1.dev26393+gf247de72b` is published only in the `vllm/vllm-openai:qwen4`
image. The build fetches the one layer of that image holding the vllm package,
by digest, and runs it on Python 3.12 with the dependencies pinned in
`engines/vllm-qwen4/requirements.txt` (torch 2.14.0+cu132, NCCL 2.31.2). On top:

- the sm_86 kernel overlays of
  [lulakien/qwen4-35b-a3b-2x3090](https://github.com/lulakien/qwen4-35b-a3b-2x3090)
  (`skinny86 hostar_ce hostll draftw8 qsa86 w8dense pov gdn86 hcfuse moefast`,
  set "d" in `docs/benchmarks.md`; `w8dense` quantizes the dense projections to
  int8 at load);
- `kv4.patch` and `kv4-indexer.patch`, which make `--kv-cache-dtype nvfp4` and
  FP8 indexer keys work on sm_86;
- the recurrent-depth plugin of
  [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen) with
  `looped-plugin-tp.patch` (tensor parallel, and the looped class registered
  under the stock architecture name);
- `shmfix/sitecustomize.py`, which keeps vLLM's worker queues and the overlays'
  all-reduce buffer out of `/dev/shm`, so tensor parallel runs within the
  container's `shm_size`.

The build also keeps the vllm package as it was before these changes in
`/opt/engines/vllm-qwen4/stock/`; engine `vllm` puts it first on `PYTHONPATH`.

The engine's models are read from the Hugging Face cache, mounted read-only at
`/hf` from `HF_CACHE_DIR` (default `~/.cache/huggingface`).

The engine needs both GPUs: set `MODEL_SERVICE_GPU=0,1`. Its models declare the
whole `vram_budget_mib`, because the budget is one number and they fill both
cards to `--gpu-memory-utilization 0.875` (about 21 and 18 GiB with the desktop
on GPU 0). With two GPUs passed, the llama.cpp entries also see both and split
across them unless given `-sm none`.

The FlashInfer kernels for the 4-bit KV cache and the all-reduce extension are
compiled during the image build. Triton kernels compile on the first load and
during the first requests, into the container's own filesystem, so they are
kept across restarts but not when the container is recreated. Outside the
service, loads took 70 to 100 seconds with warm caches and up to about 170
seconds on a first start, within the default `load_timeout_secs` of 300.

#### Qwen4 35B-A3B Jaython Heretic (`qwen4-35b-a3b-jaython-heretic`)

Read from the Hugging Face cache at
`hub/models--local--Qwen4-35B-A3B-W4A16-Jaython-Heretic/snapshots/transplant-1/`.
It is not a hub repository: it is the stock
`Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE` checkpoint with the 52 BF16 tensors
listed in `heretic_patch_manifest.json` of
`Jaython/Qwen4-35B-A3B-FP8-Uncensored` (Heretic ARA, trial 100) copied in, which
rewrites five shards.

No looping, vision tower on, MTP with 2 drafts, 4-bit main KV (`nvfp4`), FP8
indexer keys and an fp16 GDN state. 4 requests of up to 200,000 tokens share a
KV pool of 1,252,459 tokens.

#### Qwen4 35B-A3B looped (`qwen4-35b-a3b-looped`)

Read from the Hugging Face cache: `Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE` and,
from `sliderforthewin/Looped-Qwen4-35B-A3B`, `ckpt_best_alesha_v3.safetensors`
with its `.json`. The entry names their snapshot directories, so a newer
revision needs its path updated.

The adapter re-runs layers 12 to 27 for 3 passes per token; the entry's `env`
turns the plugin on, which is otherwise installed but inactive. Otherwise the
arguments of the entry above. Each pass keeps its own KV, so the pool is
smaller: 678,688 tokens text only (`--language-model-only`), where 4 requests
run at 357 to 474 tok/s in total, and about 595,000 with the vision tower.
`VLLM_LOOPED_NUM_PASSES = "2"` is faster and holds more context.

#### Limits

- sm_86 only, and tested only on two RTX 3090s without NVLink: the overlays and
  the 4-bit KV patches target that pair.
- Output quality with the 4-bit KV cache was measured only on a partial Aider
  polyglot run.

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

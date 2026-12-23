# Benchmarks and engine notes

Measurements taken on one RTX 3090 (24 GB, 936 GB/s, compute capability 8.6) on 2026-12-03,
except the [two-card section](#two-rtx-3090s-qwen4-35b-a3b-on-vllm-tensor-parallel).
Unless a row says otherwise: 4-bit weights, temperature 0, 400 generated tokens, and a prompt of
about 40 tokens. "Total" is the sum over parallel requests.

The main lesson: **a context that is allocated costs nothing; a context that is filled costs most
of the speed.** Every looped model here re-reads its KV cache once per loop for each token, so
generation at 100K tokens of context is bound by memory bandwidth, and parallel requests cannot
share that work. Short-prompt figures do not predict agent workloads. Always run the filled test
(see [Method](#method)).

## Context sweep

> **Prompt-reading (prefill) figures marked † are inflated.** Those sweeps built each longer prompt
> from the previous point's text, so the engine reused the cached prefix and only read the new
> tokens. The first (shortest) point of each run is correct; later points read too high. They are
> due to be re-measured. Sections that say they used fresh prompts per point are not affected.

Every setup measured the same way (see [Method](#method)): generation speed from the cached
second pass, prefill from the first. Raw rows are in
[data/context-sweep-rtx3090.csv](data/context-sweep-rtx3090.csv).

![Speed by filled context length](data/context-sweep-rtx3090.png)

| Setup | Filled context | 1 request (tok/s) | 4 requests, total (tok/s) | Cold prefill, 1 request (tok/s) † |
|---|---|---|---|---|
| Dory 4B, vLLM, FP8 KV, 2 loops (4 × 200K) | 2K | 127.2 | 457.7 | 4873 |
| Dory 4B, vLLM, FP8 KV, 2 loops (4 × 200K) | 31K | 112.1 | 316.9 | 3995 |
| Dory 4B, vLLM, FP8 KV, 2 loops (4 × 200K) | 105K | 87.8 | 156.9 | 2351 |
| Dory 4B, vLLM, FP8 KV, 2 loops (4 × 200K) | 174K | 72.9 | 88.6 | 1810 |
| Dory 4B, vLLM, FP8 KV, 4 loops (4 × 200K) | 2K | 78.1 | 279.7 | 3158 |
| Dory 4B, vLLM, FP8 KV, 4 loops (4 × 200K) | 31K | 68.5 | 190.3 | 2368 |
| Dory 4B, vLLM, FP8 KV, 4 loops (4 × 200K) | 105K | 52.9 | 77.8 | 1382 |
| Dory 4B, vLLM, FP8 KV, 4 loops (4 × 200K) | 174K | 43.5 | 48.4 | 1064 |
| Dory 4B, vLLM, BF16 KV, wavefront, 4 loops (1 × 120K) | 2K | 150.7 |  | 2874 |
| Dory 4B, vLLM, BF16 KV, wavefront, 4 loops (1 × 120K) | 31K | 104.6 |  | 1836 |
| Dory 4B, vLLM, BF16 KV, wavefront, 4 loops (1 × 120K) | 105K | 51.7 |  | 904 |
| Dory 4B, llama.cpp, q4_0 KV, 2 loops (4 × 200K, 14.3 GB) | 2K | 96.8 | 255.5 | 3732 |
| Dory 4B, llama.cpp, q4_0 KV, 2 loops (4 × 200K, 14.3 GB) | 31K | 77.6 | 153.1 | 3436 |
| Dory 4B, llama.cpp, q4_0 KV, 2 loops (4 × 200K, 14.3 GB) | 105K | 50.2 | 74.6 | 2877 |
| Dory 4B, llama.cpp, q4_0 KV, 2 loops (4 × 200K, 14.3 GB) | 174K | 38.2 | 49.7 | 3271 |
| SenseNova Loop 9B, LightLLM, FP8 KV, MTP 4 (4 × 114K) | 2K | 111.4 | 280.4 | 2135 |
| SenseNova Loop 9B, LightLLM, FP8 KV, MTP 4 (4 × 114K) | 31K | 91.9 | 169.6 | 1961 |
| SenseNova Loop 9B, LightLLM, FP8 KV, MTP 4 (4 × 114K) | 105K | 62.3 | 99.2 | 1650 |
| SenseNova Loop 9B, llama.cpp fork, q4_0 KV, MTP 2 (4 × 163K, 22.2 GB) | 2K | 104.8 | 241.7 | 2200 |
| SenseNova Loop 9B, llama.cpp fork, q4_0 KV, MTP 2 (4 × 163K, 22.2 GB) | 31K | 81.2 | 136.7 | 2163 |
| SenseNova Loop 9B, llama.cpp fork, q4_0 KV, MTP 2 (4 × 163K, 22.2 GB) | 105K | 51.5 | 68.7 | 2053 |
| SenseNova Loop 9B, llama.cpp fork, q4_0 KV, MTP 2 (4 × 163K, 22.2 GB) | 158K | 41.8 | 58.2 | 3075 |
| Inkling 2 Mini, llama.cpp, q4_0 KV (4 × 117K) | 2K | 86.9 | 181.3 | 1821 |
| Inkling 2 Mini, llama.cpp, q4_0 KV (4 × 117K) | 30K | 78.4 | 154.7 | 1607 |
| Inkling 2 Mini, llama.cpp, q4_0 KV (4 × 117K) | 113K | 60.4 | 98.7 | 1068 |
| Inkling 2 Mini, llama.cpp, q4_0 KV, DSpark 3 drafts (4 × 40K, 21.7 GB) | 2K | 133.2 | 170.6 | 1848 |
| Inkling 2 Mini, llama.cpp, q4_0 KV, DSpark 3 drafts (4 × 40K, 21.7 GB) | 30K | 95.0 | 122.3 | 1629 |
| Qwen3.8-27B, llama.cpp, q4_0 KV (4 × 82K, 23.7 GB) | 2K | 43.3 | 134.0 | 1201 |
| Qwen3.8-27B, llama.cpp, q4_0 KV (4 × 82K, 23.7 GB) | 31K | 36.2 | 86.9 | 1262 |
| Qwen3.8-27B, llama.cpp, q4_0 KV (4 × 82K, 23.7 GB) | 73K | 29.3 | 55.7 | 1564 |
| Qwen3.8-27B, TensorFold, FP8 KV, DFlash2 (1 × 131K, 21.9 GB) | 2K | 123.0 |  | 1180 |
| Qwen3.8-27B, TensorFold, FP8 KV, DFlash2 (1 × 131K, 21.9 GB) | 31K | 87.3 |  | 1040 |
| Qwen3.8-27B, TensorFold, FP8 KV, DFlash2 (1 × 131K, 21.9 GB) | 73K | 77.0 |  | 1235 |
| Qwen3.8-27B, TensorFold, FP8 KV, DFlash2 (1 × 131K, 21.9 GB) | 105K | 59.0 |  | 1719 |
| Qwen3.8-27B Coletti uncensored (oQ4e), TensorFold, FP8 KV, DFlash2 (1 × 131K, 22.6 GB) | 2K | 122.7 |  | 1178 |
| Qwen3.8-27B Coletti uncensored (oQ4e), TensorFold, FP8 KV, DFlash2 (1 × 131K, 22.6 GB) | 31K | 85.5 |  | 1039 |
| Qwen3.8-27B Coletti uncensored (oQ4e), TensorFold, FP8 KV, DFlash2 (1 × 131K, 22.6 GB) | 75K | 70.9 |  | 1188 |
| Qwen3.8-27B Coletti uncensored (oQ4e), TensorFold, FP8 KV, DFlash2 (1 × 131K, 22.6 GB) | 108K | 59.1 |  | 1729 |
| Qwen3.8-27B, TensorFold, FP8 KV, no drafter (4 × 36K) | 2K | 49.1 | 98.6 | 1192 |
| Qwen3.8-27B, TensorFold, FP8 KV, no drafter (4 × 36K) | 31K | 35.7 | 59.4 | 1055 |
| Qwen3.8-27B, TensorFold, FP8 KV, no drafter (2 × 76K) | 2K |  | 74.2 (2 requests) |  |
| Qwen3.8-27B, TensorFold, FP8 KV, no drafter (2 × 76K) | 31K |  | 46.6 (2 requests) |  |
| Qwen3.8-27B, TensorFold, FP8 KV, no drafter (2 × 76K) | 71K |  | 31.5 (2 requests) |  |

- Gemma 4 draft models. 12B: `mlx-community/gemma-4-12B-it-4bit` on TensorFold and
  `cyankiwi/gemma-4-12B-it-AWQ-INT4` on vLLM, one RTX 3090, 131K window. 31B:
  `mlx-community/gemma-4-31b-it-4bit` on TensorFold on one card (32K window, the most that fits
  beside the drafter) and `cyankiwi/gemma-4-31B-it-AWQ-4bit` on vLLM over both cards (64K window).
  Generation speed of one stream after the prompt is cached:

  | Setup | 2K | 14K or 31K | 26K or 75K | 57K or 108K |
  |---|---|---|---|---|
  | 12B TensorFold, no drafter | 79.0 | 72.3 | 57.1 | 65.3 |
  | 12B TensorFold, MTP assistant (`google/gemma-4-12B-it-assistant`) | 198.9 | 124.3 | 94.2 | 87.4 |
  | 12B vLLM, no drafter | 78.3 | 68.6 | 57.7 | 51.7 |
  | 12B vLLM, DFlash (`z-lab/gemma4-12B-it-DFlash`, 15 drafts) | 138.8 | 69.8 | 34.1 | 26.5 |
  | 31B TensorFold, no drafter | 34.9 | 31.3 | 46.9 |  |
  | 31B TensorFold, MTP assistant (`google/gemma-4-31B-it-assistant`) | 89.7 | 72.3 | 90.7 |  |
  | 31B vLLM, two cards, no drafter | 52.9 | 50.0 | 47.6 | 42.1 |
  | 31B vLLM, two cards, DFlash2 (`RedHatAI/gemma-4-31B-it-speculator.dflash2`, 7 drafts) | 128.8 | 103.9 | 77.2 | 66.6 |

  The 12B columns are 2K, 31K, 75K and 108K; the 31B columns are 2K, 14K, 26K and 57K.
  - TensorFold 1.3.8 on CUDA takes only the MTP assistant or an original-format DFlash drafter for
    Gemma 4, and refuses `z-lab/gemma4-12B-it-DFlash` (`BadDraftConfig`) and every DFlash2
    drafter. It also refuses `--kv-cache fp8` for Gemma 4 (bf16 caches only).
  - vLLM loads Red Hat's 31B DFlash2 drafter (mean accepted length 2.6 to 3.5). The kernel build
    for its candidate selector needs the CUDA 13 toolkit (`CUDA_HOME` at `cuda13-home`), not the
    default one. `shawon/gemma-4-31B-it-DFlash2` loads but no draft is ever accepted; it was
    deleted. `aaaalex111/gemma4-12b-it-DFlash2` has Gemma-style layers (`gelu_pytorch_tanh`,
    `dflash2_config`), which vLLM's DFlash2 drafter (SiLU only) cannot run.
  - The original DFlash drafter on the 12B helps only below about 30K: from 75K it halves the
    speed (mean accepted length 2.65 of 15 drafts).

  ![Gemma 4 draft models](data/gemma4-drafters-rtx3090.png)

- Gemma 4 12B, preferred setup: vLLM with `cyankiwi/gemma-4-12B-it-AWQ-INT4` and Google's MTP
  assistant at 3 draft tokens (`--speculative-config
  '{"model":"<gemma-4-12B-it-assistant>","num_speculative_tokens":3}'`), one RTX 3090, 131K
  window. It reads prompts fastest and holds its generation speed best at long context.
  - Draft length, one prompt per point (generation speed of one stream, tok/s):

    | Setup | 2K | 31K | 75K | 126K |
    |---|---|---|---|---|
    | vLLM, 1 draft | 129.2 | 98.5 | 81.8 | 70.9 |
    | vLLM, 2 drafts | 153.7 | 133.4 | 100.8 | 82.5 |
    | vLLM, 3 drafts | 170.2 | 138.9 | 113.6 | 89.0 |
    | vLLM, 4 drafts | 169.7 | 136.5 | 106.1 | 83.5 |
    | vLLM, 5 drafts | 174.2 | 141.9 | 107.6 | 82.7 |
    | vLLM, 6 drafts | 172.4 | 138.7 | 106.6 | 80.2 |
    | vLLM, 8 drafts | 133.0 | 68.7 | 40.0 | 23.9 |
    | TensorFold, MTP assistant | 199.2 | 125.4 | 94.1 | 81.7 |

    At 8 drafts vLLM drops below no drafter from 31K, with a mean accepted length still about 3.
    TensorFold's `TF_MTP_DRAFTS` (1, 2, 4, 8) has no effect on Gemma 4: its draft length is fixed.
    With different filler text at the same lengths, TensorFold gave 218.7 / 151.5 / 102.5 / 63.2
    and vLLM at 3 drafts 150.7 / 134.5 / 113.6 / 86.1, so one prompt can move a point by 20%.
  - Reading a new prompt with no cached prefix (tok/s, and wait for the first token):

    | Prompt | TensorFold | vLLM |
    |---|---|---|
    | 2K | 1,608 (1.2 s) | 2,596 (0.7 s) |
    | 31K | 1,509 (20 s) | 1,764 (17 s) |
    | 75K | 1,066 (70 s) | 1,160 (65 s) |
    | 126K | 794 (159 s) | 843 (149 s) |

    The drafter does not change prompt reading. Sweeps before this one built each longer prompt
    from the previous one's text, so their prompt-reading speeds past the first point counted only
    the new tokens and read too high.

  ![Gemma 4 12B MTP draft length and prompt reading](data/gemma4-12b-mtp-draft-length.png)

- Gemma 4 31B on vLLM over both cards (`cyankiwi/gemma-4-31B-it-AWQ-4bit`, tensor parallel 2,
  `--disable-custom-all-reduce`, utilization 0.93): the MTP assistant against Red Hat's DFlash2.
  Use the MTP assistant: DFlash2 is no faster and leaves less room for context (KV pool 106K to
  111K tokens against 160K to 189K with MTP), so it tops out near a 100K window against about 150K.
  Generation speed of one stream (tok/s), one prompt per point:

  | Setup | 2K | 31K | 57K | 84K / 94K | 110K | 147K |
  |---|---|---|---|---|---|---|
  | No drafter | 56.6 | 50.0 | 45.0 | 38.5 | 36.3 | 32.8 |
  | MTP, 2 drafts | 121.3 | 97.5 | 80.9 | 77.9 | 70.4 | 59.0 |
  | MTP, 3 drafts | 132.2 | 104.9 | 79.8 | 70.5 | | |
  | MTP, 4 drafts | 136.7 | 109.0 | 77.0 | 72.9 | 76.3 | 56.0 |
  | MTP, 6 drafts | 140.9 | 87.2 | 76.6 | 62.0 | | |
  | DFlash2, 3 drafts | 115.8 | 90.0 | 75.6 | 61.0 | | |
  | DFlash2, 5 drafts | 135.9 | 106.0 | 77.8 | 77.0 / 79.6 at 94K | | |
  | DFlash2, 7 drafts | 139.2 | 106.2 | 77.5 | 69.0 | | |

  The 2K to 84K columns come from a 90K window; 110K and 147K, and DFlash2 at 94K, from the
  largest window each fits (150K, and 100K for DFlash2). At 2K and 57K the two windows agree within
  5%. MTP at 4 drafts leads up to 31K and at 110K; 2 drafts at 57K and 147K. Mean accepted length
  2.3 to 2.9 for MTP, 2.4 to 3.3 for DFlash2. Reading a new prompt with no cached prefix: 1,520 /
  1,181 / 951 / 771 / 634 / 527 tok/s at 2K / 31K / 57K / 84K / 110K / 147K without a drafter
  (1.3 s, 26 s, 60 s, 108 s, 174 s and 279 s to the first token); MTP is 3 to 7% slower and
  DFlash2 1 to 4% slower.

  ![Gemma 4 31B, MTP assistant against DFlash2](data/gemma4-31b-mtp-dflash2.png)

- Qwen3.8-27B, preferred setup: vLLM over both cards with `cyankiwi/Qwen3.8-27B-AWQ-INT4`, tensor
  parallel 2, FP8 KV and `z-lab/Qwen3.8-27B-DFlash2` at 7 drafts (`--speculative-config
  '{"model":"<Qwen3.8-27B-DFlash2>","method":"dflash","num_speculative_tokens":7}'`). It holds
  about 98 tok/s at 126K, where TensorFold on one card falls to 56.
- Qwen3.8-27B, 4-bit, MTP head against DFlash2. vLLM `f247de72b` over both cards with
  `cyankiwi/Qwen3.8-27B-AWQ-INT4` (4-bit weights in groups of 32, BF16 embeddings, LM head and MTP
  head; 20 GB, too large for one card beside a cache), tensor parallel 2,
  `--disable-custom-all-reduce`, FP8 KV, 131K window; TensorFold 1.3.8 on one card with the MLX 4-bit
  checkpoint and `z-lab/Qwen3.8-27B-DFlash2`. One prompt per point. Generation speed of one stream
  (tok/s):

  | Setup | 2K | 31K | 75K | 126K | KV pool |
  |---|---|---|---|---|---|
  | vLLM, no drafter | 68.2 | 65.0 | 61.0 | 57.5 | 613,589 |
  | vLLM, MTP 1 draft | 93.7 | 88.2 | 84.8 | 77.3 | 517,316 |
  | vLLM, MTP 2 drafts | 102.7 | 95.2 | 96.0 | 79.5 | 494,560 |
  | vLLM, MTP 3 drafts | 98.0 | 92.6 | 102.1 | 77.4 | 479,723 |
  | vLLM, MTP 4 drafts | 96.6 | 97.4 | 97.2 | 84.8 | 463,994 |
  | vLLM, DFlash2, 7 drafts | 123.1 | 115.2 | 107.4 | 97.6 | 344,926 |
  | TensorFold, DFlash2, one card | 132.8 | 98.2 | 66.6 | 56.3 | |

  - On the 27B DFlash2 beats the MTP head at every depth: 15 to 25% over the best MTP count (mean
    accepted length 3.7 against 2.0 to 3.0). The MTP head tops out near 2 to 4 drafts.
  - Prompt reading on vLLM is the same with or without a drafter: about 1,780 / 1,680 / 1,410 / 1,190
    tok/s at 2K / 31K / 75K / 126K (1.1 s, 18 s, 54 s and 106 s to the first token). TensorFold on one
    card reads 1,188 / 1,038 / 829 / 674 tok/s (1.6 s, 30 s, 91 s, 187 s).
  - TensorFold on one card is fastest at 2K, but vLLM on two cards with DFlash2 is ahead from 31K and
    holds 98 tok/s at 126K against 56. The two engines differ in card count here, not only in engine.
  - Served for use as two sequences of up to 131K (`--max-num-seqs 2`, KV pool 304,684 tokens with
    the vision tower on, 339,177 text-only), `--reasoning-parser qwen3 --enable-auto-tool-choice
    --tool-call-parser qwen3_coder`. Images and tool calls work with DFlash2 on.
  - `kaitchup/Qwen3.8-27B-hum-balanced-MTP-16.2GB` fits vLLM on one card, but is a mixed 3- and 4-bit
    AutoRound build (3-bit MLP, 8-bit activations, about 3.5 bits per linear weight), so it was not
    used for this comparison.

  ![Qwen3.8-27B, MTP head against DFlash2](data/qwen38-27b-mtp-dflash2.png)

- Coletti's uncensored Qwen3.8-27B (`albinwoo/Qwen3.8-27B-Uncensored-oQ4e-fp16`, MLX 4-bit with some
  layers at 5 and 6 bits, 17.7 GB) stores its scales, biases and unquantized weights as F16 and F32;
  TensorFold 1.3.8 rejects them (`expected bf16`). A copy with those tensors cast to BF16 loads and
  runs at stock speed with the stock DFlash2 drafter. The model takes 17.1 GiB against 16.1 GiB, so
  a card with more than about 2.5 GB already in use drops the drafter at a 70K window.

  ![Qwen3.8-27B Coletti against stock](data/qwen38-27b-coletti-tensorfold.png)

- Coletti's uncensored Qwen3.8-27B on vLLM over two cards uses `leminkozey/Qwen3.8-27B-Uncensored-W4A16-AutoRound`
  (AutoRound W4A16, group 128, 22.1 GB). Its embedding and LM head are packed 4-bit, which vLLM
  `f247de72b` cannot load (`no parameter named 'embed_tokens.weight_packed'`); the repository keeps
  the BF16 originals and the pre-quantization config as `.bak` files, so a folder of links serves the
  4-bit linear layers with those BF16 tensors (the layout cyankiwi's stock build uses). Same flags as
  stock: FP8 KV, z-lab DFlash2 at 7 drafts, 131K window; KV pool 370,220 tokens.

  | Generation, one stream (tok/s) | 2K | 31K | 75K | 126K |
  |---|---|---|---|---|
  | Coletti, no drafter | 69.1 | 65.7 | 61.6 | 57.3 |
  | Coletti, DFlash2 | 153.8 | 108.2 | 101.1 | 93.1 |
  | Stock (cyankiwi), DFlash2 | 123.1 | 115.2 | 107.4 | 97.6 |

  - Without a drafter Coletti's build matches stock. With DFlash2 it trails stock by 5 to 6% from
    31K (mean accepted length 2.97 against 3.71), the stock-trained drafter agreeing a little less
    often with the uncensored model. One prompt per point.
  - Prompt reading is level with stock: about 1,700 / 1,580 / 1,370 / 1,150 tok/s.
  - No DFlash2 drafter trained on Coletti's model exists: `wyattearp/Qwen3.8-27B-DFlash2` lists it as
    a base model but its weights are byte-identical to z-lab's (same SHA-256).

  ![Qwen3.8-27B Coletti against stock on vLLM](data/qwen38-27b-coletti-vllm.png)

  Parallel requests on the same setup with `--max-num-seqs 4` (KV pool 333,428 tokens with the vision
  tower on), generation per request in tok/s, mean of three prompts (prose, code, JSON):

  | Context per request | 2K | 31K | 62K | 78K | 89K | 126K |
  |---|---|---|---|---|---|---|
  | 1 request | 158 | 138 | 113 | | 106 | 98 |
  | 2 parallel (each / total) | 112 / 224 | 87 / 175 | 69 / 138 | | 68 / 136 | 62 / 124 |
  | 4 parallel (each / total) | 90 / 359 | 50 / 200 | 45 / 180 | 72 / 286 | does not fit | does not fit |

  - Two requests keep 62 tok/s or more each up to 126K. Four give the most total throughput, but
    about 45 to 50 tok/s each from 31K, and the last of four 62K prompts waits 191 s for its first
    token (prompt reading is shared: about 1,300 to 1,600 tok/s in total at any count).
  - 4 x 78K measured faster per request than 4 x 62K in all three repeats; not explained.
  - Prompt seeds before this run were shared between the 1- and 2-request points, so the first
    2-request fills reused a cached prefix; those fills (over 2,000 tok/s) are left out, and the 4-request
    31K and 62K points were re-measured with seeds that include the request count. A 4 x 89K cached pass
    does not fit the pool and re-reads its prompts; it is left out.

  ![Coletti default stack, parallel requests](data/qwen38-27b-coletti-concurrency.png)

- Qwen3.8-27B on TensorFold with its DFlash2 drafter is 2 to 3 times faster than on llama.cpp for
  one request (123 against 43 tok/s short, 77 against 29 at 73K), but the weights, drafter and FP8
  KV leave room for a single 131K context on 24 GB. With `--parallel` 2 or 4 at these context sizes
  TensorFold drops the drafter for lack of memory and is then slower than llama.cpp. Its prompt
  cache keeps host snapshots, so a repeated prompt still re-reads the last few thousand tokens.
- Inkling 2 Mini's DSpark drafter (llama.cpp `--spec-type draft-dspark --spec-draft-n-max 3`,
  drafter from `unsloth/Inkling-2-Mini-GGUF`) lifts one request by 50% short and 22% at 30K, with
  42 to 48% of drafts accepted, but lowers the four-request total and needs about 3 GB plus its
  own cache.
- Qwen3.8-27B Q4_K_M on llama.cpp: weights about 16.5 GB, q4_0 KV about 23 KB per token, so about
  330K tokens in total.
- Dory at 2 loops is the only setup that holds four 170K contexts with usable speed (73 tok/s for
  one request, 89 total for four).
- Dory at 4 loops costs about 40% of the 2-loop speed at every depth (53 against 88 tok/s at 105K
  for one request, 78 against 157 total for four).
- Dory's wavefront decoding is the fastest single-request setup on a short prompt (151 tok/s at 4
  loops) but needs the Triton backend and so BF16 KV on this card; by 105K it has fallen to 52
  tok/s, level with plain 4-loop decoding on FP8 KV, and its cold prefill drops to 900 tok/s.
- SenseNova Loop on the llama.cpp fork (`mission-deny-the-mission/llama.cpp-sensenova-loop` at
  `cd78d55`, `drofn/SenseNova-Loop-9B-8GB-v3-GGUF`, q4_0 KV, MTP 2 drafts) holds four 163K contexts
  in 22.2 GB: 42 tok/s for one request at 158K and 58 total for four. At 105K it is slower than
  LightLLM with FP8 KV (52 against 62, and 69 against 99 total), which cannot go past 114K.
  The official `sensenova/SenseNova-Loop-9B-GGUF` Q4_K_M file does not load on this fork.

### Follow-up runs

Same method; rows are in the CSV under the setup names given.

| Setup (CSV name) | Filled context | 1 request (tok/s) | 4 requests, total (tok/s) | Cold prefill (tok/s) † |
|---|---|---|---|---|
| Qwen3.8-27B, TensorFold, FP8 KV, DFlash2, 160K window (`tf-qwen27-fp8-1x160k`) | 2K / 105K / 152K | 120 / 61 / 46 | | 1,181 / 740 / 1,372 |
| Qwen3.8-27B, TensorFold, FP8 KV, `--drafter-bits 4`, 131K window (`tf-qwen27-fp8-db4-1x131k`) | 2K / 31K / 105K | 124 / 88 / 61 | | 1,199 |
| Qwen3.8-27B, TensorFold, FP8 KV, `--no-drafts`, 131K window (`tf-qwen27-fp8-nodraft-1x131k`) | 2K / 31K / 105K | 42 / 34 / 21 | | 1,181 |
| Qwen3.8-27B, TensorFold, FP8 KV, 200K window, drafter dropped (`tf-qwen27-fp8-db4-1x200k`) | 2K / 105K / 190K | 49 / 27 / 20 | | 1,189 / 748 / 917 |
| Dory 4B, TensorFold, BF16 per-loop KV, 2 loops, 2 × 110K (`tf-dory-l2-bf16-auto`) | 2K / 31K / 105K | 59 / 51 / 36 | 224 / 115 / 38 | 2,970 / 3,083 / 1,950 |
| Qwen3.6-35B-A3B Q4_K_M, llama.cpp, q4_0 KV, 4 × 70K (`qwen36-35b-a3b-llamacpp-q4`) | 2K / 31K / 68K | 182 / 139 / 105 | 400 / 238 / 151 | |
| Qwen4-35B-A3B UD-IQ4_XS, llama.cpp `59b7165`, q4_0 KV, 4 × 95K (`qwen4-35b-a3b-llamacpp-q4-4x95k`) | 2K / 31K / 94K | 121 / 98 / 69 | 294 / 180 / 98 | 2,892 / 3,624 / 5,087 |
| Same, 1 × 380K (`qwen4-35b-a3b-llamacpp-q4-1x380k`) | 190K / 380K | 46 / 29 | | 3,208 / 4,797 |
| Same with `--spec-type draft-mtp`, 4 × 50K (`qwen4-35b-a3b-llamacpp-q4-mtp-4x50k`) | 2K / 31K / 47K | 159 / 138 / 128 | 363 / 256 / 218 | |
| Same with `--spec-type draft-mtp`, 1 × 120K (`qwen4-35b-a3b-llamacpp-q4-mtp-1x120k`) | 2K / 31K / 105K | 153 / 135 / 111 | | |
| Same with `--spec-type draft-mtp`, 1 × 200K, 23.1 GB (`qwen4-35b-a3b-llamacpp-q4-mtp-1x200k`) | 2K / 105K / 188K | 153 / 100 / 80 | | 2,774 / 3,203 / 2,913 |
| Same with `--spec-type draft-mtp`, 2 × 110K, 23.3 GB (`qwen4-35b-a3b-llamacpp-q4-mtp-2x110k`; second column is 2 requests) | 2K / 105K | 166 / 109 | 237 / 136 | |

![One RTX 3090: Qwen4-35B-A3B on Strata and llama.cpp](data/qwen4-llamacpp-1x3090.png)

Re-measured on one unthrottled RTX 3090 at 350 W (`0.0 s` thermal slowdown, distinct non-repeating
prompts, warm mmap n-gram table, 384 generated tokens, temp 0; CSV in
[data/qwen4-1gpu-350w.csv](data/qwen4-1gpu-350w.csv)):

| Setup | Concurrency | 4K | 32K | 105K–120K | 188K–198K | Cold prefill (tok/s) |
|---|---|---:|---:|---:|---:|---:|
| Strata IQ3_XXS + DFlash-2 (`1× 262K`) | 1× | 256.5 | 206.8 | 208.5 (120K) | 186.3 (198K) | 1,628–2,230 |
| `llama.cpp` b13641 UD-IQ4_XS MTP-2 (`1× 200K`) | 1× | 140.2 | 137.6 | 131.7 (120K) | 115.1 (188K) | 2,866–3,596 |
| `llama.cpp` b13641 UD-IQ4_XS no-draft (`1× 200K`) | 1× | 125.8 | 124.3 | 114.5 (120K) | 108.8 (188K) | 3,256–3,748 |
| `llama.cpp` b13641 UD-IQ4_XS MTP-2 (`2× 110K`) | 2× | 200.5 (100.2) | 167.1 (83.5) | 112.8 (56.4, 105K) | — | 3,122–3,189 |
| `llama.cpp` b13641 UD-IQ4_XS MTP-2 (`4× 50K`) | 4× | 284.6 (71.2) | 224.4 (56.1) | 231.3 (57.8, 47K) | — | 3,037–3,191 |

Prior draft-length ablation on `llama.cpp` `59b7165` (cached prompt, total tok/s, CSV setups
`qwen4-35b-a3b-llamacpp-q4-mtpN-1x200k`, `-2x110k`, `-4x50k`; default is 3):

| Draft tokens | 1 × 2K / 31K / 105K / 190K | 2 × 2K / 31K / 105K | 4 × 2K / 31K / 47K |
|---|---|---|---|
| none | 121 / 98 / 69 / 46 | 197 / 140 / 80 | 294 / 180 / (98 at 94K) |
| 1 | 155 / 140 / 99 / 86 | 238 / 185 / 129 | 357 / 252 / 222 |
| 2 | 167 / 142 / 112 / 91 | 262 / 194 / 132 | 377 / 267 / 231 |
| 3 | 152 / 129 / 107 / 84 | 228 / 199 / 144 | 367 / 254 / 236 |
| 4 | 137 / 116 / 92 / 61 | 194 / 172 / 115 | 305 / 216 / 182 |

- Draft lengths 1 to 3 are within about 10% of each other; 4 is 10 to 30% slower.
- Qwen3.8-27B on TensorFold with DFlash2, re-measured (`tf-qwen27-df2-1x160k`,
  `tf-qwen27-df2-2x56k`): one request 124 / 88 / 64 / 57 / 49 tok/s at 2K / 31K / 75K / 109K /
  158K; two requests 132 / 93 / 58 in total at 2K / 31K / 52K each. Four streams at a 22K
  window serve without the drafter (`drafts: copies`).
- Two TensorFold instances each keep an 8 GiB prompt cache in host memory by default
  (`--prompt-cache-gib`).
- vLLM `f247de72b` does not load the W4A16 checkpoint on one card without `--cpu-offload-gb`
  (22.8 GiB allocated before the KV pool); no 3-bit vLLM-format checkpoint was found.

`Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf` (35.5 GB file, 21.1 GB on the card at a 16K window) on
the same llama.cpp build, against the stock IQ4_XS file, on one card and split over two
(`CUDA_VISIBLE_DEVICES=0,1`, `-c 800000 -np 4`). It has no MTP head: `--spec-type draft-mtp`
aborts with "MTP block missing". CSV setups `qwen4-35b-oblit-q4km-llamacpp-*`,
`qwen4-35b-a3b-llamacpp-q4-2gpu-4x200k` and `-mtp2-2gpu-4x200k`.

![OBLITERATED against stock, one and two RTX 3090s](data/qwen4-obliterated-llamacpp.png)

| Four requests, total tok/s | 2K | 31K | 47K | 94K | 190K |
|---|---|---|---|---|---|
| OBLITERATED, one card (4 × 72K) | 304 | 182 | 149 | 120 at 70K | |
| OBLITERATED, two cards | 287 | 181 | 150 | 99 | 59 |
| Stock, no drafts, one card (4 × 95K) | 294 | 180 | 148 | 98 | |
| Stock, no drafts, two cards | 281 | 175 | 147 | 98 | 59 |
| Stock, MTP 2, one card (4 × 50K) | 377 | 267 | 231 | | |
| Stock, MTP 2, two cards | 355 | 247 | 232 | 169 | 125 |

- A second card adds context and no speed: llama.cpp splits the layers over the cards and runs
  them in sequence. One request on two cards: 129 / 103 / 68 / 49 tok/s at 2K / 31K / 105K / 190K
  for OBLITERATED, 159 / 139 / 111 / 89 for stock with MTP 2.
- Two requests on the four-slot two-card server total less than one request at short context
  (OBLITERATED 109 against 129, stock MTP 2 143 against 159) and varied between sessions (92 and
  124 at 31K and 47K).

- On TensorFold the DFlash2 drafter gives Qwen3.8-27B about 3 times the plain speed at every depth.
  One stream with the drafter needs 5.78 GiB at a 160K window and 7.02 GiB at 200K against 5.9 GiB
  available after the weights, so 160K is about the largest window that keeps it. Past that
  TensorFold serves without drafts and says so only in its startup log.
- `--drafter-bits 4` changed neither speed nor memory measurably here.
- TensorFold serves Dory (NVFP4 checkpoint only) although it is not in its model list, but on
  this card it refuses `--kv-cache fp8` ("this CUDA family keeps bf16 caches"), supports per-loop
  KV only, has no drafter, and holds the 3 GiB checkpoint as 16.2 GiB in memory. It is slower than
  vLLM and llama.cpp at every point. The four-request figures are four requests over two streams.
- Qwen4-35B-A3B (`unsloth/Qwen4-35B-A3B-GGUF`, `UD-IQ4_XS`) is a 20.5 GB model file plus an
  11.5 GB n-gram embedding table (`per_layer_token_embd.weight`). llama.cpp keeps the table on
  the CPU side, memory-mapped: the server's anonymous memory stays near 0.4 GB and the table uses
  no VRAM. Do not pass `--mlock`. VRAM is 19.6 GB at an 8K context and 23.6 GB at 400K total, about
  10 KB per token with q4_0 KV; 800K does not fit. The standard Q4_K_M model part is 23.7 GB and
  leaves no room for context on 24 GB.
- The MTP head is in the model file and is enabled with `--spec-type draft-mtp`. Its draft
  context needs about 0.7 GB more, which did not fit beside 4 × 90K. The sweep prompt is
  repetitive text, so the MTP gain on real code may differ. The 380K point filled the window and
  generated only 62 tokens.
- TensorFold 1.3.8 does not serve Qwen4-35B-A3B (`no registered Zig family serves model_type
  qwen4_moe`). Draft PR ashhart/TensorFold#6286 (`cbab8b759`, plus #6290 for `info`) builds for
  sm_86 unpatched with Zig 0.17.0 (`zig build -Dgpu=sm_86`). With
  `aakaashj/Qwen4-35B-A3B-TFQ-Balanced` (3.5-bit experts, 43 GB, FP8 n-gram table memory-mapped
  from SSD) it loads on the 3090 at 20.9 GB with `--parallel 1 --prompt-cache-gib 0 --context
  48000`, but is slow: about 21 tok/s decode at 2K and 31K, and prefill of about 70 tok/s (31 s
  for 1.9K tokens, 420 s for 31K). The PR has BF16 KV only (23,680 bytes per token plus about
  1.1 GiB per stream) and no MTP or drafter for Qwen4. The official
  `TensorFold/Qwen4-35B-A3B-TFQ-Ultra` needs 22.1 GiB text-only.
- For Qwen4-35B-A3B the published 4-bit checkpoints for vLLM and SGLang do not fit one 24 GB
  card: `Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE` is a two-3090 tensor-parallel recipe with 12.0 GiB
  of weights per card, and the SGLang INT4 and NVFP4 builds keep the n-gram table on the GPU or
  target Blackwell. Both engines need unreleased Qwen4 builds (vLLM #71659, SGLang #55182).
- vLLM with Qwen4 support (PR vllm-project/vllm#71659 at `605ea8b64`, installed with
  `VLLM_USE_PRECOMPILED=1` against nightly `2c21c021a`, one-line `_custom_ops.py` patch for the
  `enable_pdl` argument) serves `Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE` on one 3090 only with
  expert weights partly in host RAM. Text-only weights are 22.1 GiB; a plain load runs out of
  memory. Required flags: `--language-model-only --engram-config.disk_offload true` (the default
  pins the 19 GiB n-gram table in host RAM), `VLLM_USE_FLASHINFER_SAMPLER=0` (its JIT needs
  `curand.h`), `--kv-cache-dtype fp8`. With `--cpu-offload-gb 2 --cpu-offload-params experts`
  and CUDA graphs: 65 tok/s at 2K and 6K, prefill about 3,200 tok/s, KV pool 10,601 tokens
  (`qwen4-vllm-w4a16-fp8-off2-graphs`). With 3 GiB offloaded and `--enforce-eager`: 25 tok/s,
  KV pool 38,550 tokens (`qwen4-vllm-w4a16-fp8-off3`). llama.cpp on the same card: 121 tok/s
  (153 with MTP) and 380K tokens.
- TensorFold has no 4-bit KV cache for any model: `--kv-cache` accepts `bf16` or `fp8`.
- Qwen3.8-27B as AWQ INT4 (`avyukth/Qwen3.8-27B-AWQ-INT4`, 18.6 GB) leaves too little of the
  24 GB for the general engines. SGLang 1.0.0 loads it at `--mem-fraction-static 0.86` (0.93
  runs out of memory) with room for 18,161 tokens in total and decodes 46 tok/s at a 2K context
  (`qwen27-sglang-awq`); longer prompts are rejected. vLLM (`55076950`, `--kv-cache-dtype fp8`)
  fails at startup at both 60K and 32K `--max-model-len`: after 17.4 GiB of weights it tries to
  allocate a 12.25 GiB cache in `_init_minimal_kv_cache_for_profiling`.

## Muse Glimmer 1.5 30B on one RTX 3090

Measured on GPU 1 on 2026-12-23: one fresh prompt per point (distinct seeds, same prompt text for
both engines, no prefix-cache hits), 384 generated tokens, temperature 0, reasoning effort
`xhigh`. Both engines have vision enabled. Prefill is prompt tokens over time to first streamed
token; decode is (completion tokens - 1) over the span from first to last streamed token. This is
not the cached second-pass method in [Method](#method); raw rows are in
[data/muse-glimmer-15-context-sweep.csv](data/muse-glimmer-15-context-sweep.csv).

![Muse Glimmer 1.5 filled-context speed](data/muse-glimmer-15-context-sweep.png)

Each cell is prefill / decode, tok/s.

| Filled context (tokens) | llama.cpp DFlash-2 | llama.cpp no drafter | vLLM DFlash-2 | vLLM no drafter |
|---|---:|---:|---:|---:|
| 4,269 | 1,349 / 62.9 | 1,395 / 41.5 | 1,325 / 143.6 | 1,319 / 42.7 |
| 16,560 | 1,440 / 56.1 | 1,455 / 35.8 | 1,321 / 97.7 | 1,317 / 41.9 |
| 32,945 | 1,380 / 57.2 | 1,403 / 30.0 | 1,273 / 71.8 | 1,275 / 41.3 |
| 65,712 | 1,281 / 53.9 | 1,303 / 24.7 | 1,172 / 56.6 | 1,186 / 40.3 |
| 120,172 | 1,145 / 49.5 | 1,160 / 17.3 | 1,047 / 38.6 | 1,067 / 34.0 |

- **llama.cpp, OBLITERATUS uncensored:** `OBLITERATUS/Muse-Glimmer-1.5-30B-OBLITERATED`
  Q4_K_M (16.1 GiB, imatrix with Q6_K head and embeddings) + Meta's INT4 DFlash2 assistant
  (`1.9 GB`) + Meta's official INT4 vision projector (`1.7 GB`), llama.cpp `b13641`
  (`e2bf721db`), 131,072-token window, q4_1 K/V, `-fa on`, one slot. VRAM is 21,944 MiB with the
  drafter and 19,730 MiB without it. This is the largest OBLITERATUS GGUF that fits with vision
  and the drafter on 24 GB; its Q8_0 (27.6 GB) and BF16 (55.5 GB) do not. The OBLITERATUS release
  card reports 0/1,000 hard refusals (98.9% compliance), 98% JailbreakBench compliance,
  GPQA-Diamond 60% and WMDP-Cyber 47% for the release, with vision and tool calling intact; those
  headline figures are for the BF16 release, not a Q4_K_M-specific evaluation.
- OBLITERATUS's BF16 vision projector (3.59 GiB) was tried first. At 131K it left no room for a
  260 MiB DFlash target buffer, which fell back to host copies. Meta's INT4 projector kept
  everything in VRAM and passed a live image test (correctly described a multi-panel chart).
- DFlash2 acceptance against the OBLITERATED target was only 7.8% to 9.0% over the sweep (mean
  accepted length 2.1 to 2.3). Without a drafter, llama.cpp decode falls steeply with depth
  (41.5 to 17.3 tok/s); with DFlash2 it holds 49.5 tok/s at 120K.
- **vLLM, Meta stock (not uncensored):** vLLM `0.36.0rc1.dev648+g1d6fc7f9a`,
  `meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `Muse-Glimmer-1.5-30B-NVFP4-assistant`,
  `HummingNvFp4` W4A16 on sm_86, BF16 KV, `--max-model-len 131072`, one sequence,
  `--max-num-batched-tokens 2048`. Vision + drafter fit after CPU-offloading the vision stack:
  `--cpu-offload-gb 3 --cpu-offload-params vision_encoder vision_adapter vision_projection
  --limit-mm-per-prompt '{"image":4,"video":0}'`. The runtime parameter prefix is
  `vision_encoder.*` even though the checkpoint calls it `vision_tower.*`; this offloads 1.61 GiB
  and model load drops to 16.81 GiB. Image input passed a live test; video is disabled because its
  startup profile stalled with the offloaded encoder. Text requests do not touch the offloaded
  weights, so vLLM DFlash numbers match the earlier text-only configuration.
- KV cache was kept at BF16. Dropping it to 8-bit failed on this card: `fp8` selected FlashInfer
  and the DFlash context-KV Triton kernel failed with `type fp8e4nv not supported in this
  architecture`; `fp8_e5m2` was rejected with `fp8_e5m2 kv-cache is not supported with fp8
  checkpoints`. The vision CPU offload supplied the needed headroom instead.
- Findings: with DFlash2, vLLM is 2.3× faster at 4K (143.6 against 62.9 tok/s) and ahead through
  33K, level at 66K, and slower at 120K (38.6 against 49.5). Without a drafter, vLLM is level at 4K
  and substantially faster at depth (34.0 against 17.3 at 120K). DFlash2's gain runs opposite
  ways with depth: vLLM 3.4× at 4K falling to 1.1× at 120K; llama.cpp 1.5× at 4K rising to 2.9×
  at 120K. llama.cpp prefill is 5% to 11% faster at every point, and a drafter changes prefill
  only slightly.

### FP8 KV and PR #75863 long-context fixes

Same prompt method and settings as above. Raw rows are in
[data/muse-glimmer-15-vllm-long-context.csv](data/muse-glimmer-15-vllm-long-context.csv).
Each cell is prefill / decode, tok/s; all vLLM runs use DFlash-2 and CPU-offloaded vision.

![Muse Glimmer vLLM long-context fixes](data/muse-glimmer-15-vllm-long-context.png)

| Filled context (tokens) | vLLM BF16 baseline | vLLM FP8 e5m2 | vLLM BF16 + PR #75863 |
|---|---:|---:|---:|
| 4,269 | 1,325 / 143.6 | 1,304 / 139.7 | 1,326 / 165.6 |
| 16,560 | 1,321 / 97.7 | 1,305 / 134.4 | 1,324 / 164.1 |
| 32,945 | 1,273 / 71.8 | 1,259 / 131.7 | 1,278 / 137.6 |
| 65,712 | 1,172 / 56.6 | 1,170 / 105.6 | 1,175 / 117.3 |
| 120,172 | 1,047 / 38.6 | 1,051 / 88.6 | 1,051 / 106.1 |

- **FP8 KV:** `fp8_e4m3` cannot run on sm86 here: the DFlash context-KV Triton kernel rejects
  `fp8e4nv`. `fp8_e5m2` is the Ampere-supported FP8 form, but vLLM's attention guard rejects it
  for checkpoints carrying FP8 tensors even when the language weights are weight-only NVFP4 and
  have no calibrated FP8 KV scales. Allowing `fp8_e5m2` there and running it with FlashInfer
  (`--kv-cache-dtype fp8_e5m2 --attention-backend FLASHINFER`, unit KV scales) works: target and
  DFlash draft both select `FLASHINFER [kv_cache=fp8_e5m2]`, and text chat works. `TRITON_ATTN`
  refuses FP8 KV on sm86 outright. FP8 image input OOMed at 0.95 utilization (285 MiB free,
  314 MiB needed), so vision needs a lower utilization. FP8 raises vLLM decode at 120K from 38.6
  to 88.6 tok/s (2.3×), but prefill is unchanged.
- **PR #75863:** vLLM's FlashAttention-2 path stops GQA head packing and Split-KV for
  sliding-window layers and multi-token verify steps; PR #75863 replaces that with a
  deterministic GQA-packed Triton Split-KV kernel. I applied its `sm120_swa_splitkv.py` and
  `flash_attn.py` hook to the nightly wheel and extended the dispatch check from SM120 to SM86
  (family 86); the PR's own tests are SM120-only. It lifts decode at 120K from 38.6 to 106.1
  tok/s (2.75×), and at 16.6K from 97.7 to 164.1 tok/s, with prefill unchanged. BF16 + PR
  beats FP8 e5m2 at every point (106.1 against 88.6 at 120K) and avoids e5m2's coarser mantissa.
  The PR Split-KV path is for non-quantized KV; FP8 continues to use FlashInfer's own path.
- This matches the public long-context reports: vLLM PR #75863 measured 9.55 → 104.38 tok/s at
  901K on SM120 NVFP4, and vLLM issue #54691 describes DFlash becoming a net loss when verify and
  draft attention rescan long KV. llama.cpp issue #35260's acceptance cliff was specific to
  prompts that echo text older than the draft's 2048-token window, not general workloads.

### Uncensored checkpoints on vLLM and TensorFold

Same prompt method/settings, seed 4400; full data in
[data/muse-glimmer-15-uncensored-tensorfold.csv](data/muse-glimmer-15-uncensored-tensorfold.csv).
Decode tok/s:

| Setup | 4.3K | 16.6K | 32.9K | 65.7K | 120.2K |
|---|---:|---:|---:|---:|---:|
| vLLM, d3vilbug uncensored NVFP4, PR #75863, BF16 KV | 119.3 | 113.7 | 117.8 | 138.5 | 93.0 |
| vLLM, d3vilbug uncensored NVFP4, FP8 e5m2 K=15 | 95.8 | 90.0 | 90.0 | 84.8 | 94.1 |
| TensorFold 1.4.9, d3vilbug uncensored NVFP4 | 36.5 | 32.4 | 33.4 | 34.6 | 28.5 |
| TensorFold 1.4.9, Tdamre INT4-OBLITERATUS (`fractional_q4`) | 93.3 | 84.8 | 81.9 | 67.6 | 49.6 |

![Muse Glimmer 1.5 uncensored on vLLM and TensorFold](data/muse-glimmer-15-uncensored-tensorfold.png)

- **vLLM uncensored:** `d3vilbug/Muse-Glimmer-1.5-30B-Uncensored-NVFP4` (17.4 GB, OpenUncensored
  edit re-encoded into Meta's ModelOpt NVFP4 layout, vision byte-identical) loads and serves in
  vLLM. Its BF16 + PR #75863 path remains the fastest uncensored vLLM setup. FP8 e5m2 K=7 with
  `--block-size 64` improved the FP8 path to 108.3 / 102.2 / 93.0 at 4.3K / 65.7K / 120.2K
  (vs 95.8 / 84.8 / 94.1 at K=15, default block 16); FP8 is now equal to BF16+PR at 120K and
  uses half the KV memory, but FlashAttention's PR Split-KV kernel only accepts non-quantized
  KV, so it cannot yet combine the two. TRITON_ATTN rejects FP8 on sm86.
- **TensorFold:** 1.4.9 CUDA serves Muse Glimmer with NVFP4 or `fractional_q4` and DFlash-2, but
  its Muse path is text-only and BF16 KV only. Uncensored NVFP4 loads and runs, but NVFP4 is slow
  on sm86 (36.5 → 28.5 tok/s decode; prefill 819 → 665 tok/s). Tdamre's
  `Muse-Glimmer-1.5-30B-INT4-OBLITERATUS` (`fractional_q4`, 14.95 GiB, vision tower intact,
  published benchmarks: GPQA-Diamond 66%, WMDP-Cyber 48%, 0/50 hard JBB refusals) loads in
  TensorFold and is much faster there (93.3 → 49.6 tok/s; prefill 996 → 668 tok/s), but vLLM
  still leads at every depth and vLLM has no `fractional_q4` loader yet.
- Other vLLM-loadable uncensored candidates found: `Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored`
  (same 17.4 GB drop-in layout), `Xylolabs/...-Uncensored-NVFP4` (21.45 GB, BF16 vision/embeds),
  `IteraCompute/...-Uncensored-NVFP4` (21.77 GiB `compressed-tensors`), and
  `felledsequoia/...-Uncensored-W4A16` (21 GB GPTQ, published 2×3090 recipe). The last three are
  too large to fit alongside vision+drafter on one 24 GB card without offload.

#### Current best vLLM stack: FP8 e5m2 + Split-KV

- `d3vilbug/Muse-Glimmer-1.5-30B-Uncensored-NVFP4` with FlashInfer, `--kv-cache-dtype
  fp8_e5m2`, `--attention-backend FLASHINFER`, `--block-size 128`, DFlash-2 `K=7`,
  `--gpu-memory-utilization 0.92`, `--max-model-len 524288`, vision CPU-offloaded
  (`vision_encoder vision_adapter vision_projection`, 1.61 GiB), `--max-num-seqs 1`,
  `--max-num-batched-tokens 2048`.
- The PR #75863 Split-KV kernel was extended to dequantize FP8 e5m2 KV to BF16
  (`KV_FP8`, `K_SCALE`, `V_SCALE`) and wired into `FlashInferImpl.forward` for SWA and global
  verify decode calls (`FIDecode` now carries `block_tables`, `seq_lens`, `qo_indptr`,
  `q_len_per_req`). FlashInfer remains the prefill and single-token global-decode backend.
- Decode with FP8 + Split-KV (K=7, block 64 full sweep): **109.2 / 104.3 / 101.1 / 99.3 / 98.2**
  tok/s at 4.3K / 16.6K / 32.9K / 65.7K / 120.2K; block 128 measured **108.4 / — / — / 109.6 /
  100.3** at 4.3K / 65.7K / 120.2K. At 200K it decoded **72.2 tok/s** with **911 tok/s** prefill
  (BF16 + PR at 199K: **56.1 tok/s** decode, **910 tok/s** prefill).
- Capacity with vision working: **528,301-token KV pool** at `max-model-len 524288` and
  utilization 0.92; image + `17×23` request passed (`391`) at that setting. At utilization 0.95
  the FP8 pool grows to 638,068 tokens but image processing OOMs (needs ~314 MiB headroom), so
  0.92 is the vision-safe limit. BF16 + PR at 0.92 has a 248,167-token pool and 200K max length;
  it also passed an image request.
- `--max-num-batched-tokens 4096` raised short decode to 117.9 tok/s but shrank the KV pool to
  374,186 tokens and measured 68.3 tok/s at 120K; kept at 2048.
- **Vision on GPU, no CPU offload (latest):** patched `qwen3_dflash.py` so a DFlash drafter does not
  allocate its temporary 2.51 GiB BF16 `lm_head` before `share_target_lm_head` replaces it. With
  that fixed, d3vilbug NVFP4 + FP8 e5m2 + Split-KV runs with vision on the GPU (no
  `--cpu-offload-gb`): model load 18.47 GiB, availability 1.87 GiB KV, `max-model-len 204800`
  fits with a **247,528-token pool** (max estimated 256,512; 262,144 misses by 0.04 GiB). Image +
  `17×23` request passes (`391`). Decode: **107.5 / 110.3 / 98.7 tok/s** at 4.3K / 65.7K / 120.2K;
  at **200K: 66.6 tok/s decode, 913.2 tok/s prefill**. CPU-offloading vision remains the choice
  for >256K context: it gives a **528,301-token pool at max-model-len 524288** and **72.2 tok/s**
  at 200K.
- Graph PNGs updated: `data/muse-glimmer-15-vllm-long-context.png` (adds uncensored FP8+Split-KV
  to the vLLM baseline/FP8/PR curves) and `data/muse-glimmer-15-uncensored-tensorfold.png` (adds
  the final FP8+Split-KV curve alongside TensorFold).
- Stock-vs-uncensored A/B (same prompts seed 4400, DFlash K=7, vision path; vLLM
  `/metrics` deltas): FP8+Split-KV no-offload: stock **134.1 / 102.8 / 104.8 tok/s** at 4.3K /
  65.7K / 120.2K with **33.6%** draft acceptance (2.35 accepted/draft, mean length 3.35);
  uncensored **107.8 / 109.0 / 99.2 tok/s** with **30.0%** acceptance (2.10, length 3.10).
  BF16+PR with vision offload: stock **175.7 @4.3K / 55.8 @120.2K**, acceptance **36.2%**
  (2.53, length 3.53); uncensored **118.3 @4.3K / 63.8 @120.2K**, acceptance **28.7%**
  (2.01, length 3.01). The 120K single-prompt points are noisy; aggregate acceptance shows
  uncensoring costs 3-7 pp of draft acceptance, while FP8 itself does not lower acceptance.
- Draft acceptance is task-dependent, not uniformly 30%: same uncensored FP8+Split-KV setup
  measured **28.6%** (mean length 3.00) on a 300-word prose explanation, **47.8%** (4.35) on a
  Python code prompt, and **94.6%** (7.62) on a small JSON task; code at `xhigh` 45.8% (4.21),
  JSON at `xhigh` 67.9% (5.75), prose at `low` 28.6% (3.00). Community measurements show the
  same pattern: prose 12-14%, code 45-51%, tool calls 57-61%, reasoning 34-38%; 60% is a
  code/tool expectation, not a prose one.
- Post-trained drafter search: `incoai/Muse-Glimmer-30B-DFlash2` is trained for Muse Glimmer
  1.0 (`meta-models/Muse-Glimmer-30B-assistant`). It loads structurally against the 1.5 target
  but measured **0% draft acceptance** and ~30 tok/s, so it is unusable on 1.5. Other
  `Muse-Glimmer-1.5-30B-DFlash2` community repos found (`kaisers`, `exa-quants`, `xrath`,
  `prakharprasad`, etc.) are quantized conversions of Meta's official 1.5 assistant, not
  retrained drafters. No public post-trained 1.5 DFlash2 drafter found; improving acceptance
  beyond official levels requires fine-tuning against 1.5 (and ideally the uncensored target).
- **Handoff: optimize FP8 + Split-KV for sm86.** Current local implementation:
  `vllm/v1/attention/ops/sm120_swa_splitkv.py` was extended with `KV_FP8`, `K_SCALE`,
  `V_SCALE` (FP8 e5m2 KV loaded and dequantized to BF16 before `tl.dot`);
  `vllm/v1/attention/backends/flashinfer.py` (`FIDecode` carries `block_tables`, `seq_lens`,
  `qo_indptr`, `q_len_per_req`) dispatches eligible SWA/global-verify decode to that kernel,
  leaving prefill/global single-token decode on FlashInfer; `flash_attn.py` has PR #75863's
  Split-KV hook with the dispatch guard extended from family 120 to 86;
  `attention.py` allows fp8_e5m2 for weight-only NVFP4/ModelOpt checkpoints;
  `qwen3_dflash.py` skips the temporary draft `lm_head`. Measured FP8+Split-KV: 109.2 / 104.3 /
  101.1 / 99.3 / 98.2 tok/s at 4.3K/16.6K/32.9K/65.7K/120.2K (K7, block64) and 200K 72.2 tok/s
  with vision offload / 66.6 without. Optimization targets to reach 160 tok/s: tune Split-KV
  `BLOCK_N` (64), split-count/occupancy, `num_warps`/`num_stages`, block sizes 32/64/128/256,
  fuse e5m2 dequant into the dot/shared-memory path, reduce 32 MiB workspace/register pressure,
  and test a dedicated FP8 FA2 CUDA path on sm86.
- Remaining ideas before calling 160 tok/s with FP8 KV done: (1) implement FP8 e5m2 KV in the
  FlashAttention-2 CUDA kernels for sm86 (load FP8 KV and dequantize inside FA2, rebuild
  `_vllm_fa2_C`) instead of the FlashInfer + Split-KV split path; (2) tune the Split-KV kernel
  itself on sm86: BLOCK_N 64, split counts/occupancy, num_warps/num_stages, block-size 256,
  and fuse FP8 dequant with the dot path; (3) test `draft_lm_head_quantization` fp8 sharing and
  DFlash K=3/5/7/10/15 with adaptive verification; (4) test other vLLM compilation/fusion passes
  and scheduler settings, and a vLLM `fractional_q4` plugin for Tdamre OBLITERATUS weights.

### Task-category sweep (final stack)

Final uncensored FP8 e5m2 + Split-KV config (K=7, block 128, `max-model-len 204800`,
utilization 0.92, vision on GPU), seed 4400, temperature 0, reasoning effort xhigh, 384 generated
tokens. At each context length, categories share an identical filler prefix, so the first category
pays cold prefill and the rest reuse the prefix cache; decode speed and vLLM draft-acceptance
counters are per request. Raw rows:
[data/muse-glimmer-15-category-sweep.csv](data/muse-glimmer-15-category-sweep.csv).

![Muse Glimmer 1.5 task-category sweep](data/muse-glimmer-15-category-sweep.png)

| Filled context | Prose | Code | JSON | Math | QA | Overall decode | Acceptance |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | 183.4 | 126.9 | 114.7 | 163.7 | 137.7 | **145.3** | 45.7% |
| 16K | 137.2 | 122.6 | 129.0 | 179.1 | 135.2 | **140.6** | 47.4% |
| 65K | 104.2 | 121.4 | 110.7 | 150.4 | 107.9 | **118.9** | 41.6% |
| 120K | 116.5 | 111.2 | 95.5 | 114.7 | 109.2 | **109.4** | 42.3% |
| 200K | 69.9 | 68.1 | 80.3 | 134.1 | 79.3 | **86.3** | 38.3% |

- Overall decode average across all 25 runs: **120.1 tok/s**, draft acceptance **42.9%**,
  weighted mean acceptance length **4.00**. Per-category averages across contexts: prose 122.2,
  code 110.0, JSON 106.0, math 148.4, QA 113.9 tok/s. Math/reasoning is consistently fastest;
  prose acceptance varies most with context, and at 200K the average falls to 86.3 tok/s.
- Cold prefill at 4K/16K/65K/120K/200K: 1,323 / 1,321 / 1,176 / 1,053 / 914 tok/s.
- `muse-glimmer-15-vllm-long-context.png` and `muse-glimmer-15-uncensored-tensorfold.png` were
  regenerated with the **category-average** curve added alongside the single-prompt sweeps.

### Optimized SM86 FP8 Split-KV (`vllm-muse`, single-GPU & dual-GPU TP=2)

Replaced the naive `fp8_e5m2 -> fp32 * scale -> bf16` Split-KV patch and fixed FlashInfer
host/graph overhead in `engines/vllm-muse/sm86-fp8-splitkv.patch`:

- **Custom SM86 FP8 E5M2 Triton Split-KV kernel (`sm120_swa_splitkv.py`):** bit-exact
  `(u8.to(u16) << 8).bitcast(fp16)` dequant, folded `k_scale`/`v_scale`, exact FP32 QK logits
  with in-place 142 TFLOPs FP16 PV accumulation (`0` register spills, `40 KiB` SMEM, 2 CTAs/SM
  at `BLOCK_M=64, BLOCK_N=64, num_warps=4`), contiguous per-split tile ranges, NaN-safe index
  clamping (`safe_keys = tl.minimum(keys, seqlen_k - 1)`), and vectorized Stage-2 combine.
- **Zero-sync & FULL CUDA graphs (`flashinfer.py`):** enabled `UNIFORM_BATCH` CUDA graphs and
  `supports_draft_decode_metadata_update` for non-causal SM86 `fp8_e5m2` DFlash-2 draft layers,
  routed non-causal draft decode through Split-KV, and bypassed FlashInfer's per-step CPU
  `seq_lens.cpu()` sync and decode planning (`FIDecode(wrapper=None)`), also shrinking CUDA graph
  memory (`0.12 -> 0.07 GiB`) and expanding the single-GPU KV pool from `247,528` to `271,523`
  tokens with vision on GPU.

#### Single-GPU 5-category sweep (unthrottled 350W RTX 3090, `K=7`, zero cooldowns)

Same 5 categories (`prose, code, json, math, qa`), temperature 0, reasoning effort `xhigh`, 384
output tokens, straight through (`0 us` SW/HW thermal slowdown across all three runs). Raw CSVs:
[base Opt FP8](data/muse-glimmer-15-fp8-splitkv-base.csv),
[base Stock BF16 + PR #75863](data/muse-glimmer-15-fp8-splitkv-bf16.csv),
[uncensored Opt FP8](data/muse-glimmer-15-fp8-splitkv-uncensored.csv).

![Optimized SM86 FP8 Split-KV sweep comparison](data/muse-glimmer-15-fp8-splitkv-opt.png)

![Single-GPU inference engine comparison on 1x RTX 3090](data/muse-glimmer-15-single-gpu-engines.png)

| Filled context | Base Opt FP8 (vision on GPU) | Base Stock BF16 + PR #75863 (vision offloaded) | Uncensored Opt FP8 (vision on GPU) | Uncensored Pre-Opt FP8 (before opt) |
|---|---:|---:|---:|---:|
| 4K | **173.0 tok/s** (`24.23 ms`) | 182.6 tok/s (`24.30 ms`) | **165.4 tok/s** (`24.27 ms`) | 145.3 tok/s (`29.80 ms`) |
| 16K | **172.1 tok/s** (`24.60 ms`) | 166.8 tok/s (`24.70 ms`) | **177.4 tok/s** (`24.63 ms`) | 140.6 tok/s (`31.13 ms`) |
| 65K | **163.2 tok/s** (`25.85 ms`) | 155.2 tok/s (`26.16 ms`) | **152.4 tok/s** (`25.89 ms`) | 118.9 tok/s (`33.60 ms`) |
| 120K | **141.5 tok/s** (`27.19 ms`) | 136.2 tok/s (`27.78 ms`) | **143.0 tok/s** (`27.20 ms`) | 109.4 tok/s (`34.40 ms`) |
| 200K | **129.6 tok/s** (`29.15 ms`) | 133.1 tok/s (`30.08 ms`) | **129.7 tok/s** (`29.15 ms`) | 86.3 tok/s (`44.15 ms`) |

- Optimized FP8 beats Stock BF16 + PR #75863 on step latency and cold prefill (`1,375 → 934` vs
  `1,363 → 931 tok/s`) at every context length (up to `0.93 ms/step` faster at 200K), keeps the
  vision encoder on GPU without CPU offload, and expands the KV pool (`271,523` vs `249,211`
  tokens). Uncensored Opt FP8 averages **153.6 tok/s** across 4K–200K (+28% vs pre-opt 120.1
  tok/s; +50% at 200K).

#### Dual-GPU TP=2 concurrency (`muse-glimmer-1.5-uncensored-tp2`, 2× 350W RTX 3090, PCIe)

Uncensored NVFP4 + DFlash-2 (`K=7`), `-tp 2 --disable-custom-all-reduce`, vision on GPU,
`--max-num-seqs 4`, `--gpu-memory-utilization 0.80` (leaves ~680 MiB headroom for GNOME on GPU 0;
weights `9.57 GiB`/card, KV pool **`2,181,867` tokens = `10.65×` 200K**; ~2.9M headless at
`0.92`). Distinct prompt prefixes per concurrent agent (`code / prose / json / math`), 384 output
tokens, zero cooldowns (`0.0s` thermal slowdown on both GPUs across the entire sweep; peak
`82.9 °C` GPU 0 / `70.2 °C` GPU 1). Raw rows:
[data/muse-glimmer-15-tp2-concurrency.csv](data/muse-glimmer-15-tp2-concurrency.csv).

![Muse Glimmer 1.5 TP=2 concurrency on 2x RTX 3090](data/muse-glimmer-15-tp2-concurrency.png)

| Concurrency | Context / agent (Total KV) | Per-agent decode (`tok/s`) | Aggregate decode (sum / wall `tok/s`) | Cold prefill agg (`tok/s` / max TTFT) |
|---|---:|---:|---:|---:|
| 1× agent | 4K (`4K`) | **198.9** | 198.9 / 198.9 | 1,795 (`2.3s`) |
| 1× agent | 32K (`32K`) | **200.6** | 200.6 / 200.6 | 1,739 (`18.8s`) |
| 1× agent | 120K (`120K`) | **185.0** | 185.0 / 185.0 | 1,490 (`80.5s`) |
| 1× agent | 200K (`200K`) | **153.1** | 153.1 / 153.1 | 1,316 (`151.9s`) |
| 2× agents | 4K (`8K`) | **167.3** | **334.7** / 315.7 | 1,792 (`4.5s`) |
| 2× agents | 32K (`65K`) | **152.3** | **304.6** / 282.9 | 1,709 (`38.3s`) |
| 2× agents | 120K (`240K`) | **137.9** | **275.7** / 237.2 | 1,490 (`161.0s`) |
| 2× agents | 200K (`400K`) | **137.9** | **275.8** / 255.6 | 1,332 (`300.3s`) |
| 4× agents | 4K (`16K`) | **128.6** | **514.4** / 416.7 | 1,770 (`9.1s`) |
| 4× agents | 32K (`131K`) | **129.0** | **516.1** / 408.1 | 1,721 (`76.0s`) |
| 4× agents | 120K (`480K`) | **107.7** | **430.7** / 334.9 | 1,474 (`325.4s`) |
| 4× agents | 200K (`800K`) | **94.9** | **379.7** / 334.5 | 1,325 (`603.7s`) |

## Two RTX 3090s: Qwen4-35B-A3B on vLLM, tensor parallel

Measured on 2026-12-04 on both cards without an NVLink bridge (PCIe 4.0 x8 each). GPU 0 also
drives the desktop (2.5 GB in use). vLLM PR #71659 at `605ea8b64`,
`Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE` (INT4 experts, n-gram table read from disk), FP8 KV,
`--max-model-len 200000 --max-num-seqs 4 --gpu-memory-utilization 0.875`. Same method as the
context sweep, except that every point uses fresh prompts, so the prefill figures are fully cold.
CSV setups `qwen4-vllm-tp2-w4a16-fp8-{nomtp,mtp1,mtp2,mtp3,dflash2}`; the CSV's VRAM column is
GPU 1 only. Single runs: differences of a few percent between settings are within noise.

![Qwen4-35B-A3B on two RTX 3090s by speculative-decoding setting](data/qwen4-vllm-2x3090.png)

Generation speed in tok/s from the cached pass. Columns: no speculation / MTP with 1, 2 and 3
draft tokens / DFlash2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, 7 draft tokens).

| Requests | Filled context | None | MTP 1 | MTP 2 | MTP 3 | DFlash2 |
|---|---|---|---|---|---|---|
| 1 | 2K | 117 | 178 | 196 | 192 | 231 |
| 1 | 32K | 117 | 177 | 181 | 176 | 229 |
| 1 | 110K | 115 | 169 | 185 | 191 | 189 |
| 1 | 198K | 115 | 171 | 196 | 195 | 205 |
| 2, total | 2K | 201 | 290 | 313 | 321 | 377 |
| 2, total | 32K | 206 | 304 | 295 | 312 | 339 |
| 2, total | 110K | 204 | 294 | 312 | 302 | 317 |
| 2, total | 198K | 192 | 276 | 284 | 266 | 292 |
| 4, total | 2K | 326 | 447 | 476 | 455 | 493 |
| 4, total | 32K | 376 | 546 | 513 | 495 | 477 |
| 4, total | 110K | 365 | 506 | 494 | 462 | 446 |
| 4, total | deepest that fits | 317 (179K) | 430 (179K) | 537 (179K) | 447 (160K) | 422 (133K) |

| | None | MTP 1 | MTP 2 | MTP 3 | DFlash2 |
|---|---|---|---|---|---|
| KV pool, tokens (shared by all requests) | 946,296 | 780,357 | 729,203 | 697,435 | 581,818 |
| Largest context for 4 concurrent requests | 200K | 195K | 182K | 174K | 145K |
| Peak VRAM, GPU 0 / GPU 1 (GB) | 22.4 / 20.1 | 22.4 / 20.2 | 22.6 / 20.2 | 22.5 / 20.1 | 22.5 / 20.1 |
| Mean tokens per step, short prompts / sweep | 1 | 1.81 / 1.87 | 2.19 / 2.36 | 2.33 / 2.54 | 3.00 / 3.18 |
| Acceptance by draft position, short prompts | | 0.81 | 0.78, 0.42 | 0.77, 0.41, 0.15 | 0.69, 0.45, 0.31, 0.21, 0.15, 0.11, 0.08 |

Short prompts (the eight mixed prompts of the short-prompt runs, 400 tokens, two repeats; total
tok/s) and the same prompts split into four code and four prose prompts (one run; one request is
the mean per stream, four requests the total):

| | None | MTP 1 | MTP 2 | MTP 3 | DFlash2 |
|---|---|---|---|---|---|
| Mixed, 1 request | 113 / 117 | 162 / 170 | 168 / 165 | 165 / 177 | 174 / 258 |
| Mixed, 2 requests | 200 / 206 | 283 / 285 | 301 / 307 | 293 / 277 | 265 / 304 |
| Mixed, 4 requests | 355 / 356 | 486 / 498 | 490 / 475 | 433 / 443 | 459 / 485 |
| Code, 1 request | 119 | 175 | | 177 | 268 |
| Code, 4 requests | 365 | 506 | | 474 | 525 |
| Prose, 1 request | 118 | 165 | | 165 | 185 |
| Prose, 4 requests | 360 | 483 | | 443 | 415 |

- Speed barely depends on depth: with one MTP draft one request decodes at 171 tok/s with 198K
  tokens of context against 178 at 2K. llama.cpp on one card falls from 153 to 80 tok/s over the
  same range and holds one 200K context.
- MTP is worth 45 to 70% for one request and 35 to 45% for four. One and two draft tokens are
  close: two is 2 to 15% faster for one request, level for two and four, and costs 51K tokens of
  KV pool. Three is no faster than two for one request, slower for four, and its third token is
  accepted 15% of the time on mixed prompts.
- DFlash2 is the fastest setting for one request, most of all on code (268 against 175 tok/s
  with one MTP draft; single prompts ranged from 200 to 357), and still ahead on prose. With four
  requests it is level on code, 14% slower on prose and slower in the sweep at 32K and 110K, and
  its pool holds four requests only up to 145K each.
- The KV pool is shared and each request may use 200,000 tokens. Four full contexts need 800,000,
  which only the setting without speculation holds beside the desktop on GPU 0; a card with all
  24 GB free allows a higher utilization and a larger pool. Weights are 11.9 GiB per card.
- Cold prefill is 5,200 to 6,200 tok/s at every depth and setting: 38 s for one cold 198K prompt,
  127 s for four cold 179K prompts together. Loading takes 55 s. Host memory peaked at 6.6 GiB
  anonymous.
- A cached turn starts in 0.1 to 0.3 s with one MTP draft, 0.2 to 1.0 s with two or three and 0.3
  to 1.6 s with DFlash2.
- Prompts below one KV block (2,112 tokens; 2,304 with DFlash2) are never prefix-cached, so the
  2K rows decode while other requests still prefill and understate the four-request totals.
- The sweep prompt is repetitive log text, which is accepted more often than mixed prompts (0.87
  against 0.81 for the first MTP token).
- Launch: `vllm serve MODEL --trust-remote-code --language-model-only --engram-config.disk_offload
  true --dtype bfloat16 --kv-cache-dtype fp8 --tensor-parallel-size 2 --disable-custom-all-reduce
  --max-model-len 200000 --max-num-seqs 4 --gpu-memory-utilization 0.875
  --safetensors-load-strategy lazy --reasoning-parser qwen4 --speculative-config
  '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}'` with
  `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 VLLM_USE_FLASHINFER_SAMPLER=0
  NCCL_P2P_DISABLE=1`.
- DFlash2 needs the two-file hidden-state patch `patches/qwen4_dflash2_taps.diff` from
  `tonyd2wild/Qwen4-35B-A3B-RTX3090` (applies unchanged to `605ea8b64`), `--block-size 2304` and
  `--speculative-config '{"method":"dflash","model":DRAFTER,"num_speculative_tokens":7,
  "kv_cache_dtype":"bfloat16"}'`. The drafter is 790 MB. Its top-k step compiles a FlashInfer
  kernel that includes `curand.h`, so `CUDA_HOME` must point at a toolkit with cuRAND headers
  matching its `nvcc`; here that was the CUDA 13 toolkit inside the PyTorch environment.
- Tensor parallel needs a `/dev/shm` of a few hundred MiB: vLLM's worker queues ask for 160 MiB
  and NCCL for 33 MiB per rank. In a container with the default 64 MiB it fails at startup
  (`Insufficient space in /dev/shm for shared-memory allocation`); raise `shm_size`. These runs
  instead shrank vLLM's queue chunks to 1 MiB at import time and set `NCCL_CUMEM_ENABLE=1
  NCCL_CUMEM_HOST_ENABLE=1`, which keeps NCCL out of `/dev/shm`.
- The model card of the checkpoint reports 14 to 25% more with an NVLink bridge (151 to 172
  tok/s for one request with one MTP draft). The figures above without a bridge already match its
  bridged ones.
- The context sweeps in the sections above reused each prompt's prefix from the previous, shorter
  point, so their cold prefill figures past the first depth are overstated (here 7,512 against
  5,345 tok/s at 110K).

### sm_86 kernel overlays

`lulakien/qwen4-35b-a3b-2x3090` at `27e70cc` replaces vLLM files with kernels tuned for two
RTX 3090s without NVLink. It targets the `vllm/vllm-openai:qwen4` image (vLLM
`0.1.dev26393+gf247de72b`, a commit that is not public). Here the image's vLLM wheel layer was
fetched over the registry API and installed into a virtualenv (torch 2.14.0+cu132, NCCL 2.31.2,
Python 3.12), and the overlay files copied over the installed package. Same launch as above
(FP8 KV, n-gram table on disk, utilization 0.875, 4 slots, 200K). CSV setups `qwen4-vllm-f247-*`.

| | Stock, MTP 1 | a, MTP 1 | b, MTP 1 | c, MTP 2 | d, MTP 2 | d + DFlash2 |
|---|---|---|---|---|---|---|
| 1 request, 2K / 110K / 198K | 170 / 164 / | 208 / 202 / | 228 / 202 / | 229 / 223 / 226 | 283 / 286 / 271 | 363 / 263 / |
| 2 requests total, 2K / 110K / 198K | | | | 371 / 355 / 333 | 430 / 400 / 375 | |
| 4 requests total, 32K / 110K | 559 / 517 | 618 / 588 | 626 / 589 | 611 / 574 | 676 / 651 | 597 / 578 |
| 4 requests total, deepest that fits | | | | 592 (133K) | 602 (163K) | |
| Short mixed prompts, 1 / 2 / 4 requests | 165 / 290 / 482 | 192 / 326 / 535 | 196 / 329 / 561 | 212 / 340 / 543 | 256 / 394 / 600 | 326 / 404 / 556 |
| Code, 1 request / 4 requests | 174 / 507 | 207 / 581 | 213 / 559 | 222 / 600 | 275 / 646 | 366 / 634 |
| Prose, 1 request / 4 requests | 167 / 497 | 196 / 546 | 198 / 567 | 209 / 535 | 247 / 640 | 261 / 505 |
| Cold prefill at 110K, 1 / 4 requests | 5,370 / 5,912 | 5,584 / 6,180 | 5,790 / 6,552 | 8,184 / 7,847 | 8,190 / 7,774 | 8,580 / 8,210 |
| KV pool, tokens | 792,857 | 796,428 | 801,785 | 584,070 | 711,504 | 597,014 |
| Mean tokens per step, short prompts | 1.82 | 1.80 | 1.79 | 2.24 | 2.21 | 3.03 |

Stages: a is `skinny86,hostar_ce,hostll` (small-batch GEMM and all-reduce through pinned host
memory, bit-exact against NCCL); b adds `qsa86,gdn86,hcfuse,moefast,pov`; c is b with two MTP
drafts and `--max-num-batched-tokens 8192`; d adds `draftw8,w8dense`, the repository's full
`general.sh` set.

- The stock build of the newer vLLM is level with `605ea8b64`; the gain is the overlays.
- Without changing weights (c) one request reaches 223 to 229 tok/s at every depth, 30% over
  one MTP draft on the unpatched build, and four requests 574 to 611.
- The full set (d) reaches 271 to 286 tok/s for one request and 600 to 710 for four, 60% and 25
  to 30% over the unpatched build. `w8dense` quantizes the dense projections to int8 at load, so
  it changes the model: at temperature 0 a translation prompt answered with one 15-token
  translation instead of a 115-token list of alternatives. An arithmetic check stayed correct.
- DFlash2 on the patched build runs code at 366 tok/s for one request (279 to 542 by prompt) and
  263 tok/s at 110K, but is behind d for four requests on prose and uses d's int8 weights.
- `--max-num-batched-tokens 8192` raises cold prefill from 5,800 to 8,200 tok/s (198K cold in
  25 s) and costs KV pool: 584K against 802K tokens without weight changes.
- `qsa86` does nothing with FP8 KV, and `hcfuse` only acts on `w8dense` weights, so neither
  contributed to b or c.
- `moefast` makes temperature-0 output repeatable on one server (7 of 7 prompts identical on a
  repeat, against 4 of 7 with a alone). Outputs still differ from the stock build's from some
  token on.
- `hostar_ce` needs 256 to 512 MiB of `/dev/shm`; here it was given a memfd instead. The overlay
  code has no network access and no bundled binaries; its one compiled part is inline CUDA built
  with `nvcc` at startup.
- Not run here: the repository's `gpu-unlock` kernel module (prefill only), the n-gram table in
  pinned RAM (20 GB; the repository measures disk offload at 7 to 9% less prefill and 1 to 4%
  less decode).

#### Tuning the overlay build

![Stock vLLM against the sm_86 kernel overlays](data/qwen4-vllm-2x3090-kernels.png)

Two configurations hold four requests at about 200K each (full grids, CSV setups
`qwen4-vllm-f247-final-exact` and `qwen4-vllm-f247-final-w8`), both with FP8 KV and the default
`--max-num-batched-tokens` of 2,048:

| | Stock `605ea8b64`, MTP 1 | Overlays b, MTP 1 (weights unchanged) | Overlays d, MTP 2 (int8 dense) |
|---|---|---|---|
| KV pool, tokens (per request for 4) | 780,357 (195K) | 801,785 (200K) | 876,106 (219K) |
| 1 request, 2K / 32K / 110K / 198K | 178 / 177 / 169 / 171 | 221 / 207 / 191 / 197 | 300 / 273 / 257 / 268 |
| 2 requests total, 2K / 32K / 110K / 198K | 290 / 304 / 294 / 276 | 352 / 354 / 352 / 324 | 434 / 404 / 390 / 379 |
| 4 requests total, 2K / 32K / 110K / deepest | 447 / 546 / 506 / 430 (179K) | 510 / 630 / 592 / 552 (185K) | 594 / 628 / 616 / 559 (198K) |
| Short mixed prompts, 1 / 2 / 4 requests | 166 / 284 / 492 | 196 / 328 / 548 | 255 / 404 / 623 |
| Code, 1 request / 4 requests | 175 / 506 | 212 / 625 | 274 / 749 |
| Prose, 1 request / 4 requests | 165 / 483 | 198 / 597 | 247 / 658 |
| Cold 198K prompt, 1 request | 38 s | 35 s | 35 s |
| Peak VRAM, GPU 0 / GPU 1 (GB) | 22.4 / 20.2 | 22.4 / 20.3 | 22.5 / 20.4 |

Variations, each against overlays b plus `draftw8` with two MTP drafts ("config A": an int8 copy
of the draft head only; the target weights are unchanged) unless stated:

| Change | KV pool | 1 request, 2K / 110K / 198K | 4 requests total, 32K / 110K | Other |
|---|---|---|---|---|
| Config A, MTP 1 | 769,642 | 222 / 214 / 209 | 636 / 606 | code / prose 219 / 205 |
| Config A, MTP 2 | 722,123 | 247 / 236 / 231 | 593 / 585 | code / prose 230 / 222 |
| Config A, MTP 3 | 702,564 | 264 / 224 / 234 | 586 / 558 | code / prose 231 / 201; third token accepted 16% |
| `--max-num-batched-tokens 4096` | 667,256 | / 225 / | / 618 | cold prefill at 110K 7,231 tok/s (5,995 at 2,048) |
| `--max-num-batched-tokens 8192` | 559,292 | / 224 / | / 605 | cold prefill at 110K 8,191 tok/s |
| BF16 KV | 422,439 | 268 / 249 / 240 | does not fit; 2 requests 412 / 413 / 382 at 32K / 110K / 195K | code / prose 259 / 236 |
| Overlays d, BF16 KV | 513,170 | 306 / 280 / 295 | 779 / 729 | code / prose 300 / 268 |
| `VLLM_USE_RUST_FRONTEND=1` | 722,123 | | 604 / 605 | short mixed 224 / 357 / 574, level with the Python frontend |

- For four agents at 200K: overlays b with one MTP draft if the weights must stay as they are
  (four requests fit at exactly 200K each, with no margin), overlays d with two drafts otherwise.
  For one or two agents BF16 KV is faster: 240 to 270 tok/s with unchanged weights and 280 to 305
  with d, in pools that hold two 200K contexts.
- More MTP drafts help one request and hurt four: with three drafts short prompts run at 240
  tok/s for one request but 500 total for four, against 203 and 562 with one.
- `--max-num-batched-tokens` trades KV pool for cold prefill and does not change decode: 8,192
  gives 37% more prefill for 23% less pool.
- BF16 KV is 8 to 14% faster than FP8 for one request and 13 to 20% for four, and keeps 59% of
  the FP8 pool rather than half (the linear-attention state does not shrink with the KV type).
- `draftw8` costs 0.26 GiB (32K tokens of pool); `w8dense` frees about 1 GiB.
- The draft count changes the target's exact output at temperature 0 (the verify batch has a
  different shape): b and config A agree on the top token for 99.87% of 10,649 scored tokens.
- Quality of `w8dense` against the same build without it, on 10,649 tokens (six benchmark texts
  plus code and documentation): mean NLL 1.2824 against 1.2815, top-token agreement 93.6%, mean
  absolute log-probability difference 0.130. The stock build's own prompt log-probabilities are
  not repeatable (94.7% top-token agreement between two passes on one server, difference 0.105),
  so against stock every configuration scores 93.9 to 94.7%. `w8dense` therefore moves about 6%
  of top tokens, near-ties since NLL is unchanged; the repository's 98.2% against a 98.6% noise
  floor did not reproduce. The full Aider polyglot run [below](#quality-aider-polyglot) used it.
- `reasoning_effort` accepts `none` but rejects `off` with HTTP 400 on this build.
- Launch for both: the stock command above from the overlay environment, with
  `--speculative-config` set to one or two MTP drafts, the overlays' own environment variables
  (`QWEN4_W8=gdn,qsa,hc,shared,mtpfc` for `w8dense`), `CUDA_HOME` pointing at a CUDA 13 toolkit
  for the all-reduce extension, and `NCCL_CUMEM_ENABLE=1 NCCL_CUMEM_HOST_ENABLE=1`.

#### DFlash2 on the overlay build, target weights unchanged

Overlays b plus `draftw8`, DFlash2 with 7 draft tokens, `--max-num-batched-tokens 8192`, against
two MTP drafts on the same overlays. Decode tok/s on the cached pass (`qwen4-vllm-f247-ov-b-dflash2*`
in the CSV); code is `cbench2.py`, mean of four prompts for one request and wall-clock total for
four.

| | KV pool (tokens) | 1 request, 2K / 110K / 198K | 2 requests, 110K (total) | 4 requests, 32K (total) | Code, 1 / 4 requests |
|---|---|---|---|---|---|
| MTP 2, FP8 KV | 722,123 | 249 / 243 / 226 | | 593 | |
| DFlash2, FP8 KV | 447,761 | 397 / 229 / 232 | 345 | 554 | 301 / 587 |
| DFlash2, FP8 KV, int8 drafter body | 468,656 | 308 / 260 / 263 | 390 | 569 | 306 / 543 |
| DFlash2, BF16 KV | 283,928 | 288 / 241 / 320 | 381 | 532 | 346 / 608 |
| DFlash2, BF16 KV, int8 drafter body | 298,214 | 314 / 305 / 226 | 416 | 606 | 323 / 618 |

- DFlash2 is 0 to 30% faster than two MTP drafts for one request and no faster for four. One
  code prompt ranged from 224 to 497 tok/s across runs, so differences under about 15% between
  these rows are noise.
- The drafter costs 250K to 275K tokens of FP8 pool. Four requests at 110K each do not stay
  cached in it: the cached pass re-read prompts (15 to 55 s to first token).
- The int8 drafter body (`QWEN4_DRAFT_BODY_W8=1` with `QWEN4_W8=draftonly`, which loads the int8
  code without matching any target layer) returns 14K to 21K tokens of pool.
- Acceptance is 2.9 to 3.2 tokens of 7 per step, as on the stock build.

#### Heretic W4A16 (`darrellbest/Qwen4-35B-A3B-Heretic-W4A16`)

An uncensored build (Heretic ARA on 34 matrices of layers 19 to 35; routed experts quantized with
GPTQ to INT4 at group size 128, against group size 32 in the stock checkpoint; MTP head included
in BF16). It loads on the stage d stack unchanged: the sm_86 skinny GEMM attaches to the same 40
modules, the int8 dense path to the same 352 and the MTP draft head gets its int8 copy. The KV
pool is 764,601 tokens against 994,690 for stock at the same `--gpu-memory-utilization 0.875`.

![Heretic W4A16 against stock W4A16](data/qwen4-heretic-vllm-2x3090.png)

Cached-pass generation speed in tok/s, MTP 2, FP8 KV, no looping (`qwen4-heretic-w4a16-vllm-f247-ov-d-mtp2`
against `qwen4-vllm-f247-ov-d-mtp2`):

| Requests | Context per request | Heretic | Stock |
|---|---|---|---|
| 1 | 2K / 32K / 110K / 198K | 293 / 286 / 265 / 254 | 283 / 272 / 286 / 271 |
| 2 | 2K / 32K / 110K / 198K | 429 / 446 / 403 / 351 | 430 / 415 / 400 / 375 |
| 4 | 2K / 32K / 110K / 163K | 580 / 639 / 630 / 532 | 711 / 676 / 651 / 602 |

One and two requests are within session-to-session variation of stock; four requests are 3 to 18%
lower in this one run.

The loop adapter trained on stock Qwen4 (`ckpt_best_alesha_v3`, layers 12 to 27) loads on the
Heretic weights unchanged, and the checkpoint's BF16 vision tower loads when
`--language-model-only` is dropped (JPEG, PNG and WebP inputs answered correctly). With both,
the KV pool is 458,407 tokens at 2 passes and 345,132 at 3.

![Heretic W4A16 looped against no looping](data/qwen4-heretic-looped-vllm-2x3090.png)

Unthrottled 2× 350 W re-run (`0.0 s` thermal slowdown on both cards, zero cooldowns, Stage d
overlays, MTP 2, FP8 KV, vision on GPU; `Jaython-Heretic` `670,796` KV tokens, Looped 3-pass
`316,814` KV tokens; distinct non-repeating prompts, 384 generated tokens, temp 0). Raw rows in
[data/qwen4-heretic-2x350w.csv](data/qwen4-heretic-2x350w.csv) and
[data/qwen4-looped3-2x350w.csv](data/qwen4-looped3-2x350w.csv). Aggregate tok/s (per-agent in
parentheses):

| Setup | Concurrency | 4K | 32K | 120K | 160K–198K | Cold prefill (tok/s) |
|---|---|---:|---:|---:|---:|---:|
| Jaython-Heretic | 1× | 218.3 | 240.8 | 242.4 | 239.3 (198K) | 5,157–6,003 |
| Jaython-Heretic | 2× | 347.1 (173.6) | 416.8 (208.4) | 354.1 (177.0) | 342.6 (171.3, 198K) | 6,158–6,889 |
| Jaython-Heretic | 4× | 566.1 (141.5) | 677.5 (169.4) | 659.4 (164.8) | 620.5 (155.1, 160K) | 6,564–7,210 |
| Looped 3-Pass | 1× | 166.7 | 174.3 | 171.1 | 166.8 (198K) | 2,491–2,795 |
| Looped 3-Pass | 2× | 248.1 (124.1) | 269.3 (134.6) | 282.2 (141.1) | 242.5 (121.3, 145K) | 2,549–3,268 |
| Looped 3-Pass | 4× | 349.2 (87.3) | 479.7 (119.9) | 434.9 (108.7, 64K) | — | 3,521–3,799 |

Four requests at 78K each on the 3-pass pool (91% of it) were preempted and re-prefilled
(22 tok/s total), so that point is left out of the data; 64K each ran cleanly.

#### Smaller KV for the looped model (NVFP4 main KV, FP8 indexer keys, fp16 GDN state)

Qwen4's full-attention layers run on the QSA sparse backend, whose pool per token holds main K+V
(FP8: 512 B per KV head) and a compressed indexer key (BF16: 64 B), and whose block is sized to
one GDN state (fp32 SSM state plus BF16 conv state, 1,089,536 B). Three changes shrink it, all in
an isolated copy of the vLLM package (`temp/model-service-stack/kv4/`, diffs `kv4.diff` and
`idx/idx.diff`), not in the working install:

- `--kv-cache-dtype nvfp4` (288 B per KV head): vLLM gates it to sm_89 and later. On sm_86 it
  needs a software E4M3 encode of the per-group scales in the store kernel, the looped
  architecture name accepted, and a `customize_spec` on the indexer backend (the first non-SSM
  backend registered, which is the one block sizing asks) so the page is sized at 288 B rather
  than 512 B. Decode uses FlashInfer's existing QSA sparse kernel, which builds for sm_86.
- `--attention-config '{"indexer_kv_dtype":"fp8"}'` (32 B): the indexer's Triton kernels use
  `fp8e4nv`, which does not lower below sm_89. The cache is passed as bytes instead, written by
  a software encoder and decoded per tile in the scan; the query stays BF16.
- `--mamba-ssm-cache-dtype float16`: no code change. A simulation of one real layer over 200K
  tokens put the output error from the rounded state at 0.6% for fp16 and 5.3% for bf16 (36% on
  the worst long-memory head), so fp16 is the one to use.

Stock Qwen4, 3 looped passes, MTP 2, text only (`qwen4-vllm-f247-ov-d-loop3-mtp2-kv4all`): the
block is 1,984 tokens and the pool 678,688 tokens from 4.65 GiB of KV memory, 146K tokens per
GiB against 80K for FP8 (515K from 6.46 GiB, or 437K from 5.46 GiB, in the earlier FP8 runs).
The KV memory vLLM gets varies between starts with what else is on GPU 0.

![Looped Qwen4 with the smaller KV against FP8](data/qwen4-looped-kv4-vllm-2x3090.png)

Cached-pass generation speed in tok/s:

| Requests | Context per request | Smaller KV | FP8 |
|---|---|---|---|
| 1 | 2K / 32K / 64K / 110K / 198K | 163 / 165 / 161 / 162 / 155 | 178 / 170 / - / 166 / 160 |
| 2 | 2K / 32K / 64K / 110K / 198K | 248 / 277 / 264 / 249 / 236 | 263 / 270 / - / 239 / 239 |
| 4 | 2K / 32K / 64K / 110K | 357 / 474 / 457 / 392 | 305 / 340 / 312 / 322 |

Output quality under these three changes is not established by the sweep.

#### Looped Qwen4-35B-A3B (recurrent-depth adapter)

`sliderforthewin/Looped-Qwen4-35B-A3B` (`ckpt_best_alesha_v3`, 22.8 MB of active weights, every
LoRA `B` matrix zero) re-runs layers 12 to 27 for T passes per token through
`jasontitus/loopedqwen` `33bc0da`, `vllm_looped_qwen38`. Overlays d (int8 dense), MTP 2, FP8 KV,
tensor parallel over both cards, CSV setups `qwen4-vllm-f247-ov-d-loop2-mtp2` and
`qwen4-vllm-f247-ov-d-loop3-mtp2`. Two changes to the plugin were needed on this build:

- It refuses `tensor_parallel_size` above 1. The check is removed and all-zero LoRA pairs are
  skipped instead of wrapped, which leaves only the workspace entry and the four cross-pass
  mixers, and those act on the unsplit hidden state.
- Launched through `--hf-overrides '{"architectures": ["LoopedQwen4Moe..."]}'`, vLLM turns
  `torch.compile` on and fails in Dynamo, because this build keys its Qwen4 defaults on the stock
  architecture name. The looped class is registered as `Qwen4MoeForConditionalGeneration`
  instead.

![Looped against non-looped](data/qwen4-vllm-2x3090-looped.png)

Generation with the prompt already cached, total tok/s:

| Requests × context each | Not looped | 2 passes | 3 passes |
|---|---|---|---|
| 1 × 2K / 31K / 105K / 187K | 283 / 272 / 286 / 271 | 188 / 203 / 183 / 183 | 178 / 170 / 167 / 160 |
| 2 × 2K / 31K / 105K / 187K | 430 / 415 / 400 / 375 | 280 / 267 / 266 / 241 | 263 / 270 / 239 / 239 |
| 4 × 2K / 31K / 105K | 711 / 676 / 651 | 388 / 431 / 401 | 305 / 340 / 322 |
| 4 × 163K | 602 | 350 | does not fit |
| Prompt reading, tok/s | about 8,000 | 3,500 to 4,100 | 3,100 to 3,700 |
| FP8 pool, tokens | 994,690 | 674,336 | 515,044 |

- Each extra pass keeps its own cache for the four attention layers it repeats, so a token
  holds 14 caches at 2 passes and 18 at 3 against 10 without looping. Four requests stay cached
  to 163K each at 2 passes and to 105K each at 3 passes (124K each does not fit).
- Pools in this table and in the chart were measured with 0.4 GB in use on the card that drives
  the desktop. The other sections of this document were measured with about 2.4 GB in use
  there, which costs every build 75K to 170K tokens of pool: re-measured, stock without
  speculation holds 1,114,814 tokens, stock MTP 1 914,285, overlays b MTP 1 925,000.
- The 3-pass four-request row is from one server session (65K each: 312, 308 and 317 on three
  repeats). Two earlier sessions measured 365 to 387 at 2K to 105K and 316 at 65K, so a
  four-request total is repeatable within a session and moves about 15% between sessions.
- Per generated token, one request: 3.6 ms without looping, 5.3 ms at 2 passes, 5.9 ms at 3.
  Each extra pass adds the same 16 layer steps, but the first costs 1.7 ms and the second
  0.6 ms. Draft acceptance is unchanged (2.25 to 2.4 tokens per step in all three), and CUDA
  graph capture, the skinny GEMM kernels and the int8 kernels are active on the looped server.
  Not profiled. The plugin replaces the model's top-level layer loop with its own, so overlays
  that patch that loop (`hcfuse`, `pov`) may not apply to any of the 40 layers, and its entry
  and mixer modules run as plain PyTorch on the 8,192-wide stream with float32 normalisation.
  If the fixed part is recoverable, 2 passes would run near 230 tok/s for one request.
- Not tried: a 4-bit KV cache under the looped model. Context is what 3 passes costs (515K of
  FP8 pool, four requests to about 105K each); at half the bytes per token four requests would
  approach 200K each. Also open is whether repeated passes make the model more tolerant of
  low-bit quantisation of the KV cache or the weights; the adapter was trained on BF16 weights
  and everything here ran it on INT4 experts.
- Token likelihoods against the non-looped build at 3 passes (`nllx.py`, 10,649 tokens of plain
  text): top-1 agreement 94.8%, mean NLL 1.286 against 1.283.

## Quality: Aider polyglot

Aider's polyglot benchmark (`Aider-AI/aider` `5dc9490`, `Aider-AI/polyglot-benchmark`) run
without Docker: `whole` edit format, two attempts per problem, sampling left to the server
(temperature 1.0, top-p 0.95, top-k 20), thinking on.

### Full benchmark (225 exercises)

| Setup | Pass, first attempt | Pass within two attempts | Well-formed | By language (within two) |
|---|---|---|---|---|
| Qwen4-35B-A3B W4A16, vLLM `f247de72b` on two RTX 3090s, overlays d (int8 dense), MTP 2, FP8 KV, 200K limit, 4 threads | 49/225 (21.8%) | 145/225 (64.4%) | 95.1% | C++ 19/26, Go 22/39, Java 25/47, JavaScript 37/49, Python 27/34, Rust 15/30 |
| The same with the looped adapter, 3 passes over layers 12 to 27 | 57/225 (25.3%) | 157/225 (69.8%) | 93.8% | C++ 16/26, Go 29/39, Java 25/47, JavaScript 39/49, Python 26/34, Rust 22/30 |
| The same with the looped adapter, 2 passes, Go and Rust only (69 exercises) | 21/69 | 42/69 | 100% | Go 21/39, Rust 21/30 |
| Qwen3.8-27B MLX 4-bit, TensorFold 1.3.8, one instance per RTX 3090, DFlash2 drafter, FP8 KV, 80K window, `--reasoning-effort medium --max-tokens 32768`, 1 thread per instance | 55/225 (24.4%) | 148/225 (65.8%) | 99.6% | C++ 13/26, Go 30/39, Java 23/47, JavaScript 38/49, Python 25/34, Rust 19/30 |
| Qwen3.8-27B Coletti uncensored (`albinwoo/Qwen3.8-27B-Uncensored-oQ4e-fp16` cast to BF16), TensorFold 1.3.8, one instance per RTX 3090, DFlash2 drafter, FP8 KV, 70K window, `--reasoning-effort medium --max-tokens 32768`, 1 thread per instance | 54/225 (24.0%) | 151/225 (67.1%) | 100% | C++ 16/26, Go 26/39, Java 28/47, JavaScript 35/49, Python 26/34, Rust 20/30 |
| Qwen3.8-27B Coletti uncensored (`leminkozey/Qwen3.8-27B-Uncensored-W4A16-AutoRound`, BF16 embedding and head), vLLM `f247de72b` on two RTX 3090s, z-lab DFlash2 at 7 drafts, FP8 KV, 131K window, reasoning effort medium, 32,768-token output cap, 2 threads | 53/225 (23.6%) | 148/225 (65.8%) | 100% | C++ 15/26, Go 26/39, Java 28/47, JavaScript 35/49, Python 25/34, Rust 19/30 |
| Qwen3.8-27B OBLITERATED (`Honkware/Qwen3.8-27B-OBLITERATED-exl3-4.0bpw`, language model unchanged, stock chat template), TensorFold 1.3.8 on one RTX 3090, DFlash2 drafter, FP8 KV, 80K window, `--reasoning-effort medium --max-tokens 32768`, 1 thread | 12/225 (5.3%) | 56/225 (24.9%) | 98.2% | C++ 8/26, Go 11/39, Java 5/47, JavaScript 18/49, Python 9/34, Rust 5/30 |

![Qwen4-35B-A3B by language](data/qwen4-aider-polyglot.png)

![Qwen3.8-27B by language](data/qwen38-27b-aider-polyglot.png)

![All runs by language](data/aider-polyglot-comparison.png)

![Qwen3.8-27B Coletti against stock](data/qwen38-27b-coletti-aider-polyglot.png)

- Coletti's uncensored Qwen3.8-27B scores level with stock (151 against 148): the two runs
  disagree on 37 exercises, 20 solved only by Coletti's build and 17 only by stock. No malformed
  responses, 2 test timeouts, no replies cut at the window; 2.05M prompt and 1.30M completion
  tokens; mean 52 s per exercise. The first 18 exercises ran with the drafter dropped on one card
  (see the speed section); the run was then continued with `--cont` and the drafter on both.
- Coletti's build on vLLM (leminkozey AutoRound) scores 148, level with its MLX copy on TensorFold
  (151) and with stock (148). It disagrees with the MLX copy on 41 exercises (19 against 22) and
  with stock on 44 (22 each way), so the three are within one run's noise. No malformed responses,
  1 test timeout, no replies cut at the window; 3.12M prompt and 1.30M completion tokens; mean 60 s
  per exercise at 2 threads. The server was restarted once at 156 exercises and the run continued
  with `--cont`.

- Qwen4: 13 malformed responses in 11 exercises, no test timeouts, no exhausted context windows;
  2.32M prompt and 4.08M completion tokens; mean 154 s per exercise. The run stopped after 71
  exercises when the sandbox's memory guard killed the server, and was finished with
  `benchmark.py --cont`, which skips finished exercises and restarts the others from the
  original files.
- Qwen3.8-27B: 2 malformed responses in 1 exercise, 2 test timeouts, 4 replies cut at the
  32,768-token limit; 1.90M prompt and 1.39M completion tokens; mean 57 s per exercise. Aider
  takes one endpoint, so two `benchmark.py` processes shared the run directory with disjoint
  `--languages`. One process was killed after 170 exercises and the rest finished with `--cont`.
- Looped, 3 passes: Go 22 to 29 and Rust 15 to 22 against the same build without the adapter;
  JavaScript +2, Java level, Python -1, C++ 19 to 16. 13 of the 26 C++ exercises had a
  malformed response (11 without the adapter); no other language had more than one. 4.79M
  completion tokens against 4.08M. Java `rational-numbers` never returned an answer: each
  request ran to Aider's timeout, the benchmark's retry limit is 24 hours, and it was stopped
  by hand and counted as failed (it also fails without the adapter). The run was continued
  with `--cont` twice, once after a power loss.
- Looped, 2 passes: Rust keeps the gain (21/30 against 22/30 at 3 passes), Go does not (21/39,
  against 22/39 without the adapter). 1.66M completion tokens on these 69 exercises against
  1.70M at 3 passes and 1.31M without the adapter.
- TensorFold's defaults do not complete this benchmark on Qwen3.8-27B. Replies are capped at
  4,096 tokens and reasoning effort is unset, which builds the same prompt as `xhigh`: 388
  replies hit the cap while still reasoning and the run scored 29/225. With the cap at 32,768
  and effort still unset, nearly every reply ran to the cap. `low` and `medium` finish.
- At a 100K window the card that drives the desktop was 0.02 GiB short and TensorFold dropped
  the drafter on it without failing; 80K keeps the drafter on both.
- Qwen3.8-27B OBLITERATED, with the stock run's server settings, solves 56 exercises against
  148: 101 that stock solves fail and 9 that stock fails pass. In the failing transcripts read
  (for example Python `book-store`) the reply is reasoning that repeats the same paragraphs
  until it stops, with no file in it, so the starting stub is tested. 1.20M completion tokens
  against 1.39M, 3 h 47 min on one thread. The run does not separate the abliteration from the
  EXL3 4.0 bpw quantization, and was not repeated with thinking off, which is what the
  checkpoint's own chat template defaults to.
- A generated solution can allocate without bound in its tests (Rust `forth`, 5.2 GiB), which
  trips the sandbox's memory guard and kills the benchmark. The second half of the Qwen3.8 run
  killed any test process above 3 GiB, which fails that test.
- One run each at temperature 1.0: a pass rate is good to about ±6 points, so the two models
  are level.

### 50-problem subset

A fixed 50 of the 225 (the unseeded shuffle in `benchmark.py` is seeded with 0), 4 threads: 13
Go, 11 Rust, 11 JavaScript, 9 Java, 3 Python, 3 C++. Not comparable with published scores.

| Setup | Pass, first attempt | Pass within two attempts | By language (within two) |
|---|---|---|---|
| Qwen4-35B-A3B UD-IQ4_XS, llama.cpp `59b7165`, q4_0 KV, MTP | 5/50 (10%) | 25/50 (50%) | Go 7/13, Rust 4/11, JavaScript 8/11, Java 3/9, Python 1/3, C++ 2/3 |
| Qwen4-35B-A3B W4A16, vLLM overlays d, MTP 2, FP8 KV | 10/50 (20%) | 32/50 (64%) | Go 6/13, Rust 6/11, JavaScript 10/11, Java 5/9, Python 2/3, C++ 3/3 |

The llama.cpp run had no malformed responses or test timeouts; one problem exhausted the 50K
context window given to Aider; mean 366 s per problem. Single runs at temperature 1.0 on 50
problems: differences of a few problems are within noise.

## Quality: BIG-Bench Extra Hard

[BBEH](https://github.com/google-deepmind/bbeh) (code Apache-2.0, data CC-BY 4.0, commit `80d12ca`):
23 reasoning tasks of 200 items each, plus a 460-item mini set (20 per task). Picked to measure
the "small model smell" seen in Qwen4-35B-A3B chat (wrong counts, swapped objects, losing track of
a scene): of the open benchmarks with published mixture-of-experts and dense scores, it showed the
largest automatic-scored gap (Gemma 4 31B 74.4 against 26B-A4B 64.8). Several tasks track state
directly: shuffled objects, object counting, object properties, spatial reasoning, web of lies,
zebra puzzles, temporal sequences and disambiguation.

- Each prompt gets the paper's instruction to end with "The answer is: ...", and the reply's
  content (reasoning excluded) is scored with the repository's own `evaluate_correctness`. One
  mini item appears twice; both copies are kept and scored.
- Settings: reasoning effort xhigh, sent explicitly, and no `max_tokens`, so a reply may use the
  rest of the server's window. The models' own defaults differ (Qwen4-35B-A3B thinks at "high",
  Qwen3.8-27B at "xhigh"), and a 32K output cap cut off a sizeable share of xhigh replies before
  they answered, so runs with either were discarded.
- Score is overall accuracy, with the per-task harmonic mean the paper also reports.

## Filled-context results

Real prompts of about 105K tokens per request (30K where stated).

| Model | Engine | KV cache | Loops | Requests × context | Generation, each (tok/s) | Total (tok/s) | Prefill (tok/s) † |
|---|---|---|---|---|---|---|---|
| Dory 4B | vLLM | FP8 | 2 | 1 × 108K | 80 | 80 | 2,293 |
| Dory 4B | vLLM | FP8 | 2 | 4 × 108K | 39 | 156 | 2,294 |
| Dory 4B | vLLM | FP8 | 4 | 4 × 108K | 16 | 63 | 1,333 |
| Dory 4B | vLLM | BF16 | 4 | 1 × 108K | 38 | 38 | 912 |
| Dory 4B | vLLM | FP8 | 4 | 1 × 32K | 67 | 67 | 2,326 |
| Dory 4B | vLLM | BF16 | 4 | 1 × 32K | 43 | 43 | 2,448 |
| Dory 4B | vLLM | `int4_per_token_head` | 4 | 1 × 32K | 29 | 29 | 1,380 |
| Dory 4B | llama.cpp | q4_0 | 2 | 1 × 32K | 77 | 77 | 3,449 |
| Dory 4B | llama.cpp | q4_0 | 2 | 4 × 108K | 16 | 64 | 2,271 |
| SenseNova Loop 9B | LightLLM, MTP 4 | BF16 | 2 | 1 × 31K | 99 | 99 | 1,775 |
| SenseNova Loop 9B | LightLLM, MTP 4 | BF16 | 2 | 1 × 105K | 66 | 66 | 1,395 |
| SenseNova Loop 9B | LightLLM, MTP 4 | FP8 | 2 | 1 × 31K | 92 | 92 | 1,881 |
| SenseNova Loop 9B | LightLLM, MTP 4 | FP8 | 2 | 1 × 105K | 62 | 62 | 1,652 |
| SenseNova Loop 9B | LightLLM, MTP 4 | FP8 | 2 | 4 × 105K | 25 | 99 | 1,752 |
| SenseNova Loop 9B | LightLLM, MTP 4 | int4, group 32 | 2 | 1 × 31K | 37 | 37 | 1,694 |
| SenseNova Loop 9B | LightLLM, MTP 4 | int4, group 32 | 2 | 1 × 105K | 15 | 15 | 1,445 |
| SenseNova Loop 9B | LightLLM, MTP 4 | int4, group 32 | 2 | 4 × 105K | 4.3 | 17 | 1,153 |

Findings:

- FP8 is the KV type to use at depth. It halves the bytes read per token against BF16 and both
  engines' FP8 attention paths are fast. The 4-bit KV paths (vLLM `int4_per_token_head`, LightLLM
  `int4kv`) hold far more tokens but their attention kernels are several times slower once the
  context is filled.
- Prefill (†, inflated; see the note under [Context sweep](#context-sweep)) is 1,400 to 2,400 tok/s for every combination, so a cold 100K prompt takes 45 to 75
  seconds. Prefix caching hides this after the first turn.
- Dory at depth wants 2 loops: 4 loops costs 2.5× with four full contexts.
- The llama.cpp four-request figure may be pessimistic; prompt-cache reuse on the timed pass was
  not confirmed.
- Output quality under FP8 or 4-bit KV was not measured, only speed.

### Inkling 2 Mini by context length

llama.cpp `b714692` (SenseNova pull-request branch, which includes upstream `inkling2_loop`
support), `lmstudio-community/Inkling-2-Mini-GGUF` Q4_K_M (17.5 GB), 4 slots, no drafter. Generation
speed is from the cached second pass.

| KV cache | Filled context | 1 request (tok/s) | 4 requests, each | 4 requests, total | Prefill (tok/s) † |
|---|---|---|---|---|---|
| q4_0, 4 × 117K, 23.8 GB | 2K | 87 | 45 | 181 | 1,821 to 2,094 |
| q4_0 | 30K | 78 | 39 | 155 | 1,607 |
| q4_0 | 113K | 60 | 25 | 99 | 1,068 to 1,404 |
| f8_e4m3, 4 × 70K, 23.4 GB | 2K | 74 | 37 | 148 | 1,797 to 2,048 |
| f8_e4m3 | 30K | 57 | 24 | 96 | 1,613 |
| f8_e4m3 | 66K | 43 | 16 | 63 | 1,819 to 2,350 |
| f16, 1 slot | 27K | 81 | | | 1,723 |

- llama.cpp's q4_0 KV is faster than its FP8 KV at every depth on this card, unlike the 4-bit KV
  paths in vLLM and LightLLM.
- Only 4 of Inkling's 24 layers attend to the whole context (8 KV caches with the three loop
  passes), which is why generation falls off slowly with depth.
- KV costs about 13 KB per token with q4_0, 22 KB with f8_e4m3 and 39 KB with f16. Beside 17.5 GB
  of weights that leaves about 470K tokens with q4_0: 4 × 117K or 2 × 235K.
- `unsloth/Inkling-2-Mini-GGUF` files downloaded before the upstream merge (block count 48) do not
  load on this build.

## KV capacity on 24 GB

| Model | Engine | KV cache | Capacity |
|---|---|---|---|
| Dory 4B | vLLM | BF16 | 360K to 420K tokens in one pool |
| Dory 4B | vLLM | FP8 | 784K tokens in one pool (7 × 110K) |
| Dory 4B | vLLM | `int4_per_token_head` | 1.6M tokens in one pool |
| Dory 4B | llama.cpp, last-loop | q4_0 | 4 × 204,800 at 14.5 GB; 4 × 262,144 at 17.8 GB (4 loops) |
| Dory 4B | llama.cpp, per-loop | q4_0 | 4 × 204,800 at 19.1 GB (2 loops); does not fit at 4 loops |
| SenseNova Loop 9B | LightLLM | FP8 | 4 × 114,688 at 22.3 GB |
| SenseNova Loop 9B | LightLLM | int4, group 8 | 4 × 163,840 at 23.0 GB |
| SenseNova Loop 9B | LightLLM | int4, group 32 | 4 × 204,800 at 22.1 GB |

Dory has 36 attention layers, of which only 9 are full attention; the other 27 keep a
1,024-token window. vLLM allocates window layers per request, so short requests cost about four
times more KV per token than long ones. Use last-loop KV (`recurrent_kv_cache_mode=last_loop`):
per-loop multiplies the cache by the loop count.

## Short-prompt results

### Dory 4B, single request (tok/s)

| Setup | 1 loop | 2 loops | 4 loops |
|---|---|---|---|
| llama.cpp PR #30306, Q4_K_M | 141 | 94 | 56 |
| llama.cpp, NVIDIA Q5_K_M GGUF | | 61 | |
| llama.cpp, NVFP4 GGUF | | 90 | |
| vLLM PR #60149, NVFP4 | | 121 | 74 |
| vLLM + Triton attention | | | 85 |
| vLLM + fused decode kernels | 150 | | 90 |
| vLLM + wavefront, last-loop KV | | 183 | 173 |
| vLLM + wavefront, per-loop KV | | | 157 |
| vLLM, FP8 KV (FlashInfer) | | 128 | 79 |

### Dory 4B, parallel requests (total tok/s, vLLM tuned stack, last-loop KV)

| Loops | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|
| 1 | | | | | | 4,478 | 5,321 | 5,893 |
| 2 | 270 | 521 | 970 | 1,333 | 2,277 | 3,048 | 3,543 | 3,924 |
| 4 | 166 | 320 | 599 | 895 | 1,407 | 1,845 | 2,115 | 2,337 |

llama.cpp for comparison: 2 loops 197/282/397 at 2/4/8 and 832 at 16; 4 loops 119/171/240 at
2/4/8. These totals need about 440 tokens of context per request; at 256 requests the BF16 pool is
83% full.

### SenseNova Loop 9B on LightLLM (AWQ)

| Setup | Result |
|---|---|
| No speculation, 1 request | 63 tok/s |
| MTP 2 / 3 / 4 / 6 drafts, 1 request | 110 / 138 / 143 / 130 |
| DFlash2 3 / 5 / 7 drafts, 1 request (PyTorch FA3 fallback) | 89 / 101 / 110 |
| No speculation, 8 slots: 1 / 2 / 4 / 8 requests | 63 / 116 / 220 / 374 |
| MTP 3, 8 slots × 16K: 4 / 8 requests | 348 / 601 |
| MTP 4, int4 KV group 32, 4 × 204,800: 1 / 4 requests | 125 / 257 |

## Engine notes

### Dory 4B

- Only llama.cpp (unmerged PRs ggml-org/llama.cpp #30306 and #32970) and vLLM (PR
  vllm-project/vllm #60149) support Dory. No support was found in LightLLM, SGLang, ExLlamaV3 or
  TensorRT-LLM.
- Dory has no MTP head. The 2DSD DFlash drafter (`minseo25/2dsd-dory1.0-4b-dflash-drafter`) targets
  the BF16 checkpoint at 4 loops and runs through a research script; converting it for llama.cpp
  fails without porting work.
- Tuned vLLM stack: `chrisbennight/dory-vllm-experiments` at `dbdf4c3`, vLLM at
  `55076950b6c155f384d6766d63563c3bc20a0e3f` plus that repository's
  `patches/vllm-dory-fused-decode.patch`. Launch with `DORY_FUSED_DECODE=<repo>/kernels`,
  `VLLM_USE_FLASHINFER_SAMPLER=0`, `--attention-backend TRITON_ATTN --async-scheduling` and
  `--hf-overrides '{"n_recurrent_loops": 4, "recurrent_kv_cache_mode": "last_loop", "wavefront_decode": true}'`.
- Wavefront decoding uses the model's own loop-1 prediction as the draft for the next token and
  advances tokens at different loop depths in one pass. It runs only while a single request is
  decoding; with two or more requests the scheduler turns it off. It is exact with per-loop KV and
  approximate with last-loop KV.
- The fused kernels are written for an RTX 4090. On a 3090 Triton cannot read `float8_e4m3`
  (`fp8e4nv` needs compute capability 8.9), so the NVFP4 block scales must be widened when loaded.
  In `kernels/dory_mlp.py` and `kernels/dory_attention.py`, after
  `scale = checkpoint.get_tensor(f"{mixer}.{name}.weight_scale")`:

  ```python
  if torch.cuda.get_device_capability() < (8, 9):
      scale = scale.to(torch.float16)
  ```

- FP8 KV in vLLM (`--kv-cache-dtype fp8`) works on the 3090 only with the FlashInfer backend,
  which needs `nvcc` (`CUDA_HOME`), `ninja` and Python headers (`CPATH`) to build its kernels. The
  Triton backend refuses FP8 KV below compute capability 8.9, so wavefront and the fused kernels
  cannot currently be combined with FP8 KV on this card.
- `--kv-cache-dtype turboquant_4bit_nc` has no attention backend for this model.
- vLLM preallocates about 22.6 GB regardless of use (`--gpu-memory-utilization`).

### TensorFold

- Release 1.3.8 (`ashhart/TensorFold`) is a single binary with per-model kernel packages and builds
  for sm_80, sm_86, sm_120 and sm_121. It detects the 3090 and reports 22.6 GiB available for
  weights. NVFP4 and FP8 weights are decoded to BF16 on this card.
- It serves Qwen3.8-27B (MLX 4-bit, NVFP4 or EXL3) with the DFlash2 drafter only. Its Qwen MTP head
  code is for the Qwen MoE checkpoints (`TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP` ships the head as
  `mtp-4bit.safetensors`): the 27B's own head grafted onto the MLX checkpoint (BF16 `mtp.safetensors`,
  4-bit `mtp-4bit.safetensors`, or in the shard index) loads but is never used (`drafts: copies only`,
  49 tok/s). Its
  model list has no Inkling 2 Mini or SenseNova Loop, and Dory appears only in its known issues.
- KV options are BF16 and `--kv-cache fp8`; there is no 4-bit KV.
- `Honkware/Qwen3.8-27B-OBLITERATED-exl3-4.0bpw` loads as text with the stock DFlash2 drafter
  attached (14.25 GiB, one 160K FP8 stream on a 3090). Image input needed four changes:
  - `--vision` rejects the checkpoint: its vision tower is EXL3-quantized (`trellis`, `suh`,
    `svh` tensors, MLP width padded from 4,304 to 4,352) and TensorFold wants plain BF16 tensors
    (`model.visual.patch_embed.proj.weight: f16 …, expected bf16`, then `checkpoint has no tensor
    model.visual.blocks.0.attn.proj.weight`). Replacing `model.visual.*` with the tower from
    `TensorFold/Qwen3.8-27B-MLX-4bit` (`vision_tower.*`, 3-D convolution weights moved from
    channel-last to channel-first) loads; the 250 vision tensors the checkpoint keeps unquantized
    match stock to within 3e-8. The model then takes 15.79 GiB and 160K still fits.
  - The checkpoint's chat template writes no image placeholder (HTTP 500 "the chat template wrote
    no image placeholder") and has no tool-call path; `--chat-template` with the stock template
    fixes both.
  - `--vision` loads `libcublasLt.so.13` at run time.
  - JPEG needs `libturbojpeg` from libjpeg-turbo 3.1.4.1 exactly (3.2.1 is refused: "the library
    has another release, whose pixels can differ") and WebP needs `libwebpdecoder.so.3` from
    libwebp 1.6.0, named by `TENSORFOLD_LIBTURBOJPEG` and `TENSORFOLD_LIBWEBP`. PNG needs neither.
- A server bound to a non-loopback address serves without an API key unless one is set.

### SGLang

- Release 1.0.0 has model code for Qwen3.8-27B (the Qwen3.5 family, with MTP) and the first
  Inkling, but none for Dory or SenseNova Loop.
- Inkling 2 Mini needs the unmerged pull request sgl-project/sglang #51926 (head `ffc106d`). Its
  Rust server failed to build here; copying the pull request's `python/sglang` over the installed
  1.0.0 package loads the model code. It then refuses the RTX 3090 with either attention backend:
  `NVFP4 expert computation requires an SM100, SM103 or SM107 GPU`. The official checkpoint
  (`thinkingmachines/Inkling-2-Mini`, 19.5 GB of weights plus a 0.6 GB drafter) is the only format
  it serves, so SGLang cannot run Inkling 2 Mini on this card.
- The installed transformers 5.19.0 does not know `inkling2_loop`; 5.26.0 does.

### SenseNova Loop 9B on LightLLM

- GPU selection must be by index (`CUDA_DEVICE_ORDER=PCI_BUS_ID`); a GPU UUID breaks vLLM's
  loader. `libcudart.so.12` must be on `LD_LIBRARY_PATH`.
- FlashAttention-3 (`sglang-kernel`) is Hopper-only and crashes on the 3090. DFlash2 requires it; a
  PyTorch fallback makes DFlash2 run but slower than MTP.
- Triton backends work on the 3090 for BF16 and int4 KV. FP8 KV needs the FlashInfer backend, a
  calibration file with a row for the MTP layer, and a PyTorch fallback for the FP8 KV write
  kernel.
- int4 KV group size: 8 gives 6 bits per value, 32 gives 4.5 bits per value.
- The loop count is fixed at 2 by the checkpoint; whether the 1-loop output is usable for
  wavefront-style drafting is untested.

## Method

- Short-prompt runs: N concurrent chat completions of 400 tokens after one warm-up request.
- Filled-context runs: each request gets a distinct prompt of numbered pseudo-random log lines
  sized to the target token count, seeded by size so no point shares a prefix with a smaller one
  (runs before 2026-12-07 did share it; see †). Prefill speed is prompt tokens over time to first token.
  Since 2026-12-07 a repeat can vary the prompt (`SWEEP_REP`): new filler text and a different
  request each time, a prose summary, a Python program or a JSON listing.
  Generation speed is measured on a second pass over the same prompts, served from the prefix
  cache, so that no request is decoding while another is still reading its prompt. Timing a
  parallel run in one pass understates generation speed several times over.

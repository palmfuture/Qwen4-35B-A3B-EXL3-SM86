# Qwen4-35B-A3B-EXL3-SM86 (`v1.2`)

Reproducible recipe, scripts, and engine patch for serving **EXL3-quantized Qwen4-35B-A3B** (`3.5 bpw` and `4.0 bpw`, with BF16 PLE and 2026-12-07 MTP weights) on **2x or 4x NVIDIA GeForce RTX 3060 12 GB (`sm_86`)** using a patched native [TensorFold](https://github.com/ashhart/TensorFold) (`d0a52a25`) engine.

> **Unofficial community build** — not affiliated with Qwen / Alibaba, TensorFold, turboderp / ExLlamaV3, MiaAI-Lab, or NVIDIA. See [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and [`CREDITS.md`](CREDITS.md) for full upstream attributions and license terms.

## Highlights (`v1.2`)

- **Real Multi-GPU TP4 / TP2 + EP on Ampere (`sm_86`):** Shards Gated DeltaNet (GDN), Qwen Sparse Attention (QSA), shared experts, routed experts (tunable per-GPU `SPLIT`), and `lm_head` across 2 or 4 cards in a single native process with Multi-GPU CUDA Graphs.
- **Shared Paged NVFP4 KV Pool + Unified P2P Index Pool (`core.kv_pool`, `ptok=256`):** Compact rank-0 `lm_head`/HC slabs (`TF_QWEN4_COMPACT_R0_VRAM=1`, `SPLIT=28,76,76,76`) + 4-GPU Unified P2P `idx` pool (`TF_QWEN4_UNIFIED_IDX=1`) expand `4.0 bpw` + Vision KV capacity from **`870.1K` -> `1,202,944` tokens (`+38.2%`, `4,699` pages)** with 4-GPU VRAM symmetry within `28 MiB` (`828/800/800/820 MiB` free), while supporting `64K x 4` / `32K x 2` on 2x RTX 3060.
- **Zero-Copy Paged + Vision Prefix Cache (`PROMPT_CACHE_GIB=8` on 4 cards) & SRPT Scheduling:** Doubles Host-RAM prefix cache capacity (`~124` states, zero swap) and uses `TENSORFOLD_PREFILL_ORDER=srpt` to keep active decode at **`85.63 tok/s` (`5.34x`)** during concurrent `40K` uncached prefills.
- **Native Qwen4 CUDA Vision (`VISION=1`, up to `48` images/request):** Runs `model.visual.*` natively on GPU 0 with per-image `capPatches`, single-image GPU staging + Host-RAM per-slot rows (`0.95 GiB` GPU 0 total for `48 images × 512 tok/img`, `fixed` share, `128 MiB` image / `192 MiB` HTTP body caps), CUDA 3D M-RoPE (`[11, 11, 10]`), CUDA Graph decode (`rope_delta`), and multi-turn Vision Prefix Cache.
- **Distributed Local QSA Index Scoring & Adaptive MTP (`k=1..5`):** `TF_QWEN4_DIST_QSA=1` scores each GPU's local `idx` pages in parallel with `cp.async` (`4x` VRAM bandwidth) and uses Gather-to-R0 packed broadcast (`15–18 MiB/layer`), boosting **`490K` 3-needle prefill from `2,279.3` -> `2,603.3 tok/s` (`+14.2%`, `-26.7s`, bit-exact parity)** with all 4 GPUs balanced at `92–96%`. Adaptive MTP `k=1..5` (`TF_QWEN4_MTP_ADAPTIVE_CAPS=5,4,3,3`) + batched GPU sampling (`TF_QWEN4_BATCH_SAMPLE=1`) + `64K` graph buckets (`TF_QWEN4_GRAPH_BKT_STEP=65536`) push `code 1s` to **`181.9 tok/s` (peak `185.2`)** and `8s` decode up **`+7–8%`**.
- **v1.2 Long-Context Decode & Sync Hardening:** Adds bank-conflict-free `float4` shared-memory QSA decode kernel (`fn_qsa_scores_local_f4`, `39` regs, `0` spill, default ON via `TF_QWEN4_QSA_DECODE_F4=1`), lifts `fn_qsa_merge_topk` / `fn_qsa_merge_topk_pack` occupancy from `1 -> 3 CTA/SM` (`512` threads), makes Gather-to-R0 `r0_pack` synchronization self-contained across segments and layers (`ev_kv2` overlapped with Phase 3, `0` overhead / `0 B` VRAM), and hardens `cuda_draw.zig` with `meta_rows = rows + streams` + explicit `error.Qwen4DrawShape`. Verified **100% bit-exact** (`0/2048` kernel bit diff, identical greedy `text_sha` at `8K/32K/128K`), giving **`+3.2%`** at `155K` 1-stream decode (`109.09 -> 112.59 tok/s`) and **`-4.2% ms/round`** at `155K` 4-stream decode on top of `DIST_QSA=1`'s **`2.46x`** (`45.95 -> 112.87 tok/s`) long-context gain.
- **Native `ThaiGuardV2.3` (`THAI_GUARD=1`):** Optional CUDA logits-penalty kernel (MTP-exact, CUDA Graph safe, `<tool_call>`/`<tool_response>`-safe) that eliminates CJK/foreign-script and Thai-glued-Latin leaks on Thai prompts and multi-step agent/tool loops (with dynamic Thai-output activation) while leaving Chinese/multilingual prompts untouched.

---

## Requirements

- **GPUs:** 2x or 4x NVIDIA `sm_86` GPUs with `>= 12 GiB` VRAM each (tested on RTX 3060 12 GB, PCIe Gen3, driver `580.173`, CUDA `13.2`). CUDA P2P improves multi-GPU throughput (an optional user-supplied `P2P_LIB` host path is supported, though not required; this repo does **not** bundle or patch `libcuda.so.1`, and patching NVIDIA proprietary libraries may conflict with the NVIDIA CUDA EULA).
- **Host RAM & Storage:** `>= 32 GiB` RAM (for Host-RAM prefix cache snapshots and PLE I/O) and `~63 GB` fast NVMe per checkpoint (the `38.15 GiB` BF16 PLE n-gram table is streamed from disk at runtime).
- **Build Tools:** `git`, `nvcc` (CUDA Toolkit), and [`zig`](https://ziglang.org) (`0.17.0`, matching upstream TensorFold `d0a52a25`).

---

## Quick Start

### 1. Download an EXL3 Checkpoint

| Variant | Hugging Face Repo | Ex-PLE Shards | Total Disk (incl. BF16 PLE) | Recommended For |
|---|---|---:|---:|---|
| **`4.0 bpw`** | [`palmfuture/Qwen4-35B-A3B-EXL3-4.0bpw`](https://huggingface.co/palmfuture/Qwen4-35B-A3B-EXL3-4.0bpw) | `19.90 GiB` | `58.12 GiB` (`62.40 GB`) | Highest fidelity (default production choice on 4x 3060) |
| **`3.5 bpw`** | [`palmfuture/Qwen4-35B-A3B-EXL3-3.5bpw`](https://huggingface.co/palmfuture/Qwen4-35B-A3B-EXL3-3.5bpw) | `17.93 GiB` | `56.15 GiB` (`60.29 GB`) | Largest KV pool on 4x 3060 or `64K x 4` on 2x 3060 |

```bash
hf download palmfuture/Qwen4-35B-A3B-EXL3-4.0bpw --local-dir ~/models/Qwen4-35B-A3B-EXL3-4.0bpw
# Optional: 3.5 bpw variant (shares 12 byte-identical ple-* files = 38.15 GiB; hard-link them to avoid re-downloading)
hf download palmfuture/Qwen4-35B-A3B-EXL3-3.5bpw --local-dir ~/models/Qwen4-35B-A3B-EXL3-3.5bpw
```

### 2. Clone Upstream TensorFold, Apply Patch, and Build (`sm_86`)

```bash
./scripts/build.sh
```

`scripts/build.sh` clones [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold), checks out commit `d0a52a25`, applies the 16-patch series in [`patches/`](patches/README.md) (`0001`–`0016`), and builds `tensorfold-native` for `sm_86` (override `SRC_DIR`, `ZIG_BIN`, `NVCC_BIN`, or `SM` if needed).

### 3. Launch the Server

```bash
# 4x RTX 3060, 4.0 bpw, Vision ON (48 imgs / 24,576 tok fixed), ThaiGuard ON, 4 GiB Prefix Cache, 512K ctx x par=8 (870K Paged NVFP4 KV)
BPW=4.0 ./start.sh

# 4x RTX 3060, 3.5 bpw, Vision ON, ThaiGuard ON, 4 GiB Prefix Cache, 512K ctx x par=8
./start.sh

# 4x RTX 3060, text-only maximum KV pool (1.13M @ 3.5 bpw, 965K @ 4.0 bpw)
VISION=0 PROMPT_CACHE_GIB=0 ./start.sh
BPW=4.0 VISION=0 PROMPT_CACHE_GIB=0 ./start.sh

# 2x RTX 3060 (24 GiB VRAM), 3.5 bpw (64K ctx x par=4, 89.6K Paged NVFP4 KV, Vision OFF)
RANKS=2 BPW=3.5 ./start.sh

# 2x RTX 3060 (24 GiB VRAM), 4.0 bpw (32K ctx x par=2, 55.5K Paged NVFP4 KV, REPL_HC=0, Vision OFF)
RANKS=2 BPW=4.0 ./start.sh

# Inspect exact launch command without starting / stop server
DRY_RUN=1 ./start.sh
./stop.sh
```

Copy `.env.example` to `.env` to persist custom settings (such as `PORT`, `SERVED_NAME`, `MODEL_DIR`, `VISION`, `THAI_GUARD`, or `PROMPT_CACHE_GIB`). CLI environment overrides (e.g. `RANKS=2 BPW=4.0 ./start.sh`) always take precedence over `.env`.

> **Security note (LAN / remote access):** The server binds to `127.0.0.1` by default (`HOST=127.0.0.1`) with `--metrics-open` disabled. Before exposing the API on a LAN with `HOST=0.0.0.0`, set `TENSORFOLD_API_KEY=<secret>` (or `TENSORFOLD_API_KEY_FILE=/path/to/keys.txt`) so requests require `Authorization: Bearer ...` authentication. The raised `192 MiB` HTTP body cap applies only to chat/multimodal routes when `--vision` is active; all other routes remain capped at `32 MiB` (or `64 KiB` for bodyless routes).

---

## Measured Benchmarks (`v1.2` Long-Context Decode & Ablations, 4x RTX 3060 `sm_86`)

Measured on `4x RTX 3060 12 GB` (`4.0 bpw`, `SPLIT=28,76,76,76`, `UNIFIED_IDX=1`, `VISION=1`, `THAI_GUARD=1`, `PROMPT_CACHE_GIB=8`, `MTP k=1..5`, `temperature=0.0` greedy parity check):

### Long-Context Decode (`DIST_QSA=0` vs `DIST_QSA=1`)

| Context (Actual Tok) | Streams | `DIST_QSA=0` TTFT | `DIST_QSA=1` TTFT | `DIST_QSA=0` Decode | `DIST_QSA=1` Decode | Speedup | Greedy `text_sha` |
|---|---:|---:|---:|---:|---:|---|---|
| `8K` (`9,755`) | `1s` | `3.85 s` | `3.94 s` | `114.29 tok/s` | **`121.57 tok/s`** | **`+6.4%`** | Exact match |
| `32K` (`38,797`) | `1s` | `13.95 s` | `13.67 s` | `94.70 tok/s` | **`125.55 tok/s`** | **`+32.6%`** | Exact match |
| `32K` (`38,798`) | `4s` | `1.76 s` | `1.57 s` | `98.56 tok/s` | **`132.50 tok/s`** | **`+34.4%`** | — |
| `128K` (`154,959`) | `1s` | `72.09 s` | **`56.05 s`** (`+28.6%`) | `45.95 tok/s` | **`112.87 tok/s`** | **`2.46x` (`+145.6%`)** | Exact match |
| `128K` (`154,960`) | `4s` | `3.05 s` | `4.28 s` | `45.52 tok/s` | **`97.36 tok/s`** | **`2.14x` (`+113.9%`)** | — |

### `v1.2` `fn_qsa_scores_local_f4` Decode Kernel (`DIST_QSA=1`, 100% Bit-Exact)

| Kernel (`TOPK=1024`) | `8K 1s` (`ms/r`) | `32K 1s` (`ms/r`) | `128K 1s` (`ms/r`) | `128K 4s` (`ms/r`) | Unit Test Bit-Diff |
|---|---:|---:|---:|---:|---|
| `v1.1` (`fn_qsa_scores_local`, `48` regs) | `117.87` (`18.18`) | `126.61` (`14.59`) | `109.09` (`16.57`) | `171.53` (`11.54`) | Reference |
| **`v1.2` (`fn_qsa_scores_local_f4`, `39` regs)** | `117.33` (`18.26`) | `126.70` (`14.59`) | **`112.59` (`16.06`, `+3.2%`)** | `168.16` (**`11.06`, `-4.2% ms/r`**) | **`0 / 2,048` (`max=0.0`)** |

- `SPLIT` sweep (`24..29` experts on GPU 0) confirmed `SPLIT=28,76,76,76` maximizes KV pool (`4,699` pages / `1.203M` tok) with balanced VRAM (`828/800/800/820 MiB`) and highest `8K`/`32K` `1s` decode; `490K` 3-needle prefill stays at `2,613 tok/s` (`3/3` hits) with `0%` overhead from the self-contained cross-layer `ev_kv2` barrier.

---

## Measured Benchmarks (`v1.1` vs `v1.0`, TensorFold on 4x RTX 3060 `sm_86`)

Measured on `4x RTX 3060 12 GB` (`4.0 bpw`, `VISION=1` 48-image host-backed `0.95 GiB`, `THAI_GUARD=1`, `CONTEXT=524288`, `PARALLEL=8`, `WINDOW=1024`, user-supplied `P2P_LIB` not bundled):

| Metric | `v1.0` (`SPLIT=22,78,78,78`, `MTP<=3`, `PCACHE=4G`) | **`v1.1` (`SPLIT=28,76,76,76`, `UNIFIED_IDX+DIST_QSA`, `MTP<=5`, `srpt`, `PCACHE=8G`)** | Delta |
|---|---:|---:|---|
| **Shared Paged NVFP4 KV Pool** | `870,144` tok (`3,399` pages) | **`1,202,944` tok (`4,699` pages)** | **`+38.2%`** |
| **Free VRAM Symmetry (GPUs 0–3)** | `1010 / 800 / 834 / 820 MiB` | **`828 / 800 / 800 / 820 MiB`** | Within `28 MiB` |
| **490K 3-Needle (`489,703` tok)** | `2,279.3 tok/s` (`214.85 s`, `3/3`) | **`2,603.3 tok/s` (`188.11 s`, `3/3`)** | **`+14.2%`** (`-26.7 s`), 4 GPUs `92–96%` |
| **100K 3-Needle (`112,300` tok)** | — | **`2,766.6 tok/s` (`40.59 s`, `3/3`)** | `3/3` hits |
| **Decode under 40K Prefill (`interfere`)** | `16.05 tok/s` | **`85.63 tok/s`** (`min 80.81`) | **`5.34x`** |
| **Decode `en` (1 / 4 / 8 streams)** | `124.8 / 261.4 / 362.8 tok/s` | **`132.2 / 259.6 / 388.7 tok/s`** | `1s +5.9%`, `8s +7.1%` |
| **Decode `th` (1 / 4 / 8 streams)** | `108.7 / 242.0 / 319.0 tok/s` | **`115.2 / 236.3 / 343.9 tok/s`** | `1s +6.0%`, `8s +7.8%` |
| **Decode `code` (1 / 4 / 8 streams)** | `158.9 / 343.8 / 454.7 tok/s` | **`181.9 (pk 185.2) / 353.9 / 487.4 tok/s`** | `1s +14.4%`, `8s +7.2%` |
| **Bit-Exact Greedy Parity (`10K`, `10K pcache`, `36K`)** | Reference (`UNIFIED_IDX=0`) | **`3/3` exact `token_sha` & `text_sha` match** | `0` drift |
| **Tool Calls / JSON / `ThaiGuardV2.3`** | `20/20` / `12/12` / `cjk=0` | **`20/20` / `12/12` / `cjk=0`** | `100%` pass |

---

## Measured Benchmarks (`v1.0`, TensorFold on RTX 3060 `sm_86`)

All serving benchmarks were measured natively on `tensorfold-native` (`sm_86`, RTX 3060 12 GB, PCIe Gen3 with P2P, Shared Paged NVFP4 KV `ptok=256`, Adaptive MTP `k=1..3`) using the scripts in [`bench/`](bench/): *(Measured with a user-supplied `P2P_LIB` — not bundled; multi-GPU throughput without P2P will be lower.)*
- `bench/fbench_tf.py`: `en`, `th`, `code`; `512` output tokens; `temperature=0.7, top_p=0.8, top_k=20, enable_thinking=False`.
- `bench/prefill_needle.py`: solo `40K` prefill (`40,171` tokens) and `490K` 3-needle retrieval (`489,703` tokens).
- `bench/tooltest.py`: 2 rounds = `20` tool-calling checks + `12` JSON schema checks.

### 1. Full-Feature Configuration (`4x RTX 3060`, `4.0 bpw`, `VISION=1`, `THAI_GUARD=1`, `PROMPT_CACHE_GIB=4`)

Configuration: `SPLIT=22,78,78,78`, `CONTEXT=524288`, `PARALLEL=8`, `WINDOW=1024`, `--vision --vision-image-tokens 2048 --vision-max-images 4`, `TF_THAI_GUARD=1`.

| Metric | Measured Result |
|---|---|
| **Shared Paged NVFP4 KV Pool** | **`836,096` tokens** (`3,266` pages, `2,551 MiB/GPU`, `reserve=800 MiB`) |
| **Steady-State VRAM (GPUs 0–3)** | `11,229 / 11,119 / 11,085 / 11,099 MiB` (`OOM=0`) |
| **Decode `en` (1 / 4 / 8 streams)** | **`131.5 / 250.3 / 356.7 tok/s`** |
| **Decode `th` (1 / 4 / 8 streams)** | **`117.4 / 237.0 / 321.2 tok/s`** |
| **Decode `code` (1 / 4 / 8 streams)** | **`165.5 / 352.7 / 428.4 tok/s`** |
| **Solo 40K Prefill (`40,171` tok)** | **`2,840.1 tok/s`** (`14.14 s`) |
| **490K 3-Needle (`489,703` tok)** | **`3/3` hits**, **`2,262.6 tok/s`** (`216.43 s`), `OOM=0` |
| **Tool Calls & JSON Schema** | **`20/20` tool calls, `12/12` JSON** |

#### Vision & Vision Prefix Cache (`4x RTX 3060`, `4.0 bpw`, `VISION=1`, `PROMPT_CACHE_GIB=4`)

| Test Case | Prompt / Cached Tokens | TTFT | Outcome |
|---|---:|---:|---|
| Image Turn 1 (cold encode + prefill) | `1,471 / 0` | `3.175 s` | Accurate OCR + Thai answer (`cjk=0`) |
| Image Turn 2 (follow-up on same image) | `1,549 /` **`1,467`** (`94.7%`) | **`0.149 s`** (`21.3x` faster) | Skips vision tower & image prefill (`cjk=0`) |
| Image Turn 3 (second follow-up) | `1,606 /` **`1,467`** | **`0.177 s`** | Consistent multi-turn answer (`cjk=0`) |
| Image Hash Isolation (Red PNG vs Blue PNG) | `95 / 0` each | `0.089 s / 0.087 s` | Distinct answers (`สีแดง` vs `สีน้ำเงิน`), zero cross-image collision |
| Multi-Image (2 images in one prompt) | `1,269 / 0` | `1.799 s` | Both images answered accurately |
| Concurrent Vision T2 + 3 Text Requests | `cached=1,467` on vision req | `0.13–0.42 s` | **`4/4` pass** in `1.93–2.52 s` |
| **48-Image Single-Turn (`24,576 tok`, `fixed`)** | `8,494 / 0` (`23.79 MiB` PNGs, `31.72 MiB` body) | `7.24 s` total | Accurate identification of images #1, #24, #48 (`0.95 GiB` Vision GPU0, **`870,144` KV pool**, GPUs `10,903–11,111 MiB`) |
| **Multi-Turn Fixed-Share Cache (4 -> 8 imgs)** | `1,474 / 741` cached (`100%` of T1) | `1.06 s` total | Skips re-encoding cached images; answers new images accurately |

#### Native `ThaiGuardV2.3` Verification (`4x RTX 3060`, `4.0 bpw`, `THAI_GUARD=1` vs `0`)

| Suite | `THAI_GUARD=0` | `THAI_GUARD=1` (`ThaiGuardV2.3`) | 1-Stream Decode |
|---|---|---|---:|
| `story_th` | CJK `1/3`, glued-Latin `2/3` | **`0/6` CJK, `0/6` glued, `0/6` 3rd-script** | `118.5 tok/s` |
| `essay_th` | CJK `2/3` | **`0/6` CJK, `0/6` glued, `0/6` 3rd-script** | `123.4 tok/s` |
| `tech_th` | `0/3` | **`0/4` CJK, `0/4` glued, `0/4` 3rd-script** | `133.4 tok/s` |
| `code_th` | CJK `1/3` | **`0/6` CJK, `0/6` glued, `0/6` 3rd-script** | `136.7 tok/s` |
| Negative controls (`bi_zh`, `ctrl_zh`) | Normal Chinese | **Normal Chinese preserved** (`13` / `106` CJK chars) | Normal |

---

### 2. Zero-Copy Paged Prefix Cache Scaling (`4x RTX 3060`, `4.0 bpw`, `VISION=0`, `PROMPT_CACHE_GIB=4`)

Measured on the `965,120`-token Shared Paged NVFP4 KV pool (`CONTEXT=524288`, `PARALLEL=8`, Adaptive MTP active on resumed turns):

| Scenario | Prompt / Cached Tokens | Cold TTFT | Cached Hit TTFT | Speedup | Notes |
|---|---:|---:|---:|---:|---|
| Unaligned tail parity | `4,551 / 4,546` | `2.699 s` | **`0.046 s`** | **`58.7x`** | `158–168 tok/s` MTP on resumed turn |
| `64K` multi-turn (`T1 -> T2 / T3`) | `62,267 -> 62,526` (`62,502` cached) | `21.88 s` | **`0.087 s / 0.095 s`** | **`251x`** | `135.0 / 162.4 tok/s` |
| `436K` long-context multi-turn | `436K` | `183.67 s` | **`0.193 s`** | **`952x`** | Zero-copy KV page reuse |
| `490K` 3-needle + `kv_pool` reclaim | `490,087 -> 490,153` (`490,136` cached) | `213.56 s` | **`0.249 s`** | **`857x`** | T1 `3/3` (`2,294.8 tok/s`), `OOM=0` |
| `6` concurrent shared-prefix requests | `15,115 / 15,105` (all 6) | `5.71 s` | **`0.074–0.690 s`** | — | **`6/6` pass** across all 4 ranks in `0.76 s` |

---

### 3. 4-Preset Hardware Matrix (Text-Only: `VISION=0`, `PROMPT_CACHE_GIB=0`, `THAI_GUARD=0`)

Measured with `WINDOW=1024`, Shared Paged NVFP4 KV (`ptok=256`), and Adaptive MTP (`k=1..3`); all presets passed with `OOM=0` and `ERR=0`:

| Preset | GPUs & `SPLIT` | Context x Slots | Shared Paged NVFP4 KV | Prefill (warm) | `en` (`tok/s`) | `th` (`tok/s`) | `code` (`tok/s`) | Tools & JSON |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`4x 3060`, `3.5 bpw`** | `4` (`32,75,75,74`) | `512K` x `8` | **`1,127,680` tok** (`4,405p`) | **`3,082.0`** *(40K)* | `137.5 / 267.6 / 391.5` *(1/4/8s)* | `123.4 / 254.1 / 349.1` | **`180.2 / 369.1 / 492.0`** | `20/20`, `12/12` |
| **`4x 3060`, `4.0 bpw`** | `4` (`36,74,73,73`) | `512K` x `8` | **`965,120` tok** (`3,770p`) | **`3,081.0`** *(40K)* | `135.5 / 272.7 / 388.3` *(1/4/8s)* | `122.4 / 247.9 / 359.4` | **`177.4 / 378.8 / 500.9`** | `20/20`, `12/12` |
| **`2x 3060`, `3.5 bpw`** | `2` (`100,156`) | `64K` x `4` | **`89,600` tok** (`350p`) | **`2,335.7`** *(40K)* | `122.5 / 168.0 / 253.6` *(1/2/4s)* | `105.6 / 149.1 / 229.5` | **`159.6 / 243.8 / 337.6`** | `20/20`, `12/12` |
| **`2x 3060`, `4.0 bpw`** | `2` (`104,152`, `REPL_HC=0`) | `32K` x `2` | **`55,552` tok** (`217p`) | **`1,857.2`** *(18K)* | `118.0 / 162.3` *(1/2s)* | `106.1 / 150.4` *(1/2s)* | **`161.3 / 234.4`** *(1/2s)* | `20/20`, `12/12` |

- **Long-context & concurrency checks (4x 3060):**
  - `4x 3060`, `3.5 bpw`: `needle490k` **`3/3`** (`2,283.8 tok/s`), mixed **`490K + 6x 2K` concurrent** pass (`221.6 s`), `8` concurrent requests pass (`8/8` in `10.53 s`).
  - `4x 3060`, `4.0 bpw`: `needle490k` **`3/3`** (`2,279.3 tok/s`), `8` concurrent requests pass (`8/8` in `10.61 s`).
- **2-card isolation:** In `RANKS=2` presets, GPUs 2–3 remain untouched (`4 MiB`).

---

### 4. Checkpoint Weight-Level Quality (`EXL3 3.5 bpw` vs `4.0 bpw` vs BF16)

Evaluated on `klset.json` (`243` prompts, **`80,189` assistant token positions**) using `exllamav3` (`flash_attn_nc`, full-precision KV) against exact BF16 reference logits. This isolates weight quantization quality between the two EXL3 checkpoints separately from runtime NVFP4 KV quantization.

| Checkpoint | Ex-PLE Shards | Avg Decoder bpw (avg / cfg) | Mean KL vs BF16 | Top-1 Agree vs BF16 | Avg Layer SQNR |
|---|---:|---:|---:|---:|---:|
| [`Qwen4-35B-A3B-EXL3-3.5bpw`](https://huggingface.co/palmfuture/Qwen4-35B-A3B-EXL3-3.5bpw) | `17.93 GiB` | `3.861 / 3.69` | `0.0794` | `93.13%` | `46.93 dB` |
| **[`Qwen4-35B-A3B-EXL3-4.0bpw`](https://huggingface.co/palmfuture/Qwen4-35B-A3B-EXL3-4.0bpw)** | **`19.90 GiB`** | **`4.335 / 4.17`** | **`0.0536`** | **`94.38%`** | **`49.31 dB`** |

Selected category breakdown (`4.0 bpw` / `3.5 bpw` KL and Top-1):
- `code`: `0.0143` (`97.70%`) / `0.0234` (`97.02%`)
- `code_th`: `0.0238` (`96.71%`) / `0.0333` (`95.72%`)
- `tool`: `0.0129` (`98.44%`) / `0.0182` (`98.62%`)
- `math`: `0.0123` (`97.63%`) / `0.0181` (`97.63%`)
- `tech_th`: `0.0418` (`94.76%`) / `0.0590` (`93.93%`)
- `think`: `0.0658` (`93.55%`) / `0.0947` (`92.18%`)

---

## Verification Scripts (`bench/`)

Once the server is running on port `8899`:

```bash
# Decode throughput (en, th, code; 1 / 4 / 8 streams)
python3 bench/fbench_tf.py http://127.0.0.1:8899 Qwen4-35B-A3B-EXL3-4.0bpw run1 /tmp/fbench.json 1,1,4,8

# 40K prefill speed and 490K 3-needle retrieval
python3 bench/prefill_needle.py http://127.0.0.1:8899 Qwen4-35B-A3B-EXL3-4.0bpw prefill36k
python3 bench/prefill_needle.py http://127.0.0.1:8899 Qwen4-35B-A3B-EXL3-4.0bpw needle490k

# Tool calling (20 checks) and JSON schema (12 checks)
python3 bench/tooltest.py http://127.0.0.1:8899 Qwen4-35B-A3B-EXL3-4.0bpw /tmp/tooltest.json 2
```

---

## Repository Layout

```text
.
├── README.md
├── LICENSE                                      # Apache License 2.0
├── NOTICE                                       # Required upstream notices (TensorFold, Qwen4, ExLlamaV3, ...)
├── THIRD_PARTY_NOTICES/                         # Verbatim upstream notices (TensorFold, MIT, MiaAI-Lab)
├── CREDITS.md                                   # Detailed upstream credits, EULA notice & BibTeX citations
├── .env.example                                 # Environment override template
├── start.sh                                     # Launch tensorfold-native with tuned sm_86 defaults
├── stop.sh                                      # Stop running server for the configured PORT
├── scripts/
│   ├── build.sh                                 # Clone TensorFold d0a52a25, apply patch, build sm_86 binary
│   └── config.sh                                # Shared defaults & per-preset SPLIT/KV/Vision settings
├── patches/
│   ├── README.md                                # Index of the 16 topic patches (62 files)
│   └── 0001..0016-*.patch                       # Modular patch series against TensorFold d0a52a25
└── bench/
    ├── fbench_tf.py                             # Multi-stream decode benchmark (en / th / code)
    ├── prefill_needle.py                        # 40K prefill & 490K 3-needle verifier
    └── tooltest.py                              # Tool-calling & JSON schema suite
```

## License & Attribution

- This repository's scripts, benchmark utilities, documentation, and original patch additions are licensed under the **[Apache License, Version 2.0](LICENSE)** (`Copyright 2026 palmfuture`).
- Upstream **[TensorFold](https://github.com/ashhart/TensorFold)** (`d0a52a25`) is licensed under Apache-2.0 (with pre-0.6.0 code keeping its MIT notice), **[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** is licensed under Apache-2.0, and **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** is licensed under the MIT License.
- Verbatim upstream notices are preserved in [`NOTICE`](NOTICE) and [`THIRD_PARTY_NOTICES/`](THIRD_PARTY_NOTICES/), and every patch carries an Apache-2.0 modification header.
- See [`CREDITS.md`](CREDITS.md) for full upstream license separation (including NVIDIA EULA notes) and BibTeX citation for `palmfuture/Qwen4-35B-A3B-EXL3-SM86`.

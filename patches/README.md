# TensorFold `sm_86` Patch Series (`d0a52a25`)

This directory splits the Qwen4 EXL3 multi-GPU `sm_86` modifications against upstream [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (`d0a52a25`) into **16 focused, non-overlapping topic patches** (57 files total) so each subsystem is easy to read, review, and maintain.

`scripts/build.sh` applies all `patches/[0-9][0-9][0-9][0-9]-*.patch` files in numeric order.

| Patch | Topic | Files | Lines (`+` / `-`) |
|---|---|---:|---:|
| [`0001-build-and-environment-flags.patch`](0001-build-and-environment-flags.patch) | Build wiring and Qwen4 EXL3/SM86 environment flags | `3` | `+83 / -3` |
| [`0002-cuda-runtime-context-and-cublaslt.patch`](0002-cuda-runtime-context-and-cublaslt.patch) | CUDA driver ABI, context helpers, and cuBLASLt BF16 GEMM auto-tune | `3` | `+92 / -0` |
| [`0003-cuda-kernels-exl3-experts-and-prompt.patch`](0003-cuda-kernels-exl3-experts-and-prompt.patch) | EXL3 grouped experts, local weighted reduction, and prompt linear kernels | `5` | `+549 / -22` |
| [`0004-cuda-kernels-qwen4-projection-and-routing.patch`](0004-cuda-kernels-qwen4-projection-and-routing.patch) | Qwen4 W8A16/BF16 projection GEMV/GEMM and MoE routing CUDA kernels | `2` | `+2767 / -1` |
| [`0005-cuda-kernels-qwen4-hc-and-gdn.patch`](0005-cuda-kernels-qwen4-hc-and-gdn.patch) | Qwen4 Hyper-Connections (HC) and Gated DeltaNet (GDN) CUDA kernels | `3` | `+2398 / -2` |
| [`0006-cuda-kernels-flashnext-paged-nvfp4-attn-mrope.patch`](0006-cuda-kernels-flashnext-paged-nvfp4-attn-mrope.patch) | Paged NVFP4 QSA attention, unified P2P idx pages, 4-GPU distributed local QSA `float4` decode + 512-thread merge kernels, and 3D M-RoPE | `6` | `+2891 / -19` |
| [`0007-qwen4-model-weights-and-ple.patch`](0007-qwen4-model-weights-and-ple.patch) | Qwen4 model config, weight metadata, HC layout, and BF16 PLE disk rows | `6` | `+127 / -13` |
| [`0008-qwen4-state-layout-and-snapshots.patch`](0008-qwen4-state-layout-and-snapshots.patch) | Qwen4 batch state (incl. host-backed vision rows), paged slot layout (MTP k<=5), and Host-RAM prefix snapshots | `5` | `+244 / -30` |
| [`0009-qwen4-cuda-gpu-ops-and-gdn-attention.patch`](0009-qwen4-cuda-gpu-ops-and-gdn-attention.patch) | Qwen4 CUDA GPU ops, GDN, distributed QSA paged attention (`float4` decode + 512t merge) wrappers, and experts | `5` | `+1941 / -60` |
| [`0010-qwen4-cuda-exl3-weights-and-loader.patch`](0010-qwen4-cuda-exl3-weights-and-loader.patch) | Qwen4 EXL3 sharded multi-GPU loader, compact rank-0 VRAM slabs, balanced P2P KV, and W8A16/BF16 conversion | `1` | `+1835 / -60` |
| [`0011-qwen4-multi-gpu-tp-paged-kv-engine.patch`](0011-qwen4-multi-gpu-tp-paged-kv-engine.patch) | Qwen4 TP4/TP2+EP multi-GPU engine with Unified P2P idx pool, Distributed Local QSA (self-contained cross-layer `ev_kv2` barrier), 64K graph buckets, and Prefix Cache | `2` | `+6282 / -4` |
| [`0012-qwen4-adaptive-mtp-and-shared-drafts.patch`](0012-qwen4-adaptive-mtp-and-shared-drafts.patch) | Multi-stream Adaptive MTP (k=1..5) drafter, configurable per-concurrency caps, and shared draft rounds | `7` | `+1182 / -30` |
| [`0013-qwen4-native-thai-guard.patch`](0013-qwen4-native-thai-guard.patch) | Native ThaiGuardV2.3 CUDA logits penalty kernel, agent/tool-safe state machine, hardened `meta_rows` draw bounds, and batched GPU sampling | `3` | `+964 / -13` |
| [`0014-qwen4-cuda-vision-tower.patch`](0014-qwen4-cuda-vision-tower.patch) | Qwen4 CUDA Vision tower bridge (`model.visual.*`), per-image `capPatches`, and host-backed slots (`0.95 GiB` GPU0) | `3` | `+281 / -5` |
| [`0015-qwen4-lanes-admission-and-native-host.patch`](0015-qwen4-lanes-admission-and-native-host.patch) | Lanes adapter (batched sampling), rank-isolated kv_pool reclaim, admission control, and native HTTP host | `3` | `+543 / -50` |
| [`0016-server-vision-48-image-limits.patch`](0016-server-vision-48-image-limits.patch) | Route-scoped `192 MiB` chat/vision HTTP body cap (`32 MiB` default preserved) and `128 MiB` encoded image-bytes cap | `5` | `+34 / -9` |

## Manual Apply

```bash
git clone https://github.com/ashhart/TensorFold
cd TensorFold && git checkout d0a52a25
for p in /path/to/Qwen4-35B-A3B-EXL3-SM86/patches/[0-9][0-9][0-9][0-9]-*.patch; do
  git apply "$p"
done
```

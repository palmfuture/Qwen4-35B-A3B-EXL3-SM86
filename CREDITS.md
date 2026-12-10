# Credits & Third-Party Licenses

`Qwen4-35B-A3B-EXL3-SM86` is an unofficial community serving recipe and engine patch. It is not affiliated with Qwen / Alibaba, TensorFold, turboderp / ExLlamaV3, MiaAI-Lab, or NVIDIA.

This project stands on the shoulders of the upstream open-source work listed below. Verbatim upstream notices are preserved in [`NOTICE`](NOTICE) and [`THIRD_PARTY_NOTICES/`](THIRD_PARTY_NOTICES/). Please respect each project's license and attribution terms when using or redistributing builds.

## Upstream Projects & Licenses

| Project / Author | Source & Reference | License | Role in This Recipe |
|---|---|---|---|
| **[TensorFold](https://github.com/ashhart/TensorFold)** (`ashhart` & contributors) | Commit [`d0a52a25`](https://github.com/ashhart/TensorFold/commit/d0a52a25) | Apache-2.0 *(pre-0.6.0 code keeps MIT notice)* | Native Zig/CUDA inference engine patched by `patches/` (`0001`–`0016`). Verbatim upstream `NOTICE` and MIT notice preserved in [`THIRD_PARTY_NOTICES/`](THIRD_PARTY_NOTICES/). |
| **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (Qwen Team, Alibaba Group) | Commits [`c93e56b88723`](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/c93e56b88723) / [`e45bb9529f2e`](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d) (2026-12-07 MTP update) | Apache-2.0 | Base multimodal MoE + PLE + MTP model weights and native `tiktoken.model` tokenizer from which the EXL3 checkpoints are derived. *Not redistributed; download separately.* |
| **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** (`turboderp` & contributors) | `v1.7.1`, commit [`e79f70a`](https://github.com/turboderp-org/exllamav3/commit/e79f70a3e674ccaa18d4e883f892cebf32ab2fa8) | MIT *(see [`ExLlamaV3-MIT.txt`](THIRD_PARTY_NOTICES/ExLlamaV3-MIT.txt))* | EXL3 trellis quantization format (`mul1` codebook, LDLQ) and conversion tool. This repository bundles no ExLlamaV3 source file and its patch additions copy no ExLlamaV3 code; however, upstream TensorFold files modified by patches `0003` and `0010` (`exl3_*.cu`, `exl3_*.cuh`, `exl3*.zig`) are marked upstream as ported from or written after ExLlamaV3 (`Copyright (c) 2025 Turboderp`). |
| **[QTIP](https://arxiv.org/abs/2406.11235)** (Albert Tseng et al., 2024) | `arXiv:2406.11235` | Academic paper | Incoherence processing + tail-biting Viterbi trellis quantization method underlying EXL3. |
| **[MiaAI-Lab](https://github.com/MiaAI-Lab)** | Community recipes & upstream TensorFold contributions | MIT / Apache-2.0 *(upstream files; see [`MiaAI-Lab-MIT.txt`](THIRD_PARTY_NOTICES/MiaAI-Lab-MIT.txt))* | **Inspiration only** for the `start.sh` / `stop.sh` / `scripts/config.sh` / `patches/` layout; this repository's patch additions copy no MiaAI-Lab code. Upstream TensorFold files modified by patch `0003` (`exl3_prompt.cuh`, `exl3_prompt.zig`) include code adapted from MiaAI-Lab recipes (MIT and, for some files, Apache-2.0 with its own NOTICE); see TensorFold's `THIRD_PARTY_NOTICES.md` at `d0a52a25`. |
| **[Zig](https://ziglang.org)** (Zig Software Foundation & contributors) | `zig 0.17.0` | MIT | Build system and host language for `tensorfold-native`. *Not redistributed; install separately.* |
| **[xgrammar](https://github.com/mlc-ai/xgrammar)** (MLC-AI team) | Linked by TensorFold | Apache-2.0 | Structured-output / JSON schema grammar engine used by TensorFold. *Not redistributed; install separately.* |
| **NVIDIA CUDA Toolkit & cuBLASLt** | NVIDIA Developer | NVIDIA CUDA EULA | GPU compiler (`nvcc`), runtime, and GEMM library. *Not redistributed; install separately.* |
| **NVIDIA NCCL** | [NVIDIA/nccl](https://github.com/NVIDIA/nccl) | BSD-3-Clause | Multi-GPU collective communications library. *Not redistributed; install separately.* |
| **[NVIDIA open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules)** & **`aikitoria` P2P patch** | Open kernel driver + community P2P patch | MIT / GPLv2 (dual) | Optional host kernel driver for PCIe P2P on consumer Ampere (`sm_86`) GPUs. *Not redistributed; install separately.* |

### NVIDIA EULA Notice (`P2P_LIB` / `libcuda.so.1`)

This repository does **not** patch, bundle, or redistribute `libcuda.so.1` or any NVIDIA proprietary binary. The optional `P2P_LIB` environment hook in `start.sh` / `scripts/config.sh` simply prepends a user-supplied host library directory when present and is not required to run the server. Note that modifying NVIDIA's proprietary `libcuda.so.1` may conflict with the NVIDIA CUDA EULA; any host-level driver or library modification is outside the scope of this repository and performed solely at the user's discretion.

## Original Work in This Repository

All original scripts (`start.sh`, `stop.sh`, `scripts/build.sh`, `scripts/config.sh`), benchmark/verification tools (`bench/`), documentation, and the `sm_86` multi-GPU engine additions in `patches/` (`0001`–`0016`) are authored by **palmfuture** (2026) and released under the [Apache License, Version 2.0](LICENSE).

## Citations

If you use this recipe, patch series, or EXL3 checkpoints in your project, benchmark, or derivative build, please credit both this repository and the upstream authors:

```bibtex
@software{palmfuture2026qwen4exl3sm86,
    title   = {{Qwen4-35B-A3B-EXL3-SM86}: Multi-GPU EXL3 Serving Recipe and CUDA Patches for Consumer Ampere GPUs},
    author  = {palmfuture},
    month   = {December},
    year    = {2026},
    version = {v1.0},
    url     = {https://github.com/palmfuture/Qwen4-35B-A3B-EXL3-SM86}
}

@misc{qwen4-35ba3b,
    title  = {{Qwen4-35B-A3B}},
    author = {{Qwen Team}},
    month  = {December},
    year   = {2026},
    url    = {https://huggingface.co/Qwen/Qwen4-35B-A3B}
}

@article{tseng2024qtip,
    title   = {{QTIP}: Quantization with Trellises and Incoherence Processing},
    author  = {Tseng, Albert and Sun, Qingyao and Hou, David and De Sa, Christopher},
    journal = {arXiv preprint arXiv:2406.11235},
    year    = {2024}
}
```

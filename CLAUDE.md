# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Purpose

titanlet is a purpose-built inference engine to run **Mistral 5 Nano** (NemoChonk-Nano-95B-A7B, 95.2B params, 6.7B active, MoE with 512 routed experts per layer) on one machine: **Apple M4 Pro, 24 GB unified memory, macOS**. The experts do not fit in memory, so they are paged from the SSD with a dedicated expert cache.

Inspiration: [ssilvestri15/paddock](https://github.com/ssilvestri15/paddock) (same idea on Windows/CUDA, 8 GB VRAM + 32 GB RAM). Its README and `analisi-motore-qwen4.md` document the techniques: expert LRU cache, read-ahead of next-layer experts, skipping the lowest-weighted missing experts, layer-by-layer prefill with batched cold-expert reads.

## Decisions so far

- **Baseline first**: every engine change is measured against llama.cpp running the same model on this machine (tok/s decode, tok/s prefill, RSS, SSD read volume). The project only has value if it clearly beats that baseline. Baseline notes and scripts live in `bench/`.
- **Mistral 5 Flash (422B-A24B) is out of scope**: too large to page usefully on 24 GB.
- **Rattle (anthropics/rattle) is not usable here**: it targets x86-64 Linux only and is an unmaintained research preview. Revisit only if it gains an arm64/macOS target.
- Engine language is not settled yet (leaning Rust + Metal shaders). Do not scaffold the engine before the baseline is recorded.

## Model files

- Official GGUFs: `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`. `UD-Q4_K_XL` (53.4 GB, 2 shards) keeps the original MXFP4 experts and stores the rest in Q8_0; `UD-IQ2_XXS` (26.8 GB) is the smallest.
- llama.cpp supports the model from build b13445 (commit 80ca635) onward.
- Model weights never go in the repo.

## Memory budget

macOS and other apps take roughly 6-8 GB, so the engine should stay around 14 GB resident: trunk weights, KV cache and the expert cache share one unified pool (no VRAM/RAM split as in paddock).

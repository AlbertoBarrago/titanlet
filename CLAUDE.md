# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Purpose

titanlet is a purpose-built inference engine to run **Mistral 5 Nano** (NemoChonk-Nano-95B-A7B, 95.2B params, 6.7B active, MoE with 512 routed experts per layer) on one machine: **Apple M4 Pro, 24 GB unified memory, macOS**. The experts do not fit in memory, so they are paged from the SSD with a dedicated expert cache.

Inspiration: [ssilvestri15/paddock](https://github.com/ssilvestri15/paddock) (same idea on Windows/CUDA, 8 GB VRAM + 32 GB RAM). Its README and `analisi-motore-qwen4.md` document the techniques: expert LRU cache, read-ahead of next-layer experts, skipping the lowest-weighted missing experts, layer-by-layer prefill with batched cold-expert reads.

## Status: paused (2026-12-23)

Phase 1 (baseline, traces, cache simulation) is done, the engine has not been started. On this machine the go/no-go criterion (3 times llama.cpp in decode) is not met: llama.cpp with its own expert cache does about 6 tok/s, titanlet is simulated at 10-17 tok/s. Numbers and limits are in `bench/BASELINE.md`.

The project resumes when a more powerful machine is available. The bottleneck here is RAM: 8 GB of cache hold 17% of the experts. On the new machine, before writing any engine code:

1. Rerun `bench/run-baseline.sh` and measure the SSD bandwidth. The recorded numbers are only valid for the M4 Pro with 24 GB.
2. Rerun `bench/sim_cache.py` with the new cache size, bandwidth and compute time. The expert trace depends on the model, not on the machine, but it is not in git: record it again if `bench/results/trace.txt` is gone.
3. If all the experts fit in memory, paging has no purpose: use llama.cpp as it is.

Options left open: profile the roughly 65 ms per token that llama.cpp loses around cache misses, and try smaller (2-bit) experts, whose quality cost is not measured.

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

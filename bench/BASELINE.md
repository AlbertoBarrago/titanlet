# Baseline: Mistral 5 Nano on llama.cpp (2026-12-23)

Apple M4 Pro, 24 GB, macOS 27.2, on AC power with the usual apps open (7-11 GB already in swap).
llama.cpp `a1798ca` (b13598), `UD-Q4_K_XL` GGUF, trunk on Metal, experts in the mmap'd file, 8 threads, 2048 context.

## Results

Real prompts from `bench/prompts`, sampled with the settings in the GGUF metadata (temperature 1, min-p 0.005), fixed seed.
The generated text is the same in the four cache runs, but can diverge between mmap, cache and traced runs.
Cache rows: 128 tokens decoded, two runs, shown as run 1 / run 2. mmap row: 64 tokens, one run.

| Configuration | Prompt | Prefill tok/s | Decode tok/s | SSD read MB/token |
|---|---|---:|---:|---:|
| mmap, no cache | chat (582 tok) | 6.4 | 2.0 | 309 |
| | codice (60 tok) | 1.7 | 1.8 | 372 |
| | matematica (59 tok) | 1.9 | 1.8 | 371 |
| expert cache 6 GiB | chat | 47.3 / 48.2 | 6.2 / 6.2 | 281 / 282 |
| | codice | 14.6 / 12.5 | 5.8 / 5.7 | 312 / 312 |
| | matematica | 15.3 / 12.7 | 6.1 / 5.3 | 300 / 300 |
| expert cache 8 GiB | chat | 42.1 / 39.4 | 6.4 / 6.6 | 237 / 237 |
| | codice | 12.0 / 14.0 | 5.1 / 6.1 | 262 / 262 |
| | matematica | 15.1 / 13.3 | 6.5 / 5.8 | 245 / 245 |

**The number to beat is about 6 tok/s in decode** (mean 6.1 with 8 GiB, 5.9 with 6 GiB: within the noise),
not the 2 tok/s of plain mmap. Peak footprint: 7.7 GB with the 6 GiB cache, 9.8 GB with 8 GiB. It leaves out the
mmap'd weights, trunk included.

Other measurements:

- SSD, uncached random reads of 1.67 MB (half an expert): 3.1 GB/s with 1 thread, 4.7 GB/s from 2 threads on.
- Decode with every expert already cached (same token fed again, 1-8 MB/token read): 18.5-20.5 tok/s, so about
  50 ms of compute per token in llama.cpp.

## Running llama.cpp safely on 24 GB

- `--repack 0` is mandatory with the experts on the CPU. By default they are copied to anonymous memory: swap went
  from 1.4 to 26.9 GB.
- `LLAMA_MOE_CACHE_WARMUP=0`: the initial fill of the expert cache takes twice its size for a few seconds.
- `--moe-cache-cpu-share 0.5` was slower in a quick check (2.8 against 4.6 tok/s, one prompt, 48 tokens).

`run-baseline.sh` sets the first two and kills the run if swap grows by more than 2 GB.

## Cache simulation

`sim_cache.py` on a trace of 256 decoded tokens per prompt, 8 GB of cache, 4.7 GB/s. Sanity check on
the traced run itself (6 GiB, 256 tokens): LRU predicts 261 / 279 / 283 MB/token for chat / codice / matematica,
llama.cpp read 251 / 284 / 271.

| Policy | Misses/token | Read time | tok/s, compute 50 ms | tok/s, compute 30 ms |
|---|---:|---:|---:|---:|
| LRU | 67.8 | 48 ms | 10.2 | 12.8 |
| LRU, missing experts of rank 8-10 skipped | 39.7 | 28 ms | 12.8 | 17.2 |
| LRU, perfect read-ahead (upper bound) | 67.8 | hidden | 20.0 | 20.7 |

- Decayed LFU is no better than LRU. The optimal eviction would need 31.7 misses/token.
- Skipping drops 5% of the routed weight. Its effect on quality has not been measured.
- 30 ms of compute is a target for a dedicated engine, not a measurement.
- Limits: three prompts, 256 tokens each, cache empty at the start of every prompt.

## Go/no-go

The plan asked for 3 times llama.cpp in decode, now about 18 tok/s. LRU alone gives 1.7-2.1 times, with skipping
2.1-2.8 times. Only near-perfect read-ahead reaches the target. **The criterion is not met** at this expert size.

llama.cpp spends about 164 ms per token, against the 98 ms of its own compute plus the reads at full SSD speed: about
65 ms are lost around the misses.

## Reproduce

```sh
bench/trace/build.sh
bench/run-baseline.sh cache-8g --cache-mib 8192
bench/run-baseline.sh mmap -n 64
bench/run-baseline.sh trace -n 256 --cache-mib 6144 --trace bench/results/trace.txt
bench/sim_cache.py bench/results/trace.txt --gb 8 --skip 10,7 --compute-ms 50
```

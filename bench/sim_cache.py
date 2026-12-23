#!/usr/bin/env python3
"""Replays an expert trace (nano-trace --trace) against several expert cache policies.

For each prompt the cache starts empty, the prefill warms it up and only the decode misses count.
Two speeds are derived from the misses, both with the measured SSD bandwidth:
  serial   the token waits for its reads, then computes
  overlap  perfect read-ahead: reads fully hidden behind the compute, an upper bound

Usage: bench/sim_cache.py trace.txt [--gb 6,8,9,10] [--skip 10,7] [--compute-ms 40] [--ssd-gbs 4.7]
"""
import argparse
import heapq
import math
from collections import OrderedDict, defaultdict

EXPERT_BYTES = 2 * 1_671_168  # up + down projection of one expert, MXFP4
N_USED = 10


class Lru:
    def __init__(self, slots):
        self.slots, self.held = slots, OrderedDict()

    def note(self, key):
        """Records a request, whether or not the expert is then read."""
        if key in self.held:
            self.held.move_to_end(key)

    def insert(self, key):
        if len(self.held) >= self.slots:
            self.held.popitem(last=False)
        self.held[key] = None


class DecayedLfu:
    """Evicts the lowest use count, halved every `half_life` requests. Counts outlive eviction."""

    def __init__(self, slots, half_life=280 * 64):
        self.slots, self.held = slots, set()
        self.rate = math.log(2) / half_life
        self.time = 0
        # log of sum(exp(rate * request time)): decays all counts at once, so the order never changes with time
        self.score = {}
        self.heap = []

    def note(self, key):
        self.time += 1
        t = self.time * self.rate
        old = self.score.get(key)
        self.score[key] = t if old is None else t + math.log1p(math.exp(old - t))
        if key in self.held:
            heapq.heappush(self.heap, (self.score[key], key))

    def insert(self, key):
        while len(self.held) >= self.slots:
            score, victim = heapq.heappop(self.heap)
            if victim in self.held and score == self.score[victim]:
                self.held.remove(victim)
        self.held.add(key)
        heapq.heappush(self.heap, (self.score[key], key))


def load(path):
    """prompt -> list of (phase, [(expert key, weight), ...] by decreasing weight), in execution order."""
    rows = defaultdict(list)
    with open(path) as lines:
        for line in lines:
            prompt, phase, position, layer, *picks = line.split()
            experts = []
            for pick in picks:
                expert, weight = pick.split(":")
                experts.append(((int(layer), int(expert)), float(weight)))
            if len(experts) != N_USED:
                raise ValueError(f"expected {N_USED} experts: {line!r}")
            experts.sort(key=lambda e: -e[1])
            rows[prompt].append((phase, int(position), int(layer), experts))
    # the prefill trace is ordered by layer within a ubatch: replay it token by token, as the decode
    return {p: [(r[0], r[3]) for r in sorted(rs, key=lambda r: (r[1], r[2]))] for p, rs in rows.items()}


def replay(requests, cache, keep):
    """Missing experts from weight rank `keep` on are skipped. Returns decode misses and dropped weight share."""
    misses = 0
    dropped = total = 0.0
    for phase, experts in requests:
        decode = phase == "D"
        for rank, (key, weight) in enumerate(experts):
            cache.note(key)
            if decode:
                total += weight
            if key in cache.held:
                continue
            if decode and rank >= keep:
                dropped += weight
                continue
            misses += decode
            cache.insert(key)
    return misses, dropped / total


def belady(requests, slots):
    """Decode misses with farthest-next-use eviction, which is optimal for prefill and decode misses together."""
    stream = [(phase, key) for phase, experts in requests for key, _ in experts]
    following, last = [0] * len(stream), {}
    for i in range(len(stream) - 1, -1, -1):
        following[i] = last.get(stream[i][1], len(stream))
        last[stream[i][1]] = i
    held, heap, misses = {}, [], 0
    for i, (phase, key) in enumerate(stream):
        if key not in held:
            misses += phase == "D"
            while len(held) >= slots:
                farthest, victim = heapq.heappop(heap)
                if held.get(victim) == -farthest:
                    del held[victim]
        held[key] = following[i]
        heapq.heappush(heap, (-following[i], key))
    return misses


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace")
    parser.add_argument("--gb", default="6,8,9,10")
    parser.add_argument("--skip", default="10,7", help="first weight rank skipped when missing (10 = never)")
    parser.add_argument("--compute-ms", type=float, default=40, help="assumed compute time per token, not measured")
    parser.add_argument("--ssd-gbs", type=float, default=4.7)
    args = parser.parse_args()

    traces = load(args.trace)
    tokens = {p: sum(phase == "D" for phase, _ in r) / len({e[0][0][0] for _, e in r}) for p, r in traces.items()}
    if not all(tokens.values()):
        parser.error("incomplete trace: some prompts have no decode tokens")
    n_tokens = sum(tokens.values())
    print("decode tokens: " + ", ".join(f"{p} {n:.0f}" for p, n in tokens.items()) + "\n")
    print("| cache GB | policy | skip from | misses/tok | hit rate | dropped weight | serial tok/s | overlap tok/s |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|")

    def row(gb, policy, keep, results):
        misses = sum(m for m, _ in results) / n_tokens
        dropped = sum(d * n for (_, d), n in zip(results, tokens.values())) / n_tokens
        requests = N_USED * len({e[0][0][0] for r in traces.values() for _, e in r})
        io = misses * EXPERT_BYTES / (args.ssd_gbs * 1e9)
        compute = args.compute_ms / 1e3
        print(f"| {gb:g} | {policy} | {keep if keep < N_USED else '-'} | {misses:.1f} | {1 - misses / requests:.1%} "
              f"| {dropped:.1%} | {1 / (io + compute):.1f} | {1 / max(io, compute):.1f} |")

    for gb in map(float, args.gb.split(",")):
        slots = int(gb * 1e9 / EXPERT_BYTES)
        for keep in map(int, args.skip.split(",")):
            for name, policy in (("LRU", Lru), ("LFU decay", DecayedLfu)):
                row(gb, name, keep, [replay(r, policy(slots), keep) for r in traces.values()])
        row(gb, "optimal", N_USED, [(belady(r, slots), 0.0) for r in traces.values()])


if __name__ == "__main__":
    main()

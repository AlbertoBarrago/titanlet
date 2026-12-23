#!/usr/bin/env bash
# Baseline: llama.cpp running Mistral 5 Nano on this machine, on the real prompts in bench/prompts.
# llama-bench is not used: it feeds random tokens, so the experts it asks for are not realistic.
# Speed, SSD reads and footprint come from nano-trace and cover its process only.
#
# A watchdog kills the run if swap grows by more than MAX_SWAP_MB or after MAX_SECONDS:
# a bad memory configuration would otherwise take the whole machine down.
#
# Usage: bench/run-baseline.sh <label> [nano-trace args...]
#   e.g. bench/run-baseline.sh mmap
#        bench/run-baseline.sh cache-6g --cache-mib 6144
#        PROMPTS=codice bench/run-baseline.sh quick -n 48
#        bench/run-baseline.sh trace -n 256 --trace bench/results/trace.txt
set -euo pipefail
export LC_ALL=C
# llama.cpp fills its expert cache at start through a second copy: twice the memory for a few seconds, enough to swap
export LLAMA_MOE_CACHE_WARMUP="${LLAMA_MOE_CACHE_WARMUP:-0}"

here="$(cd "$(dirname "$0")" && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$HOME/Projects/llama.cpp}"
MODEL="${MODEL:-$HOME/models/nano-q4kxl/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf}"
PROMPTS="${PROMPTS:-chat codice matematica}"
MAX_SWAP_MB="${MAX_SWAP_MB:-2048}"
MAX_SECONDS="${MAX_SECONDS:-540}"

label="${1:?usage: $0 <label> [nano-trace args...]}"
shift

mkdir -p "$here/results"
out="$here/results/$(date +%Y%m%d-%H%M%S)-$label"

swap_mb() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9]+).*/\1/'; }

prompts=()
for name in $PROMPTS; do prompts+=(-f "$here/prompts/$name.txt"); done

swap_start="$(swap_mb)"
swap_peak="$swap_start"
"$here/trace/nano-trace" -m "$MODEL" "${prompts[@]}" "$@" > "$out.md" 2> "$out.log" &
pid=$!
trap 'kill -9 "$pid" 2>/dev/null || true' EXIT
SECONDS=0
stopped=""
while kill -0 "$pid" 2>/dev/null; do
  swap="$(swap_mb)"
  if (( swap > swap_peak )); then swap_peak="$swap"; fi
  if (( swap - swap_start > MAX_SWAP_MB )); then stopped="swap grew by $((swap - swap_start)) MB"; fi
  if (( SECONDS > MAX_SECONDS )); then stopped="time limit of $MAX_SECONDS s"; fi
  if [[ -n "$stopped" ]]; then kill -9 "$pid"; break; fi
  sleep 1
done
status=0
wait "$pid" 2>/dev/null || status=$?
trap - EXIT

{
  echo
  echo "- llama.cpp: $(git -C "$LLAMA_DIR" log -1 --format=%h)"
  echo "- args: $*"
  echo "- wall time: $SECONDS s, swap: $swap_start MB at start, $swap_peak MB at peak"
  if [[ -n "$stopped" ]]; then echo "- STOPPED by the watchdog: $stopped"; fi
} >> "$out.md"

cat "$out.md"
if (( status != 0 )); then
  echo "nano-trace failed (exit $status), see $out.log" >&2
  exit "$status"
fi

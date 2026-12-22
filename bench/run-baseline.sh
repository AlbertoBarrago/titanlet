#!/usr/bin/env bash
# Baseline: llama.cpp running Mistral 5 Nano on this machine.
# Records decode/prefill speed (llama-bench), peak RSS (/usr/bin/time -l)
# and bytes read from the internal SSD (iostat delta on disk0).
#
# Usage: bench/run-baseline.sh <label> [extra llama-bench args...]
#   e.g. bench/run-baseline.sh metal-mmap
#        bench/run-baseline.sh cpu-experts -ot 'exps=CPU'
set -euo pipefail

LLAMA_BIN="${LLAMA_BIN:-$HOME/Projects/llama.cpp/build/bin}"
MODEL="${MODEL:-$HOME/models/nano-q4kxl/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf}"
OUT_DIR="$(cd "$(dirname "$0")" && pwd)/results"

label="${1:?usage: $0 <label> [llama-bench args...]}"
shift

mkdir -p "$OUT_DIR"
stamp="$(date +%Y%m%d-%H%M%S)"
out="$OUT_DIR/$stamp-$label"

# Cumulative MB read on disk0 since boot (iostat -I: totals, column 3 = MB).
disk_mb() { iostat -Id disk0 | awk 'NR==3 {print $3}'; }

before="$(disk_mb)"
/usr/bin/time -l "$LLAMA_BIN/llama-bench" -m "$MODEL" \
  -p 512 -n 128 -fa 1 -r 2 -o md "$@" \
  > "$out.md" 2> "$out.log"
after="$(disk_mb)"

{
  echo
  echo "- llama.cpp: $(git -C "$LLAMA_BIN/../.." log -1 --format=%h)"
  echo "- args: $*"
  echo "- peak RSS: $(awk '/maximum resident set size/ {printf "%.1f GB", $1/1e9}' "$out.log")"
  echo "- SSD read: $(echo "$after - $before" | bc) MB"
} >> "$out.md"

cat "$out.md"

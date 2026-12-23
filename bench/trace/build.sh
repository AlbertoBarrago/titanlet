#!/usr/bin/env bash
# Builds nano-trace against an existing llama.cpp build tree.
set -euo pipefail

LLAMA_DIR="${LLAMA_DIR:-$HOME/Projects/llama.cpp}"
here="$(cd "$(dirname "$0")" && pwd)"

clang++ -std=c++17 -O2 -Wall -Wextra \
  -I "$LLAMA_DIR/include" -I "$LLAMA_DIR/ggml/include" \
  "$here/nano-trace.cpp" -o "$here/nano-trace" \
  -L "$LLAMA_DIR/build/bin" -lllama -lggml -lggml-base -lggml-cpu \
  -Wl,-rpath,"$LLAMA_DIR/build/bin"

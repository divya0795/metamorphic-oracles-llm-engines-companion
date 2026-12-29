#!/usr/bin/env bash
# Build libllama (Metal and CPU-only) at a historical llama.cpp SHA and link mr_greedy.
#   build_legacy.sh <llama.cpp worktree at the SHA>
set -euo pipefail
T=$1; HERE="$(cd "$(dirname "$0")" && pwd)"
# The CPU variant also turns BLAS off: with Accelerate on, ggml hands every prefill matmul with
# >= 32 rows to BLAS (dequantized to f32), so the quantized CPU kernels (e.g. the I8MM path of
# B5) would run only for decode steps.
for v in metal cpu; do
  M=ON; B=ON; [ $v = cpu ] && { M=OFF; B=OFF; }
  cmake -S "$T" -B "$T/build-$v" -DLLAMA_CURL=OFF -DGGML_METAL=$M -DGGML_BLAS=$B -DCMAKE_BUILD_TYPE=Release \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DBUILD_SHARED_LIBS=ON >/dev/null
  cmake --build "$T/build-$v" -j 6 --target llama >/dev/null
  LIBS=$(find "$T/build-$v" -name 'libllama.dylib' -o -name 'libggml*.dylib' | xargs -n1 dirname | sort -u)
  L=(); R=(); for d in $LIBS; do L+=(-L"$d"); R+=(-Wl,-rpath,"$d"); done
  clang++ -std=c++17 -O2 "$HERE/mr_greedy.cpp" -I"$T/include" -I"$T/ggml/include" "${L[@]}" "${R[@]}" \
          -lllama -lggml -o "$T/build-$v/mr_greedy"
  echo "built $T/build-$v/mr_greedy"
done

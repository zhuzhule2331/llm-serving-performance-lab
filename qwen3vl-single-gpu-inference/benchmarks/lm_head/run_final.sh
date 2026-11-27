#!/usr/bin/env bash
# Sanitized run wrapper (new packaging): set INT8_ARTIFACT and optional BF16_SHARD.
set -euo pipefail
: "${INT8_ARTIFACT:?set INT8_ARTIFACT to the authorized lm_head INT8 safetensors file}"
: "${OUT_DIR:?set OUT_DIR to a local output directory}"
: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES
ARGS=(--artifact "$INT8_ARTIFACT" --out "$OUT_DIR")
if [[ -n "${QWEN_LM_HEAD_SHARD:-}" ]]; then ARGS+=(--bf16-shard "$QWEN_LM_HEAD_SHARD"); fi
if [[ -n "${HIDDEN_ARTIFACT:-}" && -f "${HIDDEN_ARTIFACT}" ]]; then ARGS+=(--hidden "$HIDDEN_ARTIFACT"); fi
python3 "$(dirname "$0")/final_bench.py" "${ARGS[@]}" | tee "$OUT_DIR/final_bench_console.log"

#!/usr/bin/env bash
set -euo pipefail

CORAL_PYTHON="${CORAL_PYTHON:-.venv/bin/python}"
CORAL_TUTORIAL="${CORAL_TUTORIAL:-$HOME/private/kaishaoshao.github.io/docs/codex/triton-coral/examples}"
CORAL_FILECHECK="${CORAL_FILECHECK:-$HOME/work/coral/coralnpu-compiler/out/llvm-zvt/install/bin/FileCheck}"
CORAL_TEST_OUT="${CORAL_TEST_OUT:-/tmp/coral-ch03-out}"
export TRITON_BACKENDS_IN_TREE=1

TRITON_ALWAYS_COMPILE=1 "$CORAL_PYTHON" third_party/coral/unittest/L03/mask-grid.py

"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" --stage S2 \
  --case S2.grid.2d --case S2.grid.3d --case S2.constexpr.0 --case S2.constexpr.1 \
  --output "$CORAL_TEST_OUT/s2/ttir"
"$CORAL_FILECHECK" "$CORAL_TUTORIAL/ir_checks.txt" --check-prefix=GRID3D \
  --input-file="$CORAL_TEST_OUT/s2/ttir/S2.grid.3d.0.ttir"

# 接通协议 2 设备适配器后再打开完整 G2 累计门禁：
if [[ -n "${CORAL_ADAPTER:-}" ]]; then
  "$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" \
    --stage S2 --cumulative --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/s2/g2"
fi

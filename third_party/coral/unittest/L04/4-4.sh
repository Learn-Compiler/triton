#!/usr/bin/env bash
set -euo pipefail
TRITON_DEFAULT_BACKEND=coral TRITON_BACKENDS_IN_TREE=1 \
  .venv/bin/python3 -B "$(dirname "$0")/test_jit_rtl.py"

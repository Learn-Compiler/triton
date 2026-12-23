#!/usr/bin/env bash
set -euo pipefail
.venv/bin/python3 -B "$(dirname "$0")/test_ch04_2_3_cache_abi.py"

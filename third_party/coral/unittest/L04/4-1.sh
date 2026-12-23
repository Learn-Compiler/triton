#!/usr/bin/env bash
set -euo pipefail
.venv/bin/python3 "$(dirname "$0")/test_driver_dispatch_host.py"

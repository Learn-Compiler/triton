#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.."
sdk_bin="${LLVM_SYSPATH:-../coralnpu-compiler/out/llvm-zvt/install}/bin"

# 1. 先回归 2.1 ~ 2.3，确认旧标量用例完全兼容
bash third_party/coral/unittest/L02/2-1.sh > /dev/null
bash third_party/coral/unittest/L02/2-2.sh > /dev/null
bash third_party/coral/unittest/L02/2-3.sh > /dev/null
echo "PASS: 2.1 ~ 2.3 regression OK"

# 2. 运行 2.4 全标量语法测试
TRITON_ALWAYS_COMPILE=1 .venv/bin/python third_party/coral/unittest/L02/scalar_full.py

# 3. 用 llc 核对 RV32F 硬件平方根指令 fsqrt.s
"$sdk_bin/llc" -mattr=+m,+f -target-abi=ilp32 -filetype=asm \
  /tmp/coral-ch02/scalar_hypot_f32.ll -o - | grep -w fsqrt.s
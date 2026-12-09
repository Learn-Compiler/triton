#!/usr/bin/env bash
set -euo pipefail

sdk="${LLVM_SYSPATH:-${CORAL_WORKSPACE:-$HOME/work/coral}/coralnpu-compiler/out/llvm-zvt/install}"

TRITON_ALWAYS_COMPILE=1 .venv/bin/python third_party/coral/unittest/L02/build_elf.py

# 确认 2.1~2.4 全部旧脚本在接入真实 make_elf() 后依然全部通过！
bash third_party/coral/unittest/L02/2-4.sh

# 1. 检查 ELF 头（ELF32 / RISC-V / EXEC / Entry=0x0）与 PT_LOAD 段地址权限
"$sdk/bin/llvm-readelf" -h -l /tmp/coral-ch02/add7.elf
# 2. 检查符号表（确认 _start 在 0x0，kernel_entry 与 scalar_add 均在 .text，无未定义符号）
"$sdk/bin/llvm-nm" -n /tmp/coral-ch02/add7.elf
# 3. 反汇编核对启动指令、fence rw,rw 与 addi 7
"$sdk/bin/llvm-objdump" -d /tmp/coral-ch02/add7.elf

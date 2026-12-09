import os
from pathlib import Path

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

import triton
import triton.language as tl 
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

# 两指针 *i32 -> entry->codegen.py 自动生成scalar_add(inr32_t *, int32_t *)入口
@triton.jit
def scalar_add(X, Y, DELTA: tl.constexpr):
  tl.store(Y, tl.load(X) + DELTA)

# 三参数多类型 + scf循环/分支 -> entry_codegen.py 自动生成 scalar_sum_positive(..., uint32_t)
@triton.jit(do_not_specialize=("N",))
def scalar_sum_positive(X, Y, N):
  acc = 0
  for i in range(0, N):
    v = tl.load(X + i)
    if v > 0:
      acc += v 
  tl.store(Y, acc)

target = GPUTarget("coral", "coral-rv32", 1)
out_dir = Path("/tmp/coral-ch02")
out_dir.mkdir(parents=True, exist_ok=True)

add_compiled = triton.compile(
    ASTSource(scalar_add, {"X": "*i32", "Y": "*i32"}, constexprs={"DELTA": 7}),
    target=target,
)
assert add_compiled.asm["elf"].startswith(b"\x7fELF"), "expected real ELF binary"
(out_dir / "add7.elf").write_bytes(add_compiled.asm["elf"])
print(f"PASS: wrote add7.elf ({len(add_compiled.asm['elf'])} bytes)")

sum_compiled = triton.compile(
    ASTSource(scalar_sum_positive, {"X": "*i32", "Y": "*i32", "N": "i32"}),
    target=target,
)
assert sum_compiled.asm["elf"].startswith(b"\x7fELF"), "expected real ELF binary"
(out_dir / "sum_positive.elf").write_bytes(sum_compiled.asm["elf"])
print(f"PASS: wrote sum_positive.elf ({len(sum_compiled.asm['elf'])} bytes)")
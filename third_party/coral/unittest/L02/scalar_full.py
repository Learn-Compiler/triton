import os
from pathlib import Path

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource



# 1. 带指针偏移与mask/other的FP32标量拷贝(验证 tt.adaptr + scf.if + arith.constant f32)
@triton.jit
def mask_offset_copy_f32(X, Y, idx, cond):
  val = tl.load(X + idx, mask=cond, other=0.0)
  tl.store(Y + idx, val, mask=cond)

# 2. 动态 for循环 + if分支 + 指针偏移(验证 scf.for / scf.if / ub.poison / arith.cmpi)
@triton.jit
def scalar_sum_positive(X, Y, N):
  acc = 0
  for i in range(0, N):
    v = tl.load(X + i)
    if v > 0:
      acc += v
  tl.store(Y, acc)

# 3. FP32标量算术 + 硬件sqrt(验证arith.mulf / arith.addf / math.sqrt -> fsqrt.s)
@triton.jit
def scalar_hypot_f32(X, Y, Out):
  a = tl.load(X)
  b = tl.load(Y)
  tl.store(Out, tl.sqrt(a * a + b * b))

target = GPUTarget("coral", "coral-rv32", 1)
out_dir = Path("/tmp/coral-ch02")
out_dir.mkdir(parents=True, exist_ok=True)

cases = [
  ("mask_offset_copy_f32", mask_offset_copy_f32,
    {"X": "*fp32", "Y": "*fp32", "idx": "i32", "cond": "i1"},
    ("getelementptr float", "phi float")
  ),
  ("scalar_sum_positive", scalar_sum_positive,
    {"X": "*i32", "Y": "*i32", "N": "i32"},
    ("icmp sgt i32", "phi i32")
  ),
  ("scalar_hypot_f32", scalar_hypot_f32,
   {"X": "*fp32", "Y":"*fp32", "Out": "*fp32"},
   ("fmul float", "llvm.sqrt.f32")
  ),
]

for name, fn, sig, expected_tokens in cases:
    compiled = triton.compile(ASTSource(fn, sig), target=target)
    llir = compiled.asm["llir"]
    (out_dir / f"{name}.ll").write_text(llir, encoding="utf-8")
    for token in expected_tokens:
        assert token in llir, f"{name} missing {token!r}\n{llir}"
    print(f"PASS: {name} LLVM IR verified")
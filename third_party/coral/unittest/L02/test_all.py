import os
import struct

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")
os.environ.setdefault("TRITON_DEFAULT_BACKEND", "coral")

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.backends.coral.rtl_transport import DTCM_IO_BASE as IO_BASE_ADDR, run_abi_v2_elf
from triton.compiler import ASTSource

target = GPUTarget("coral", "coral-rv32", 1)

@triton.jit
def scalar_copy(X, Y):
    tl.store(Y, tl.load(X))


@triton.jit
def scalar_add(X, Y, DELTA: tl.constexpr):
    tl.store(Y, tl.load(X) + DELTA)


@triton.jit
def mask_offset_copy_f32(X, Y, idx, cond):
    val = tl.load(X + idx, mask=cond, other=0.0)
    tl.store(Y + idx, val, mask=cond)


@triton.jit
def scalar_sum_positive(X, Y, N):
    acc = 0
    for i in range(0, N):
        v = tl.load(X + i)
        if v > 0:
            acc += v
    tl.store(Y, acc)


@triton.jit
def scalar_hypot_f32(X, Y, Out):
    a = tl.load(X)
    b = tl.load(Y)
    tl.store(Out, tl.sqrt(a * a + b * b))


def compile_elf(fn, signature, constexprs=None) -> bytes:
    src = ASTSource(fn, signature, constexprs=constexprs or {})
    return triton.compile(src, target=target).asm["elf"]


# 1. scalar_copy: -37 -> -37
elf_copy = compile_elf(scalar_copy, {"X": "*i32", "Y": "*i32"})
res = run_abi_v2_elf(
    elf_copy,
    bindings=[IO_BASE_ADDR, IO_BASE_ADDR + 4],
    io_payload=struct.pack("<ii", -37, 1),
    save_elf="/tmp/coral-ch02/scalar_copy_runnable.elf",  # 可直接用 coral-sim 或 coral-rtl-sim 手动复现
)
(y,) = res.read_struct(IO_BASE_ADDR + 4, "<i")
assert res.done == 1 and y == -37, (res.done, y)
print(f"PASS scalar_copy: y={y}, done={res.done}, insns={res.retired_instructions}, cycles={res.core_cycles}")

# 2. scalar_add(DELTA=7): 11 + 7 = 18 & 32-bit wrap-around 2147483645 + 7 = -2147483644
elf_add7 = compile_elf(scalar_add, {"X": "*i32", "Y": "*i32"}, {"DELTA": 7})
for x_in, expected in ((11, 18), (2147483645, -2147483644)):
    res = run_abi_v2_elf(
        elf_add7,
        bindings=[IO_BASE_ADDR, IO_BASE_ADDR + 4],
        io_payload=struct.pack("<ii", x_in, -999),
    )
    (y,) = res.read_struct(IO_BASE_ADDR + 4, "<i")
    assert res.done == 1 and y == expected, (x_in, res.done, y)
    print(f"PASS scalar_add7({x_in}): y={y}, done={res.done}, insns={res.retired_instructions}, cycles={res.core_cycles}")

# 3. mask_offset_copy_f32: cond=0 传空地址 0x0 绝不 fault；cond=1 精准写回 f_out[2]
elf_mask = compile_elf(
    mask_offset_copy_f32, {"X": "*fp32", "Y": "*fp32", "idx": "i32", "cond": "i1"}
)
res0 = run_abi_v2_elf(elf_mask, bindings=[0, 0], scalars=[100, 0])
assert res0.done == 1
print(f"PASS mask_offset_copy_f32(cond=0, NULL safe): done={res0.done}, insns={res0.retired_instructions}, cycles={res0.core_cycles}")

res1 = run_abi_v2_elf(
    elf_mask,
    bindings=[IO_BASE_ADDR, IO_BASE_ADDR + 12],
    scalars=[2, 1],
    io_payload=struct.pack("<3f3f", 1.5, 2.5, 3.5, -1.0, -1.0, -1.0),
)
out_f = res1.read_struct(IO_BASE_ADDR + 12, "<3f")
assert res1.done == 1 and out_f == (-1.0, -1.0, 3.5), (res1.done, out_f)
print(f"PASS mask_offset_copy_f32(cond=1): out={out_f}, done={res1.done}, insns={res1.retired_instructions}, cycles={res1.core_cycles}")

# 4. scalar_sum_positive: [-3, 4, -1, 9, 5] -> 18
elf_sum = compile_elf(scalar_sum_positive, {"X": "*i32", "Y": "*i32", "N": "i32"})
res = run_abi_v2_elf(
    elf_sum,
    bindings=[IO_BASE_ADDR, IO_BASE_ADDR + 20],
    scalars=[5],
    io_payload=struct.pack("<5ii", -3, 4, -1, 9, 5, -999),
)
(y,) = res.read_struct(IO_BASE_ADDR + 20, "<i")
assert res.done == 1 and y == 18, (res.done, y)
print(f"PASS scalar_sum_positive: y={y}, done={res.done}, insns={res.retired_instructions}, cycles={res.core_cycles}")

# 5. scalar_hypot_f32: sqrt(3^2 + 4^2) = 5.0 (真实 RTL RV32F fsqrt.s)
elf_hypot = compile_elf(scalar_hypot_f32, {"X": "*fp32", "Y": "*fp32", "Out": "*fp32"})
res = run_abi_v2_elf(
    elf_hypot,
    bindings=[IO_BASE_ADDR, IO_BASE_ADDR + 4, IO_BASE_ADDR + 8],
    io_payload=struct.pack("<3f", 3.0, 4.0, 0.0),
)
(h,) = res.read_struct(IO_BASE_ADDR + 8, "<f")
assert res.done == 1 and abs(h - 5.0) < 1e-6, (res.done, h)
print(f"PASS scalar_hypot_f32 (fsqrt.s): h={h}, done={res.done}, insns={res.retired_instructions}, cycles={res.core_cycles}")

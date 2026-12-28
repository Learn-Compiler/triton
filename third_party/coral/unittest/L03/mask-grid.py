from pathlib import Path
import os
import struct
from runpy import run_path

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")
os.environ.setdefault("TRITON_DEFAULT_BACKEND", "coral")

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.backends.coral.rtl_transport import DTCM_IO_BASE as IO_BASE_ADDR, run_abi_v2_elf
from triton.compiler import ASTSource

target = GPUTarget("coral", "coral-rv32", 1)


@triton.jit(do_not_specialize=("N",))
def masked_other(X, Y, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(Y + offs, tl.load(X + offs, mask=offs < N, other=7))


@triton.jit(do_not_specialize=("N",))
def vector_add(X, Y, Z, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offs < N
    x = tl.load(X + offs, mask=valid, other=0)
    y = tl.load(Y + offs, mask=valid, other=0)
    tl.store(Z + offs, x + y, mask=valid)


@triton.jit
def grid_ids_3d(Y):
    x, y, z = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    nx, ny, nz = tl.num_programs(0), tl.num_programs(1), tl.num_programs(2)
    tl.store(Y + x + nx * (y + ny * z), x + 10 * y + 100 * z + 1000 * nz)


def run_grid(elf: bytes, grid: tuple[int, int, int], bindings: list[int],
             scalars: list[int], io_buf: bytes) -> bytes:
    nx, ny, nz = grid
    state = io_buf
    for pz in range(nz):
        for py in range(ny):
            for px in range(nx):
                res = run_abi_v2_elf(
                    elf, bindings=bindings, scalars=scalars,
                    io_payload=state, program_id=(px, py, pz), num_programs=grid,
                )
                assert res.done == 1
                state = res.read_bytes(IO_BASE_ADDR, len(state))
    return state


# 1. Mask & other 防越界（含 N=0 非法高地址 0xFFFF0000 硬件 fault 检验）
elf_mask = triton.compile(
    ASTSource(masked_other, {"X": "*i32", "Y": "*i32", "N": "i32"}, constexprs={"BLOCK": 16}),
    target=target,
).asm["elf"]
res1 = run_abi_v2_elf(
    elf_mask, bindings=[IO_BASE_ADDR, IO_BASE_ADDR + 12], scalars=[3],
    io_payload=struct.pack("<3i17i", 11, -2, 35, *([-999] * 17)),
)
y1 = list(res1.read_struct(IO_BASE_ADDR + 12, "<17i"))
assert res1.done == 1 and y1[:16] == [11, -2, 35] + [7] * 13 and y1[16] == -999

res2 = run_abi_v2_elf(
    elf_mask, bindings=[0xFFFF0000, IO_BASE_ADDR], scalars=[0],
    io_payload=struct.pack("<17i", *([-999] * 17)),
)
y2 = list(res2.read_struct(IO_BASE_ADDR, "<17i"))
assert res2.done == 1 and y2[:16] == [7] * 16 and y2[16] == -999
print("PASS 1/4: masked_other tail + other=7 + unmapped 0xFFFF0000 safe on Coral RTL")

# 2. 1D 尾块 + 精确原地 + N=0 全假掩码
elf_vadd = triton.compile(
    ASTSource(vector_add, {"X": "*i32", "Y": "*i32", "Z": "*i32", "N": "i32"}, constexprs={"BLOCK": 16}),
    target=target,
).asm["elf"]
x_in = [i * 3 - 20 for i in range(37)]
y_in = [100 - i for i in range(37)]
x_addr, y_addr, z_addr = IO_BASE_ADDR, IO_BASE_ADDR + 37 * 4, IO_BASE_ADDR + 74 * 4
io_vadd = struct.pack("<37i37i40i", *x_in, *y_in, *([-7777] * 40))

after = run_grid(elf_vadd, (3, 1, 1), [x_addr, y_addr, z_addr], [37], io_vadd)
z_out = list(struct.unpack_from("<40i", after, z_addr - IO_BASE_ADDR))
assert z_out[:37] == [a + b for a, b in zip(x_in, y_in)] and z_out[37:] == [-7777] * 3

after_in = run_grid(elf_vadd, (3, 1, 1), [x_addr, y_addr, x_addr], [37], io_vadd)
assert list(struct.unpack_from("<37i", after_in, 0)) == [a + b for a, b in zip(x_in, y_in)]

after_zero = run_grid(elf_vadd, (1, 1, 1), [0xFFFF0000, 0xFFFF0000, IO_BASE_ADDR], [0], struct.pack("<i", -7777))
assert struct.unpack("<i", after_zero)[0] == -7777
print("PASS 2/4: vector_add 1D tail + exact in-place + N=0 guard on Coral RTL")

# 3. 3D Grid：核对 3.0 的 word 2..7 LLVM IR + 跑完 3x5x5 = 75 个逻辑 program
c3d = triton.compile(ASTSource(grid_ids_3d, {"Y": "*i32"}), target=target)
for word_off in (2, 3, 4, 5, 6, 7):
    assert f"i32 {word_off}" in c3d.asm["llir"], f"missing ctx word {word_off}"
after_3d = run_grid(c3d.asm["elf"], (3, 5, 5), [IO_BASE_ADDR], [], struct.pack("<75i", *([-1] * 75)))
out3d = list(struct.unpack("<75i", after_3d))
assert out3d[74] == 5442
for pz in range(5):
    for py in range(5):
        for px in range(3):
            assert out3d[px + 3 * (py + 5 * pz)] == px + 10 * py + 100 * pz + 5000
print("PASS 3/4: grid_ids_3d LLVM IR (words 2..7) + 75 logical programs on Coral RTL")

# 4. 编译期 BLOCK=2048 拒绝 + 启动期 L03/block_launch.py 负例校验
try:
    triton.compile(
        ASTSource(masked_other, {"X": "*i32", "Y": "*i32", "N": "i32"}, constexprs={"BLOCK": 2048}),
        target=target,
    )
    raise AssertionError("expected BlockLowering to reject BLOCK=2048")
except Exception:
    pass

validate = run_path(str(Path(__file__).resolve().with_name("block_launch.py")))["validate_vector_add_launch"]
bx, by, bz = (0x1000, 148), (0x2000, 148), (0x3000, 148)
assert validate(37, 16, bx, by, bx) == (3, 1, 1)
for bad_args, err in (
    ((37, 3, bx, by, bz), "NC_UNSUPPORTED_SHAPE"),
    ((37, 16, (0x1000, 144), by, bz), "NC_BUFFER_RANGE"),
    ((37, 16, bx, (0x2001, 148), bz), "NC_BUFFER_RANGE"),
    ((37, 16, bx, by, (0x1004, 148)), "NC_PARTIAL_ALIAS"),
):
    try:
        validate(*bad_args)
    except ValueError as e:
        assert str(e) == err
    else:
        raise AssertionError(f"accepted {bad_args}")
print("PASS 4/4: compile-time BLOCK=2048 rejection + launch-time bounds/alias preflight")
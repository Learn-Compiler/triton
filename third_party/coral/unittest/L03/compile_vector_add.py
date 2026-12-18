import os
import struct
from pathlib import Path

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")
os.environ.setdefault("TRITON_DEFAULT_BACKEND", "coral")

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.backends.coral.rtl_transport import DTCM_IO_BASE as IO_BASE_ADDR, run_abi_v2_elf
from triton.compiler import ASTSource


@triton.jit(do_not_specialize=("N",))
def vector_add(X, Y, Z, N, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < N
    x = tl.load(X + offsets, mask=valid, other=0)
    y = tl.load(Y + offsets, mask=valid, other=0)
    tl.store(Z + offsets, x + y, mask=valid)


# 1. 编译为静态 RV32 ELF 并核对 LLVM IR 关键结构
source = ASTSource(
    vector_add,
    {"X": "*i32", "Y": "*i32", "Z": "*i32", "N": "i32"},
    constexprs={"BLOCK": 16},
)
compiled = triton.compile(source, target=GPUTarget("coral", "coral-rv32", 1))
llir = compiled.asm["llir"]
elf = compiled.asm["elf"]

out_dir = Path("/tmp/coral-ch03")
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "vector_add.ll").write_text(llir, encoding="utf-8")
(out_dir / "vector_add.elf").write_bytes(elf)

# 确认 LLVM IR 中包含：读取 pid(offset 2)、循环 phi、以及条件分支保护的 load/store。
assert "getelementptr i32, ptr %4, i32 2" in llir
assert "icmp slt i32" in llir and "phi i32" in llir
assert elf.startswith(b"\x7fELF")

# 2. 单块真 RTL 实跑（N = 16, BLOCK = 16, grid = (1, 1, 1)）
xs_16 = [i * 3 - 10 for i in range(16)]
ys_16 = [100 + i for i in range(16)]
zs_init_16 = [-1] * 16
x_addr = IO_BASE_ADDR
y_addr = x_addr + 16 * 4
z_addr = y_addr + 16 * 4

res1 = run_abi_v2_elf(
    elf,
    bindings=[x_addr, y_addr, z_addr],
    scalars=[16],
    io_payload=struct.pack("<16i16i16i", *xs_16, *ys_16, *zs_init_16),
    program_id=(0, 0, 0),
    num_programs=(1, 1, 1),
    save_elf=out_dir / "vector_add_16_runnable.elf",
)
z_got_16 = list(res1.read_struct(z_addr, "<16i"))
z_exp_16 = [a + b for a, b in zip(xs_16, ys_16)]
assert res1.done == 1 and z_got_16 == z_exp_16, (res1.done, z_got_16, z_exp_16)
print(
    f"PASS vector_add(N=16, 1 program): Z[0..3]={z_got_16[:4]}, Z[12..15]={z_got_16[12:]}, "
    f"insns={res1.retired_instructions}, cycles={res1.core_cycles}"
)

# 3. 跨块 + 尾块哨兵真 RTL 实跑（N = 20, BLOCK = 16, grid = (2, 1, 1)）
n_tail = 20
guard = 4
xs_20 = [i + 1 for i in range(n_tail)]
ys_20 = [i * 10 for i in range(n_tail)]
zs_buf = [-9999] * (n_tail + guard)  # 末尾 4 个哨兵绝不能被越界写破坏！

x2_addr = IO_BASE_ADDR
y2_addr = x2_addr + n_tail * 4
z2_addr = y2_addr + n_tail * 4
dtcm_state = struct.pack(f"<{n_tail}i{n_tail}i{n_tail + guard}i", *xs_20, *ys_20, *zs_buf)

for pid_x in range(2):
    res = run_abi_v2_elf(
        elf,
        bindings=[x2_addr, y2_addr, z2_addr],
        scalars=[n_tail],
        io_payload=dtcm_state,
        program_id=(pid_x, 0, 0),
        num_programs=(2, 1, 1),
    )
    assert res.done == 1
    # 将本轮 core0 写回后的 DTCM 状态接力给下一个逻辑 program
    dtcm_state = res.read_bytes(IO_BASE_ADDR, len(dtcm_state))
    print(f"  program ({pid_x},0,0) finished: insns={res.retired_instructions}, cycles={res.core_cycles}")

z_got_20 = list(struct.unpack_from(f"<{n_tail + guard}i", dtcm_state, z2_addr - IO_BASE_ADDR))
z_exp_20 = [a + b for a, b in zip(xs_20, ys_20)] + [-9999] * guard
assert z_got_20 == z_exp_20, (z_got_20, z_exp_20)
print(f"PASS vector_add(N=20, 2 programs + 4 guards): Z[16..23]={z_got_20[16:]}")

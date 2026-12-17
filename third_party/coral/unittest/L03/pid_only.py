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

@triton.jit
def pid_only(Y):
  # 读取逻辑program_id(0)(偏移8字节)和num_programs(0)(偏移20字节)并写入Y
  tl.store(Y, tl.program_id(0) + tl.num_programs(0) * 100)

source = ASTSource(pid_only, {"Y": "*i32"})
compiled = triton.compile(source, target=GPUTarget("coral", "coral-rv32", 1))
llir = compiled.asm["llir"]
elf = compiled.asm["elf"]

# 检查LLVM IR签名与偏移读取
assert "define void @pid_only(ptr %0, ptr %1)" in llir 
for word in (2, 5):
  assert f"getelementptr i32, ptr %1, i32 {word}" in llir
assert elf.startswith(b"\x7fELF")

out_dir = Path("/tmp/coral-ch03")
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "pid_only.ll").write_text(llir, encoding="utf-8")
(out_dir / "pid_only.elf").write_bytes(elf)

# 2. 直接在真实 Coral RTL (coral-rvv-sim) 上执行并回读硬件结果！
for pid_x, grid_x in ((0, 1), (2, 7), (4, 5)):
    res = run_abi_v2_elf(
        elf,
        bindings=[IO_BASE_ADDR],
        io_payload=struct.pack("<i", -1),
        program_id=(pid_x, 0, 0),
        num_programs=(grid_x, 1, 1),
    )
    (y,) = res.read_struct(IO_BASE_ADDR, "<i")
    expected = pid_x + grid_x * 100
    assert res.done == 1 and y == expected, (pid_x, grid_x, res.done, y)
    print(f"PASS pid_only(pid={pid_x}, grid={grid_x}): y={y}, done={res.done}, insns={res.retired_instructions}, cycles={res.core_cycles}")

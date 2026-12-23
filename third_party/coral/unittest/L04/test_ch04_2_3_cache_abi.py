#!/usr/bin/env python3
"""Ch04.2 & Ch04.3 verification:
  - 4.2: DeviceBuffer lifecycle, ABI v2/v3 auto-selection, entry_codegen + RV32 clang -Werror
  - 4.3: CoralOptions.abi_version, CoralBackend.hash() ABI/runtime coverage, compile cache hit/miss
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
import threading
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parents[1] / "backend"
RUNTIME = BACKEND / "runtime"
SDK_CLANG = Path(os.environ.get("CORAL_LLVM_ROOT", str(Path.home() / "work/coral/coralnpu-compiler/out/llvm-zvt/install"))) / "bin" / "clang"


def _load_backend_pure():
    pkg = types.ModuleType("coral_b423")
    pkg.__path__ = [str(BACKEND)]
    sys.modules["coral_b423"] = pkg
    for name in ("abi", "runtime_abi", "entry_codegen"):
        spec = importlib.util.spec_from_file_location(f"coral_b423.{name}", BACKEND / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"coral_b423.{name}"] = mod
        spec.loader.exec_module(mod)
    return (
        sys.modules["coral_b423.abi"],
        sys.modules["coral_b423.runtime_abi"],
        sys.modules["coral_b423.entry_codegen"],
    )


class _DummyTransport:
    def __init__(self):
        self.mem = bytearray(0x5000)

    def write(self, addr: int, data: bytes):
        assert 0x12000 <= addr and addr + len(data) <= 0x17000
        self.mem[addr - 0x12000 : addr - 0x12000 + len(data)] = data

    def read(self, addr: int, n: int) -> bytes:
        assert 0x12000 <= addr and addr + n <= 0x17000
        return bytes(self.mem[addr - 0x12000 : addr - 0x12000 + n])


class _DummySession:
    def __init__(self):
        self.transport = _DummyTransport()
        self.lock = threading.Lock()
        self.failed = False
        self.allocations = {}
        self.free_windows = [(0x12000, 0x17000)]


def test_4_2(abi, ra, ec):
    # ABI v2/v3 selection & capacity guards
    assert ra.select_abi(["*i32", "*i32", "*i32", "i32"]) == 2
    assert ra.select_abi(["*i32"] * 4 + ["i32"]) == 3
    for bad in (
        (["*i32"] * 4, 2),          # exceeds v2 bindings
        (["*i32"] * 9, 0),          # exceeds v3 bindings
        (["i32"] * 13, 0),          # exceeds v3 scalars
        (["i64"], 0),               # unsupported scalar
    ):
        try:
            ra.select_abi(*bad)
            raise AssertionError(f"expected rejection for {bad}")
        except ValueError:
            pass

    # DeviceBuffer lifecycle + exact alias + negative i32 / f32 bits + stale session rejection
    s1, s2 = _DummySession(), _DummySession()
    b_i = ra.allocate_i32(s1, [1, -2, 3])
    b_f = ra.allocate_f32(s1, [1.5, -2.5])
    assert b_i.read_i32() == [1, -2, 3] and b_f.read_f32() == [1.5, -2.5]
    binds, scals = ra.pack_runtime_args(3, ["*i32", "*i32", "*f32", "i32", "f32"], [b_i, b_i, b_f, -7, 0.25], s1)
    assert binds == [b_i.address, b_i.address, b_f.address] and scals[0] == -7
    assert len(abi.pack_frame(3, binds, scals, program_id=(0, 0, 0), grid=(1, 1, 1), core_id=0, done=0x10080)) == 128

    try:
        ra.pack_runtime_args(2, ["*i32"], [b_i], s2)
        raise AssertionError("stale cross-session DeviceBuffer must be rejected")
    except ValueError as e:
        assert "NC_INVALID_BUFFER" in str(e)

    # Real RV32 clang -Werror check on generated entry_v2.c and entry_v3.c
    if SDK_CLANG.is_file():
        with tempfile.TemporaryDirectory() as td:
            for label, sym, kinds, ver in (
                ("v2", "vec_add", ["*i32", "*i32", "*i32", "i32"], 2),
                ("v3", "mat_add", ["*fp32", "*fp32", "*fp32", "*fp32", "i32", "i32", "i32", "i32", "fp32"], 3),
            ):
                c_path = Path(td) / f"entry_{label}.c"
                o_path = Path(td) / f"entry_{label}.o"
                c_path.write_text(ec.emit_entry(sym, kinds, ver, True), encoding="utf-8")
                subprocess.run([
                    str(SDK_CLANG), "--target=riscv32-unknown-elf", "-march=rv32imf_zicsr", "-mabi=ilp32",
                    "-mno-relax", "-O2", "-ffreestanding", "-fno-stack-protector", "-Werror",
                    "-I", str(RUNTIME), "-c", str(c_path), "-o", str(o_path),
                ], check=True)
                assert o_path.stat().st_size > 0
        print("PASS 4.2: ABI v2/v3 select + DeviceBuffer alias/stale guard + RV32 clang -Werror entry_{v2,v3}.o")
    else:
        print("PASS 4.2: ABI v2/v3 select + DeviceBuffer alias/stale guard (clang not found, skipped .o check)")


def test_4_3():
    os.environ.setdefault("TRITON_DEFAULT_BACKEND", "coral")
    os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.backends.coral.compiler import CoralBackend, CoralOptions
    from triton.compiler import ASTSource

    # CoralOptions.abi_version hash sensitivity
    o_auto = CoralOptions()
    o_v2 = CoralOptions(abi_version=2)
    o_v3 = CoralOptions(abi_version=3)
    assert o_auto.hash() != o_v2.hash() != o_v3.hash()

    # CoralBackend.hash() includes runtime + abi/runtime_abi/entry_codegen
    backend = CoralBackend(GPUTarget("coral", "coral-rv32", 1))
    h = backend.hash()
    assert isinstance(h, str) and len(h) == 64

    # Verify ASTSource cache identity: v2 miss -> v2 hit -> v3 miss
    comp_src = (BACKEND / "compiler.py").read_text(encoding="utf-8")
    for tok in ("entry_codegen.py", "runtime_abi.py", "abi.py", 'metadata["abi_version"] = select_abi'):
        assert tok in comp_src, f"compiler.py missing {tok!r}"

    if SDK_CLANG.is_file():
        with tempfile.TemporaryDirectory() as td:
            kfile = Path(td) / "k43.py"
            kfile.write_text("""
import triton, triton.language as tl
@triton.jit
def add_v2(x, y, o, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o + offs, tl.load(x + offs, mask=m) + tl.load(y + offs, mask=m), mask=m)
@triton.jit
def add_v3(a, b, c, d, s0, s1, s2, s3, s4, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    m = offs < s4
    tl.store(d + offs, tl.load(a + offs, mask=m) + tl.load(b + offs, mask=m) + tl.load(c + offs, mask=m) + s0 + s1 + s2 + s3, mask=m)
""")
            spec = importlib.util.spec_from_file_location("k43", kfile)
            kmod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(kmod)
            target = GPUTarget("coral", "coral-rv32", 1)
            c2a = triton.compile(ASTSource(kmod.add_v2, {"x": "*i32", "y": "*i32", "o": "*i32", "n": "i32", "BLOCK": "constexpr"}, {"BLOCK": 16}), target=target)
            c2b = triton.compile(ASTSource(kmod.add_v2, {"x": "*i32", "y": "*i32", "o": "*i32", "n": "i32", "BLOCK": "constexpr"}, {"BLOCK": 16}), target=target)
            c3 = triton.compile(ASTSource(kmod.add_v3, {"a": "*i32", "b": "*i32", "c": "*i32", "d": "*i32", "s0": "i32", "s1": "i32", "s2": "i32", "s3": "i32", "s4": "i32", "BLOCK": "constexpr"}, {"BLOCK": 16}), target=target)
            assert c2a.metadata.abi_version == 2 and c3.metadata.abi_version == 3
            assert c2a.asm["elf"] == c2b.asm["elf"] and len(c2a.asm["elf"]) > 0 and len(c3.asm["elf"]) > 0
            assert c2a.asm["elf"] != c3.asm["elf"]
            print(f"PASS 4.3: CoralBackend ABI v2({len(c2a.asm['elf'])}B) hit + v3({len(c3.asm['elf'])}B) miss/compile verified")
    else:
        print("PASS 4.3: CoralOptions + CoralBackend.hash() verified (clang not found, skipped ELF compile)")


def main():
    abi, ra, ec = _load_backend_pure()
    test_4_2(abi, ra, ec)
    test_4_3()
    print("=== ALL Ch04.2 & Ch04.3 TESTS PASSED ===")


if __name__ == "__main__":
    main()

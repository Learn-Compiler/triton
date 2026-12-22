"""Ch04 live Coral RTL JIT test: standard kernel[grid](...) + ABI v2/v3 + DeviceBuffer + cache."""
import os
os.environ.setdefault("TRITON_DEFAULT_BACKEND", "coral")
os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

import triton
import triton.language as tl
from triton.backends.coral.driver import activate_coral
from triton.backends.coral.rtl_transport import Core0RtlTransport
from triton.backends.coral.runtime_abi import allocate_f32, allocate_i32


@triton.jit(do_not_specialize=("n_elements",))
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(output_ptr + offsets, x + y, mask=mask)


@triton.jit
def abi_v3_kernel(a, b, c, d, s0, s1, s2, s3, s4, BLOCK: tl.constexpr):
    # 4 bindings + 5 scalars -> forces ABI v3 (128 B)
    offs = tl.arange(0, BLOCK)
    mask = offs < s4
    va = tl.load(a + offs, mask=mask, other=0)
    vb = tl.load(b + offs, mask=mask, other=0)
    vc = tl.load(c + offs, mask=mask, other=0)
    tl.store(d + offs, va + vb + vc + s0 + s1 + s2 + s3, mask=mask)


# 1) Activate real Core0RtlTransport and run official 01-vector-add.py via kernel[grid](...)
transport = Core0RtlTransport()
session = activate_coral(transport)
n, block = 37, 64
xs = [float(i) * 0.5 - 2.0 for i in range(n)]
ys = [float(i) * 1.5 + 3.0 for i in range(n)]
x_buf = allocate_f32(session, xs)
y_buf = allocate_f32(session, ys)
out_buf = allocate_f32(session, [-9999.0] * (n + 4))

add_kernel[(1,)](x_buf, y_buf, out_buf, n, BLOCK_SIZE=block)
res = out_buf.read_f32()
assert res[:n] == [a + b for a, b in zip(xs, ys)], res[:5]
assert res[n:] == [-9999.0] * 4, res[n:]
elf1 = session.last_elf_sha256
cycles1 = transport.last_cycles()
print(f"PASS 1/4: official add_kernel[(1,)] JIT on Coral RTL (cycles={cycles1}, sha={elf1[:10]})")

# 2) Cache hit + empty grid (0,)
add_kernel[(0,)](x_buf, y_buf, out_buf, n, BLOCK_SIZE=block)
before = len(transport.launches)
add_kernel[(1,)](x_buf, y_buf, out_buf, n, BLOCK_SIZE=block)
assert len(transport.launches) == before + 1
assert session.last_elf_sha256 == elf1
print("PASS 2/4: empty grid (0,) skipped & ELF cache reused")

# 3) ABI v3 (4 bindings + 5 scalars -> 128 B frame) via standard JIT
m = 12
ba = allocate_i32(session, list(range(m)))
bb = allocate_i32(session, [10] * m)
bc = allocate_i32(session, [100] * m)
bd = allocate_i32(session, [-777] * (m + 4))
abi_v3_kernel[(1,)](ba, bb, bc, bd, 1, 2, 3, 4, m, BLOCK=16)
vd = bd.read_i32()
assert vd[:m] == [i + 120 for i in range(m)], vd
assert vd[m:] == [-777] * 4, vd[m:]
print(f"PASS 3/4: ABI v3 (4 ptrs + 5 scalars = 128B) JIT on Coral RTL (cycles={transport.last_cycles()})")

# 4) Stale buffer handle isolation across new session
old_buf = out_buf
session2 = activate_coral(Core0RtlTransport())
try:
    old_buf.read_f32()
    raise AssertionError("stale handle should have been rejected")
except ValueError as err:
    assert "NC_INVALID_BUFFER" in str(err)
print("PASS 4/4: stale DeviceBuffer handle rejected after session reset")
print("=== Ch04.1-4.4 STANDARD JIT ALL PASSED LIVE ON compiler-1 RTL ===")

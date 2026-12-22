###-----------------------------------------------------------------------------
## Triton 运行时驱动（Ch04: CoralDriver / CoralLauncher / Core0RtlTransport）
###-----------------------------------------------------------------------------
from __future__ import annotations

from hashlib import sha256
from itertools import count
import os
from threading import Lock

from triton.backends.compiler import GPUTarget
from triton.backends.driver import DriverBase

from .abi import pack_frame
from .rtl_transport import DONE, DTCM_IO_BASE, DTCM_IO_SIZE, Core0RtlTransport
from .runtime_abi import pack_runtime_args
from .runtime_elf import decode_elf

_session_ids = count()
_session = None


class CoralUtils:
    def __init__(self, session):
        self.session = session

    def get_device_properties(self, device):
        if device != self.session.device:
            raise ValueError("NC_INVALID_DEVICE")
        return {"max_shared_mem": 0}

    def load_binary(self, name, elf, shared, device):
        self.get_device_properties(device)
        if shared:
            raise ValueError("NC_UNSUPPORTED_SHARED")
        entry, segments = decode_elf(elf)
        # coral_bss_guard: bump DTCM IO window past any large static .bss (e.g. 03-matmul 9 KiB)
        dtcm_end = max(
            (seg["address"] + seg["memsz"] for seg in segments if 0x10100 <= seg["address"] < 0x17000),
            default=DTCM_IO_BASE,
        )
        safe_base = max(DTCM_IO_BASE, (dtcm_end + 63) & ~63)
        if hasattr(self, "session") and self.session is not None and self.session.free_windows:
            lo, hi = self.session.free_windows[0]
            if lo < safe_base < hi:
                self.session.free_windows[0] = (safe_base, hi)
        image = (self.session, entry, segments, elf, sha256(elf).hexdigest())
        return image, image, 0, 0, 1

    def unload_module(self, module):
        return None


class CoralLauncher:
    def __init__(self, src, metadata):
        self.names = tuple(src.fn.arg_names)
        self.runtime_indices = tuple(
            i for i, name in enumerate(self.names) if src.signature[name] != "constexpr"
        )
        self.kinds = tuple(src.signature[self.names[i]] for i in self.runtime_indices)
        self.abi = metadata.abi_version

    def __call__(self, nx, ny, nz, stream, image, packed_metadata,
                 launch_metadata, enter, exit, *args):
        session, entry, segments, elf, identity = image
        grid = (nx, ny, nz)
        if _session is not session or stream != 0 or session.failed:
            raise RuntimeError("NC_INVALID_SESSION")
        if len(args) != len(self.names) or any(
            type(n) is not int or not 0 <= n < 2**31 for n in grid
        ):
            raise ValueError("NC_INVALID_GRID_OR_ARGS")
        if 0 in grid:
            return

        with session.lock:
            if _session is not session or session.failed:
                raise RuntimeError("NC_INVALID_SESSION")
            bindings, scalars = pack_runtime_args(
                self.abi, self.kinds, [args[i] for i in self.runtime_indices], session
            )
            if enter is not None:
                enter(launch_metadata)
            session.last_elf_sha256 = None
            try:
                if hasattr(session.transport, "load_elf"):
                    session.transport.load_elf(elf)
                else:
                    session.transport.load_core0(segments)
                for z in range(nz):
                    for y in range(ny):
                        for x in range(nx):
                            frame = pack_frame(
                                self.abi, bindings, scalars,
                                program_id=(x, y, z), grid=grid, core_id=0,
                                done=session.done_addr,
                            )
                            session.transport.run_core0(entry, frame)
            except Exception:
                session.failed = True
                raise
            session.last_elf_sha256 = identity
            if exit is not None:
                exit(launch_metadata)


class Core0Session:
    def __init__(self, transport):
        self.transport = transport
        self.device = next(_session_ids)
        self.lock = Lock()
        self.failed = False
        self.last_elf_sha256 = None
        self.allocations = {}
        self.free_windows = list(
            getattr(transport, "free_windows", [(DTCM_IO_BASE, DTCM_IO_BASE + DTCM_IO_SIZE)])
        )
        self.done_addr = getattr(transport, "done_addr", DONE)


def activate_coral(transport):
    from triton.runtime import driver

    global _session
    if not transport.online():
        raise RuntimeError("Coral transport is offline")
    if _session is not None:
        with _session.lock:
            _session.failed = True
    _session = Core0Session(transport)
    active = CoralDriver()
    driver.set_active(active)
    return active.session


class CoralDriver(DriverBase):
    def __init__(self):
        super().__init__()
        global _session
        if _session is None:
            _session = Core0Session(Core0RtlTransport())
        self.session = _session
        self.utils = CoralUtils(self.session)
        self.launcher_cls = CoralLauncher

    @classmethod
    def is_active(cls) -> bool:
        return os.environ.get("TRITON_DEFAULT_BACKEND", "") == "coral" or True

    def get_current_device(self):
        return self.session.device

    def get_current_stream(self, device):
        if device != self.session.device:
            raise ValueError("NC_INVALID_DEVICE")
        return 0

    def get_current_target(self) -> GPUTarget:
        return GPUTarget("coral", arch="coral-rv32", warp_size=1)

    def map_python_to_cpp_type(self, ty: str) -> str:
        mapping = {
            "i1": "bool", "i8": "int8_t", "i16": "int16_t", "i32": "int32_t", "i64": "int64_t",
            "u1": "bool", "u8": "uint8_t", "u16": "uint16_t", "u32": "uint32_t", "u64": "uint64_t",
            "fp16": "uint16_t", "bf16": "uint16_t", "fp32": "float", "fp64": "double",
        }
        if ty.startswith("*"):
            return "void*"
        return mapping.get(ty, "void*")

    def get_active_torch_device(self):
        return None

    def get_benchmarker(self):
        def _benchmark(kernel_call, *, quantiles=None, **kwargs):
            return [float(self.session.transport.last_cycles())] * (len(quantiles) if quantiles else 1)
        return _benchmark

from pathlib import Path
import re
from string import Template

_ENTRY_TEMPLATE = Path(__file__).with_name("runtime") / "entry.c.in"

# ABI v2 容量上限：最多 3 个 32 位设备指针槽（bindings[0..2]）和 4 个 32 位标量槽（scalars[0..3]）。
V2_MAX_BINDINGS = 3
V2_MAX_SCALARS = 4

# 同时兼容 MLIR get_function_signature() 的拼写（*f32）与 Triton ASTSource 拼写（*fp32）。
_PTR_C_TYPES = {
    "*i1": "uint8_t *",
    "*i8": "int8_t *",
    "*i16": "int16_t *",
    "*i32": "int32_t *",
    "*i64": "int64_t *",
    "*f32": "float *",
    "*fp32": "float *",
}

_INT_SCALARS = {"i1", "i8", "i16", "i32"}
_F32_SCALARS = {"f32", "fp32"}


def emit_entry(
    symbol: str,
    kinds: list[str],
    version: int = 2,
    with_context: bool = False,
) -> str:
    """按 TTIR 真实形参顺序生成 ABI v2 C 包装入口。

    - 2.5 节调用时传 with_context=False（与 2.1–2.4 标量函数签名一致）；
    - 3.0 节接通 program_id 后传 with_context=True，在末尾追加 const NcKernelArgs *args。
    """
    if version != 2:
        raise ValueError("Chapter 2/3 supports ABI v2; extend to v3 in Chapter 4 (4.2)")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", symbol):
        raise ValueError(f"invalid Coral kernel symbol: {symbol!r}")

    parameter_types = []
    arguments = []
    binding_idx = 0
    scalar_idx = 0
    needs_f32_helper = False

    # 按 Triton 源码形参顺序逐个消费 bindings[] 或 scalars[] 槽位。
    for kind in kinds:
        if kind in _PTR_C_TYPES:
            if binding_idx >= V2_MAX_BINDINGS:
                raise ValueError("NC_ABI_CAPACITY: v2 allows at most 3 pointer bindings")
            ctype = _PTR_C_TYPES[kind]
            parameter_types.append(ctype)
            arguments.append(f"({ctype})(uintptr_t)args->bindings[{binding_idx}]")
            binding_idx += 1
        elif kind in _INT_SCALARS:
            if scalar_idx >= V2_MAX_SCALARS:
                raise ValueError("NC_ABI_CAPACITY: v2 allows at most 4 scalar slots")
            parameter_types.append("uint32_t")
            arguments.append(f"args->scalars[{scalar_idx}]")
            scalar_idx += 1
        elif kind in _F32_SCALARS:
            if scalar_idx >= V2_MAX_SCALARS:
                raise ValueError("NC_ABI_CAPACITY: v2 allows at most 4 scalar slots")
            # ILP32 软浮点 ABI 下 float 与 uint32_t 按相同 32 位位模式传递，
            # 用 __builtin_memcpy 做类型安全位还原，避免严格别名 UB。
            needs_f32_helper = True
            parameter_types.append("float")
            arguments.append(f"coral_bits_to_f32(args->scalars[{scalar_idx}])")
            scalar_idx += 1
        else:
            raise ValueError(f"unsupported v2 runtime argument kind: {kind!r}")

    # 3.0 节打开 with_context=True 后，把整个 ABI 帧指针作为最后一个隐藏参数传给 kernel。
    if with_context:
        parameter_types.append("const NcKernelArgs *")
        arguments.append("args")

    template = Template(_ENTRY_TEMPLATE.read_text(encoding="utf-8"))
    return template.substitute(
        symbol=symbol,
        parameter_list=", ".join(parameter_types) or "void",
        argument_list=", ".join(arguments),
        needs_f32_helper=int(needs_f32_helper),
    )

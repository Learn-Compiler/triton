import struct

# ELF32 小端头结构(52字节)与单个Program Header(32字节)
ELF_HEADER = struct.Struct("<16sHHIIIIIHHHHHH")
PROGRAM_HEADER = struct.Struct("<8I")

# 允许装载的两块Coral核内地址窗:
# - flags == 5 (PF_R | PF_X): ITCM指令区[0x00000000, 0x00002000] (8 KiB)
# - flags == 6 (PF_R | PF_W): DTCM数据区[0x00010100, 0x00017000]（避开ABI帧和顶部栈）
REGIONS = {5: (0x0000000, 0x00002000), 6: (0x00010100, 0x00017000)}

def decode_elf(elf: bytes):
  """
  校验静态小端RV32 ELF，返回(入口地址entry, 按地址排序的加载列表)
  """
  if len(elf) < ELF_HEADER.size:
    raise ValueError("truncated ELF header")
  
  (ident, kind, machine, version, entry, phoff, _, flags,
   ehsize, phentsize, phnum, _, _, _) = ELF_HEADER.unpack_from(elf)

  # 依次核对: ELF32魔数 + 小端 + 版本1 / ET_EXEC(2) / EM_RISCV(243) / ILP32 软浮点标志(0)
  if (ident[:7] != b"\x7fELF\x01\x01\x01" or kind != 2 or machine != 243
      or version != 1 or flags != 0):
    raise ValueError("expected static little-endian RV32 ELF using ILP32")
  if (ehsize != ELF_HEADER.size or phentsize != PROGRAM_HEADER.size
      or not 1 <= phnum <= 8 or phoff < ehsize
      or phoff + phnum * phentsize > len(elf)):
    raise ValueError("invalid or truncated program headers")

  segments = []
  for i in range(phnum):
    (p_type, offset, vaddr, paddr, filesz, memsz, perms, align) = (
            PROGRAM_HEADER.unpack_from(elf, phoff + i * phentsize)
        )
        # 跳过 PT_NULL(0) 与不装载的 PT_RISCV_ATTRIBUTES(0x70000003)。
    if p_type in (0, 0x70000003):
      continue
    # 其余必须是合法权限的 PT_LOAD(1) 段。
    if p_type != 1 or perms not in REGIONS:
      raise ValueError(f"unsupported program header {i}")

    low, high = REGIONS[perms]
    if vaddr != paddr or not low <= paddr < high or paddr + memsz > high:
      raise ValueError(f"segment {i} outside its Coral memory region")
    if (offset > len(elf) or filesz > memsz or offset + filesz > len(elf)
              or memsz == 0 or (paddr | memsz) & 3):
      raise ValueError(f"invalid segment {i} file or memory size")
    if align > 1 and (align & (align - 1) or (paddr - offset) % align):
      raise ValueError(f"invalid segment {i} alignment")

    # 拷贝 ELF 文件中实际存在的字节，并用 0 字节补足 memsz - filesz（即清零 .bss）。
    data = elf[offset:offset + filesz] + bytes(memsz - filesz)
    segments.append({
      "address": paddr, "flags": perms,
      "filesz": filesz, "memsz": memsz, "data": data,
    })

    # 按物理地址升序排列并检查相邻加载段绝不重叠。
  segments.sort(key=lambda seg: seg["address"])
  for prev, curr in zip(segments, segments[1:]):
    if prev["address"] + prev["memsz"] > curr["address"]:
      raise ValueError("overlapping PT_LOAD segments")

    # 入口地址必须 4 字节对齐，且落在有真实指令字节的可执行 ITCM 段内。
  if entry & 3 or not any(
        s["flags"] == 5 and s["address"] <= entry < s["address"] + s["filesz"]
        for s in segments
  ):
    raise ValueError("entry outside file-backed executable ITCM")

  return entry, segments  

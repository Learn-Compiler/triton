OUTPUT_ARCH(riscv)
ENTRY(_start)

/* 声明Coral核内私有存储布局:
 * - ITCM: 0x00000000起8KiB, 存放指令(只读可执行rx)
 * - DATA: 0x00010100起0x6f00字节(避开前256B ABI帧0x10000-0x100FF,
 *         以及顶部4KiB栈区 0x17000~0x18000)
 */
MEMORY {
  ITCM (rx) : ORIGIN = 0x00000000, LENGTH = 8K
  DATA (rw) : ORIGIN = 0x00010100, LENGTH = 0x6f00 
}

/* 显示定义ELF程序头(Program Headers), 供加载器按权限校验段:
 * FLAGS(5) = PF_R(4) | PF_X(1);
 * FLAGS(6) = PF_R(4) | PF_W(2) */
PHDRS {
  text PT_LOAD FLAGS(5);
  data PT_LOAD FLAGS(6);
}

SECTIONS {
  .text : {
    /* KEEP确保_start不会被垃圾回收，且始终排在地址0x00000000 */
    KEEP(*(.text.start))
    *(.text .text.*)

    /* 字节序重点：RV32的nop(addi x0, x0, 0) 小端机器码是 0x00000013(字节13 00 00 00)
     * LLD / GNU ld的FILE(...) 按大端字节序解释32位字面量，所以必须写0x1300000
     * ALIGN(256)会将.text对齐到256字节边界(已对齐时不追加)
     * 若具体RTL要求末条指令后强制保留256B安全垫，可在ALIGN前加`. += 256;`
     */
    FILL(0x13000000)
    . = ALIGN(256);
  } > ITCM :text

  .data : {
    *(.rodata .rodata.* .srodata .srodata.*)
    *(.data .data.* .sdata .sdata.*)
    . = ALIGN(4);
  } > DATA :data 

  /* .bss标记为NOLOAD: 不占ELF文件体积(p_filez < p_memsz),
   * 加载器在装载RW段时把多的[p_filese, p_memsz)区间补零
   */
  .bss (NOLOAD) : {
    *(.bss .bss.* .sbss .sbss.* COMMON)
    . = ALIGN(4);
  } > DATA :data 

  /* 裸机不需要异常展开表、 RISCV属性节和注释节，丢弃以减小ELF体积 */
  /DISCARD/ : { *(.eh_frame*) *(.riscv.attributes) *(.comment) }
}



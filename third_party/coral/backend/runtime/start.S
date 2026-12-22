
/*放进专用段 .text.start; 链接脚本会用KEEP(*(.text.start)) 把它固定再ITCM 0x00000000*/
.section .text.start, "ax",@progbits
.global _start
.type _start,@function
_start:
  /* 设置栈顶指针sp = 0x00018000 (DTCM 32 KiB顶部， 16字节对齐， 栈向低地址增长)
   * lui把20位立即数0x18左移12位写进目标寄存器，因此0x18 << 12 = 0x18000 */
  lui sp, 0x18

  /* 将固定ABI参数帧地址0x00010000放进第1个函数参数寄存器a0
   * 对应c函数签名 void kernel_entry(void* kernel_stack_base); */
  lui a0, 0x10

  /* 开启RV32F浮点单元状态(mstatus.FS = Dirty/Initial, 对应bit[14:13] = 0x6000)
   * 并将浮点控制状态寄存器fcsr(CSR地址0x003)清零(默认舍入模式RNE, 清楚异常标志)
   * 使用通用Zicsr指令csrw 0x003, zero(与fscsr zero 机器码完全相同0x00301073)
   * 兼容开启 RVV/Zvt特征标志的组合编译
   */
   li t0, 0x6600
   csrs mstatus, t0
   csrw 0x003, zero

  /* 跳转c语言入口包装函数 */
  call kernel_entry
  .word 0x08000073
1:
  /* kernel_entry 返回后进入WFI(Wait For Interrupt)停核状态，死循环兜底
   * 控制核通过“完成字 == 1 且核处于WFI” 来判断本次任务结束 */
  wfi
  j 1b
.size _start, .-_start

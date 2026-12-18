#ifndef TRITON_CORAL_BLOCK_LOWERING_H
#define TRITON_CORAL_BLOCK_LOWERING_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir::triton::coral {
  // 将tt.func内的一维规则张量运算(tensor<BLOCK x T>）改写为以lane为循环变量的
  // 有界scf.for标量循环，复用2.4已经实现的全部标量TTIR->LLVM降级规则
  // 若函数不含张量运算，则直接返回success()且不做修改
  LogicalResult scalarize1DBlocks(ModuleOp module);

} // namespace mlir::triton::coral

#endif // TRITON_CORAL_BLOCK_LOWERING_H

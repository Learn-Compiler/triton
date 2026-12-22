#include "triton/Dialect/Triton/IR/Dialect.h"
#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir::triton::coral {

// Ch03.1: scalarize 1D tensor<BLOCK x T> blocks into scf.for (step 1).
LogicalResult scalarize1DBlocks(ModuleOp module);
LogicalResult lower2DDotFunc(mlir::triton::FuncOp func);

// Ch06: vectorize contiguous 1D tensor<BLOCK x T> elementwise blocks into
// scf.for (step 4, VLEN=128/SEW=32/LMUL=1) using RVV masked load/store intrinsics.
// Returns true if the module was vectorized, false to fall back to scalarize1DBlocks.
bool vectorize1DBlocksRvv(ModuleOp module);

} // namespace mlir::triton::coral

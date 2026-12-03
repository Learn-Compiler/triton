include "mlir/Pass/PassBase.td"

def ConvertTritonCoralToLLVM
    : Pass<"convert-triton-coral-to-llvm", "mlir::ModuleOp"> {
  let summary = "Convert scalar Coral TTIR to the LLVM dialect";
  // PassManager 运行前自动加载
  // - LLVMDialect         最终方言
  // - SCFDialect          masked load/store 构造scf.if时需要
  // - ControlFlowDialect  SCF降到LLVM过程中的中间控制流方言
  let dependentDialects = [
    "mlir::LLVM::LLVMDialect",
    "mlir::scf::SCFDialect",
    "mlir::cf::ControlFlowDialect"
  ];
}

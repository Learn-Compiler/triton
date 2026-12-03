add_triton_library(TritonCoralToLLVM
  TritonCoralToLLVM.cpp

  DEPENDS
  TritonCoralConversionPassIncGen

  LINK_LIBS
  TritonIR
  MLIRArithDialect          # 提供arith::ArithDialect / arith::ConstantOp / arith::AddIOp
  MLIRArithToLLVM           # 提供arith::populateArithToLLVMConversionPatterns 
  MLIRMathDialect           # math::MathDialect / SqrtOp / AbsFOp 等
  MLIRMathToLLVM            # populateMathToLLVMConversionPatterns
  MLIRSCFDialect            # scf::IfOp / scf::ForOp / scf::YieldOp
  MLIRControlFlowDialect    # cf::ControlFlowDialect / cf::BranchOp
  MLIRSCFToControlFlow      # populateSCFToControlFlowConversionPatterns
  MLIRControlFlowToLLVM     # cf::populateControlFlowToLLVMConversionPatterns
  MLIRUBDialect             # ub::UBDialect (Triton前端生成ub.poison)
  MLIRUBToLLVM              # ub::populateUBToLLVMConversionPatterns
  MLIRFuncToLLVM
  MLIRLLVMCommonConversion
  MLIRLLVMDialect
  MLIRTransforms
)

target_compile_options(TritonCoralToLLVM PRIVATE -O0 -g)

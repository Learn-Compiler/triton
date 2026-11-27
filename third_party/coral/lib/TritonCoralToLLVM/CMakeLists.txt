add_triton_library(TritonCoralToLLVM
  TritonCoralToLLVM.cpp

  DEPENDS
  TritonCoralConversionPassIncGen

  LINK_LIBS
  TritonIR
  MLIRArithDialect          # 提供arith::ArithDialect / arith::ConstantOp / arith::AddIOp
  MLIRArithToLLVM           # 提供arith::populateArithToLLVMConversionPatterns 
  MLIRFuncToLLVM
  MLIRLLVMCommonConversion
  MLIRLLVMDialect
  MLIRTransforms
)

add_triton_library(TritonCoralToLLVM
  TritonCoralToLLVM.cpp
  BlockLowering.cpp
  Block2DDotLowering.cpp
  BlockRvvLowering.cpp

  DEPENDS
  TritonCoralConversionPassIncGen

  LINK_LIBS
  TritonIR
  MLIRArithDialect
  MLIRArithToLLVM
  MLIRMathDialect
  MLIRMathToLLVM
  MLIRSCFDialect
  MLIRControlFlowDialect
  MLIRSCFToControlFlow
  MLIRControlFlowToLLVM
  MLIRUBDialect
  MLIRUBToLLVM
  MLIRFuncToLLVM
  MLIRLLVMCommonConversion
  MLIRLLVMDialect
  MLIRTransforms
)

target_compile_options(TritonCoralToLLVM PRIVATE -O0 -g)

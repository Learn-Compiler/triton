add_triton_library(TritonCoralToLLVM
  TritonCoralToLLVM.cpp

  DEPENDS
  TritonCoralConversionPassIncGen

  LINK_LIBS
  TritonIR
  TritonCoralVectorize
  TritonCoralTile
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

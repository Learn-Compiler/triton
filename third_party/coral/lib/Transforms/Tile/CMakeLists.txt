add_triton_library(TritonCoralTile
  Block2DDotLowering.cpp

  LINK_LIBS
  TritonIR
  MLIRArithDialect
  MLIRSCFDialect
  MLIRLLVMDialect
  MLIRTransforms
)
target_compile_options(TritonCoralTile PRIVATE -O0 -g)

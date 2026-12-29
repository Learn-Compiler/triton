add_triton_library(TritonCoralVectorize
  BlockLowering.cpp
  BlockRvvLowering.cpp

  LINK_LIBS
  TritonIR
  MLIRArithDialect
  MLIRMathDialect
  MLIRSCFDialect
  MLIRLLVMDialect
  MLIRTransforms
)
target_compile_options(TritonCoralVectorize PRIVATE -O0 -g)

# Ch06 RVV Vectorization & Reduce passes linked directly into libtriton.so
add_library(TritonCoralRvvVectorize STATIC
  RVVVectorizePipeline.cpp
  CoralReduceToRvvPass.cpp
  CoralRvvIntrinsicsPass.cpp
)
target_compile_options(TritonCoralRvvVectorize PRIVATE -fno-rtti -fno-exceptions)
target_include_directories(TritonCoralRvvVectorize PRIVATE
  ${CMAKE_SOURCE_DIR}/third_party/coral/include
)
target_link_libraries(TritonCoralRvvVectorize PUBLIC
  MLIRVectorToLLVM
  MLIRVectorToSCF
  MLIRVectorTransforms
  MLIRLinalgTransforms
  MLIRLinalgDialect
  MLIRVectorDialect
  MLIRLLVMCommonConversion
  MLIRMemRefToLLVM
  MLIRMemRefTransforms
  MLIRArithToLLVM
  MLIRMathToLLVM
  MLIRMathToLibm
  MLIRFuncToLLVM
  MLIRControlFlowToLLVM
  MLIRSCFToControlFlow
  MLIRAffineToStandard
  MLIRUBToLLVM
  MLIRReconcileUnrealizedCasts
  MLIRSCFDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRPass
  MLIRTransforms
)
set_target_properties(TritonCoralRvvVectorize PROPERTIES POSITION_INDEPENDENT_CODE ON)

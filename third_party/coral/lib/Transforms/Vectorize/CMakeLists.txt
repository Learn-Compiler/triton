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

# Ch06 standalone Linalg->Vector->RVV & Reduce->RVV reference passes compiled into a
# separate object library so they stay syntax/API-checked against locked LLVM 24.
add_library(TritonCoralRvvRefPasses OBJECT
  RVVVectorizePipeline.cpp
  CoralReduceToRvvPass.cpp
)
target_include_directories(TritonCoralRvvRefPasses PRIVATE
  ${CMAKE_SOURCE_DIR}/third_party/coral/include
)
target_link_libraries(TritonCoralRvvRefPasses PRIVATE
  MLIRVectorToLLVM
  MLIRLLVMCommonConversion
  MLIRLinalgDialect
  MLIRVectorDialect
  MLIRSCFDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRPass
  MLIRTransforms
)
set_target_properties(TritonCoralRvvRefPasses PROPERTIES POSITION_INDEPENDENT_CODE ON)

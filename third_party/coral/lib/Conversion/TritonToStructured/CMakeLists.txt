add_library(TritonCoralToStructured STATIC
  ResolveStructuredState.cpp
  TritonToStructuredPass.cpp
)
add_dependencies(TritonCoralToStructured TritonStructuredIncGen)
target_include_directories(TritonCoralToStructured PUBLIC
  ${CMAKE_SOURCE_DIR}/third_party/coral/include
  ${CMAKE_BINARY_DIR}/third_party/coral/include/Dialect/TritonStructured
)
target_link_libraries(TritonCoralToStructured PUBLIC
  TritonCoralStructuredDialect
  TritonCoralAnalysis
  TritonIR
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRLLVMDialect
  MLIRMathDialect
  MLIRMemRefDialect
  MLIRTensorDialect
  MLIRIR
  MLIRPass
  MLIRTransforms
)
set_target_properties(TritonCoralToStructured PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(TritonCoralToStructured PRIVATE -fno-rtti -fno-exceptions)

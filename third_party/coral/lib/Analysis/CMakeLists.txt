add_library(TritonCoralAnalysis STATIC
  PtrAnalysis.cpp
)
add_dependencies(TritonCoralAnalysis TritonStructuredIncGen)
target_include_directories(TritonCoralAnalysis PUBLIC
  ${CMAKE_SOURCE_DIR}/third_party/coral/include/Analysis
  ${CMAKE_SOURCE_DIR}/third_party/coral/include/Dialect/TritonStructured
  ${CMAKE_BINARY_DIR}/third_party/coral/include/Dialect/TritonStructured
)
target_link_libraries(TritonCoralAnalysis PUBLIC
  TritonCoralStructuredDialect
  MLIRArithDialect
  MLIRSCFDialect
  MLIRDialectUtils
  MLIRIR
)
set_target_properties(TritonCoralAnalysis PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_compile_options(TritonCoralAnalysis PRIVATE -fno-rtti -fno-exceptions)

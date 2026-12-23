add_library(TritonCoralStructuredDialect STATIC
  TritonStructured.cpp
)
add_dependencies(TritonCoralStructuredDialect TritonStructuredIncGen)
target_include_directories(TritonCoralStructuredDialect PUBLIC
  ${CMAKE_SOURCE_DIR}/third_party/coral/include/Dialect/TritonStructured
  ${CMAKE_BINARY_DIR}/third_party/coral/include/Dialect/TritonStructured
)
target_link_libraries(TritonCoralStructuredDialect PUBLIC
  MLIRIR
  MLIRBytecodeOpInterface
  MLIRSideEffectInterfaces
  MLIRSupport
)
set_target_properties(TritonCoralStructuredDialect PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_compile_options(TritonCoralStructuredDialect PRIVATE -fno-rtti -fno-exceptions)

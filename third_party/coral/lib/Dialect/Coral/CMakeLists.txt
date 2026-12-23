add_library(TritonCoralComputeDialect STATIC
  Coral.cpp
)
add_dependencies(TritonCoralComputeDialect CoralDialectIncGen)
target_include_directories(TritonCoralComputeDialect PUBLIC
  ${CMAKE_SOURCE_DIR}/third_party/coral/include/Dialect/Coral
  ${CMAKE_BINARY_DIR}/third_party/coral/include/Dialect/Coral
)
target_link_libraries(TritonCoralComputeDialect PUBLIC
  MLIRIR
  MLIRBytecodeOpInterface
  MLIRSideEffectInterfaces
  MLIRSupport
)
set_target_properties(TritonCoralComputeDialect PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_compile_options(TritonCoralComputeDialect PRIVATE -fno-rtti -fno-exceptions)

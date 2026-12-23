add_library(TritonCoralToStructured STATIC
  ResolveStructuredState.cpp
)
add_dependencies(TritonCoralToStructured TritonStructuredIncGen)
target_include_directories(TritonCoralToStructured PUBLIC
  ${CMAKE_SOURCE_DIR}/third_party/coral/include
  ${CMAKE_BINARY_DIR}/third_party/coral/include/Dialect/TritonStructured
)
target_link_libraries(TritonCoralToStructured PUBLIC
  TritonCoralStructuredDialect
  TritonCoralAnalysis
  MLIRIR
  MLIRTransforms
)
set_target_properties(TritonCoralToStructured PROPERTIES POSITION_INDEPENDENT_CODE ON)

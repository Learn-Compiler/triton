add_library(TritonCoralDotToLinalg STATIC
  DotToLinalg.cpp
)
target_include_directories(TritonCoralDotToLinalg PUBLIC
  ${CMAKE_SOURCE_DIR}/third_party/coral/include/Conversion/DotToLinalg
)
target_link_libraries(TritonCoralDotToLinalg PUBLIC
  TritonIR
  MLIRLinalgDialect
  MLIRTransforms
)
set_target_properties(TritonCoralDotToLinalg PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_compile_options(TritonCoralDotToLinalg PRIVATE -fno-rtti -fno-exceptions)

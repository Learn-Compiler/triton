add_triton_library(TritonCoralTile
  Block2DDotLowering.cpp

  LINK_LIBS
  TritonIR
  MLIRArithDialect
  MLIRSCFDialect
  MLIRLLVMDialect
  MLIRPass
  MLIRTransforms
)
target_compile_options(TritonCoralTile PRIVATE -O0 -g)

add_library(TritonCoralTileLower STATIC
  LowerCoralTile.cpp
  CoralZvtIntrinsicsPass.cpp
)
add_dependencies(TritonCoralTileLower CoralDialectIncGen)
target_include_directories(TritonCoralTileLower PUBLIC
  ${CMAKE_SOURCE_DIR}/third_party/coral/include/Transforms/Tile
  ${CMAKE_SOURCE_DIR}/third_party/coral/include/Dialect/Coral
  ${CMAKE_BINARY_DIR}/third_party/coral/include/Dialect/Coral
)
target_link_libraries(TritonCoralTileLower PUBLIC
  TritonCoralComputeDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRLLVMDialect
  MLIRIR
  MLIRTransforms
)
set_target_properties(TritonCoralTileLower PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_compile_options(TritonCoralTileLower PRIVATE -fno-rtti -fno-exceptions)

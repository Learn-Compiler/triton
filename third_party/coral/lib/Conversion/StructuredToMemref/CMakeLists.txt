add_library(TritonCoralStructuredToMemref STATIC
  StructuredToMemref.cpp
  StructuredBuilders.cpp
  StandardPipeline.cpp
  StaticTransposeLowering.cpp
)
add_dependencies(TritonCoralStructuredToMemref TritonStructuredIncGen)
target_include_directories(TritonCoralStructuredToMemref PUBLIC
  ${CMAKE_SOURCE_DIR}/third_party/coral/include/Conversion/StructuredToMemref
  ${CMAKE_SOURCE_DIR}/third_party/coral/include/Dialect/TritonStructured
  ${CMAKE_BINARY_DIR}/third_party/coral/include/Dialect/TritonStructured
)
target_link_libraries(TritonCoralStructuredToMemref PUBLIC
  TritonCoralStructuredDialect
  TritonIR
  MLIRArithDialect
  MLIRArithTransforms
  MLIRBufferizationDialect
  MLIRBufferizationTransforms
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRLinalgTransforms
  MLIRLLVMDialect
  MLIRMemRefDialect
  MLIRMemRefTransforms
  MLIRSCFDialect
  MLIRSCFTransforms
  MLIRTensorDialect
  MLIRTensorTransforms
  MLIRTransforms
  MLIRPass
  MLIRMathToLibm
  MLIRAffineToStandard
  MLIRSCFToControlFlow
  MLIRMemRefToLLVM
  MLIRArithToLLVM
  MLIRMathToLLVM
  MLIRFuncToLLVM
  MLIRControlFlowToLLVM
  MLIRUBToLLVM
  MLIRReconcileUnrealizedCasts
)
set_target_properties(TritonCoralStructuredToMemref PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_compile_options(TritonCoralStructuredToMemref PRIVATE -fno-rtti -fno-exceptions)

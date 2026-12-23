add_library(TritonCoralOpt STATIC
  CoralAscendOptPasses.cpp
  CoralDTCMTilingPass.cpp
  CoralElementwiseFusion.cpp
  CoralKernelEntryPass.cpp
  CoralLoopInterchangePass.cpp
  CoralLoopPtrCarryPass.cpp
  CoralQdqFusionPass.cpp
  CoralSoftwarePipeliningPass.cpp
  CoralStaticMemoryPlanner.cpp
  CoralZvtPackingPass.cpp
)
target_include_directories(TritonCoralOpt PUBLIC
  ${CMAKE_SOURCE_DIR}/third_party/coral/include/Transforms/CoralOpt
)
target_link_libraries(TritonCoralOpt PUBLIC
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRLinalgTransforms
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRSCFTransforms
  MLIRTensorDialect
  MLIRPass
  MLIRTransforms
  MLIRSideEffectInterfaces
  MLIRSupport
)
set_target_properties(TritonCoralOpt PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_compile_options(TritonCoralOpt PRIVATE -fno-rtti -fno-exceptions)

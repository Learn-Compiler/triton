if(TRITON_BUILD_PYTHON_MODULE)
  include_directories(${CMAKE_CURRENT_BINARY_DIR}/include)
  include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
  include_directories(${CMAKE_CURRENT_BINARY_DIR}/include/Dialect/TritonStructured)
  include_directories(${CMAKE_CURRENT_BINARY_DIR}/include/Dialect/Coral)

  add_subdirectory(include/TritonCoralToLLVM)
  add_subdirectory(include/Dialect/TritonStructured)
  add_subdirectory(include/Dialect/Coral)

  add_subdirectory(lib/Dialect/TritonStructured)
  add_subdirectory(lib/Dialect/Coral)
  add_subdirectory(lib/Analysis)
  add_subdirectory(lib/Conversion/TritonToStructured)
  add_subdirectory(lib/Conversion/StructuredToMemref)
  add_subdirectory(lib/Conversion/DotToLinalg)
  add_subdirectory(lib/Transforms/Vectorize)
  add_subdirectory(lib/Transforms/Tile)
  add_subdirectory(lib/Transforms/CoralOpt)
  add_subdirectory(lib/Conversion/TritonCoralToLLVM)

  add_triton_plugin(TritonCoral
    ${CMAKE_CURRENT_SOURCE_DIR}/triton_coral.cc

    DEPENDS
    TritonCoralConversionPassIncGen
    TritonStructuredIncGen
    CoralDialectIncGen

    LINK_LIBS
    TritonCoralToLLVM
    TritonCoralStructuredDialect
    TritonCoralComputeDialect
    TritonCoralAnalysis
    TritonCoralToStructured
    TritonCoralStructuredToMemref
    TritonCoralDotToLinalg
    TritonCoralTileLower
    TritonCoralOpt
    TritonCoralRvvVectorize
    MLIRArithDialect
    MLIRBufferizationDialect
    MLIRFuncDialect
    MLIRFuncInlinerExtension
    MLIRLinalgDialect
    MLIRMemRefDialect
    MLIRSCFDialect
    MLIRTensorDialect
  )
  target_link_libraries(TritonCoral PRIVATE Python3::Module nanobind-static)
endif()

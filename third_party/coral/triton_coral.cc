///-----------------------------------------------------------------------------
// Coral Triton C++ plugin: dialects + lowering + CoralOpt pass bindings
///-----------------------------------------------------------------------------
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "Dialect/Coral/Coral.h"
#include "Dialect/TritonStructured/TritonStructured.h"
#include "Conversion/StructuredToMemref/StructuredToMemref.h"
#include "Conversion/TritonToStructured/TritonToStructured.h"
#include "mlir/Transforms/Passes.h"
void registerCoralBufferization(mlir::MLIRContext &context);
void addCoralMidEndSliceFusion(mlir::PassManager &pm);
void addCoralBufferize(mlir::PassManager &pm);
void addCoralStandardLLVM(mlir::PassManager &pm);
#include "Transforms/CoralOpt/CoralOptPasses.h"
#include "Transforms/Tile/LowerCoralTile.h"
#include "TritonCoralToLLVM/TritonCoralToLLVM.h"
namespace mlir::coral {
std::unique_ptr<mlir::Pass> createCoralReduceToRvvPass(int64_t vlenBits, int64_t lmul, int64_t numAcc);
std::unique_ptr<mlir::Pass> createCoralRvvIntrinsicsPass(int64_t lmul);
std::unique_ptr<mlir::Pass> createCoralZvtIntrinsicsPass();
void addCoralVectorToRVVLLVM(mlir::PassManager &pm, unsigned vlenBits, bool useScalable,
                             int64_t lmul, bool fastMathReduce);
} // namespace mlir::coral

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/TilingInterfaceImpl.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/PassManager.h"

namespace py = nanobind;

void init_triton_coral(py::module_ &m) {
  m.doc() = "Python bindings to the Coral Triton backend";

  m.def("hello", []() { return "Hello from Coral backend!"; });
  m.def("can_run_structured", [](mlir::ModuleOp mod) {
    return mlir::tts::canRunStructuredPipeline(mod);
  });

  m.def("load_dialects", [](mlir::MLIRContext &context) {
    mlir::DialectRegistry registry;
    registry.insert<mlir::tts::TritonStructuredDialect,
                    mlir::coral::CoralDialect,
                    mlir::arith::ArithDialect,
                    mlir::bufferization::BufferizationDialect,
                    mlir::func::FuncDialect,
                    mlir::linalg::LinalgDialect,
                    mlir::memref::MemRefDialect,
                    mlir::scf::SCFDialect,
                    mlir::tensor::TensorDialect>();
    mlir::func::registerInlinerExtension(registry);
    mlir::linalg::registerTilingInterfaceExternalModels(registry);
    registerCoralBufferization(context);
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  });

  m.def("registered_dialects", [](mlir::MLIRContext &context) {
    std::string out;
    for (auto ns : context.getAvailableDialects()) {
      if (!out.empty())
        out += ",";
      out += ns.str();
    }
    return out;
  });

  auto passes = m.def_submodule("passes");
  passes.def("add_to_llvmir", [](mlir::PassManager &pm) {
    pm.addPass(mlir::triton::coral::createConvertTritonCoralToLLVM());
  });

  // 11 func.func-scoped CoralOpt passes nested properly under ModuleOp PassManager
  passes.def("add_coral_qdq_fusion", [](mlir::PassManager &pm) {
    pm.addNestedPass<mlir::func::FuncOp>(mlir::coral::createCoralQdqFusionPass());
  });
  passes.def("add_coral_loop_ptr_carry", [](mlir::PassManager &pm) {
    pm.addNestedPass<mlir::func::FuncOp>(mlir::coral::createCoralLoopPtrCarryPass());
  });
  passes.def("add_coral_sink_i1_producers", [](mlir::PassManager &pm) {
    pm.addNestedPass<mlir::func::FuncOp>(mlir::coral::createCoralSinkI1ProducersPass());
  });
  passes.def("add_coral_auto_blockify",
             [](mlir::PassManager &pm, int64_t numCores) {
               pm.addNestedPass<mlir::func::FuncOp>(
                   mlir::coral::createCoralAutoBlockifyPass(numCores));
             },
             py::arg("pm"), py::arg("num_cores") = 4);
  passes.def("add_coral_alloc_multi_cache",
             [](mlir::PassManager &pm, int64_t numSlots) {
               pm.addNestedPass<mlir::func::FuncOp>(
                   mlir::coral::createCoralAllocMultiCachePass(numSlots));
             },
             py::arg("pm"), py::arg("num_slots") = 2);
  passes.def("add_coral_elementwise_fusion",
             [](mlir::PassManager &pm, int64_t tileM, int64_t tileN) {
               pm.addNestedPass<mlir::func::FuncOp>(
                   mlir::coral::createCoralElementwiseFusionPass(tileM, tileN));
             },
             py::arg("pm"), py::arg("tile_m") = 16, py::arg("tile_n") = 16);
  passes.def("add_coral_dtcm_tiling",
             [](mlir::PassManager &pm, int64_t dtcmBudgetBytes,
                int64_t rvvVlenBits, bool doubleBuffered) {
               pm.addNestedPass<mlir::func::FuncOp>(
                   mlir::coral::createCoralDTCMTilingPass(
                       dtcmBudgetBytes, rvvVlenBits, doubleBuffered));
             },
             py::arg("pm"), py::arg("dtcm_budget_bytes") = 24 * 1024,
             py::arg("rvv_vlen_bits") = 128, py::arg("double_buffered") = false);
  passes.def("add_coral_zvt_packing",
             [](mlir::PassManager &pm, int64_t innerM, int64_t innerN,
                int64_t innerK) {
               pm.addNestedPass<mlir::func::FuncOp>(
                   mlir::coral::createCoralZvtPackingPass(
                       innerM, innerN, innerK));
             },
             py::arg("pm"), py::arg("inner_m") = 16, py::arg("inner_n") = 16,
             py::arg("inner_k") = 4);
  passes.def("add_coral_loop_interchange", [](mlir::PassManager &pm) {
    pm.addNestedPass<mlir::func::FuncOp>(
        mlir::coral::createCoralLoopInterchangePass());
  });
  passes.def("add_coral_static_memory_planner",
             [](mlir::PassManager &pm, int64_t dtcmBudgetBytes) {
               pm.addNestedPass<mlir::func::FuncOp>(
                   mlir::coral::createCoralStaticMemoryPlannerPass(
                       dtcmBudgetBytes));
             },
             py::arg("pm"), py::arg("dtcm_budget_bytes") = 24 * 1024);
  passes.def("add_coral_software_pipelining", [](mlir::PassManager &pm) {
    pm.addNestedPass<mlir::func::FuncOp>(
        mlir::coral::createCoralSoftwarePipeliningPass());
  });
  // ModuleOp-scoped kernel_entry wrapper & inlining pass
  passes.def("add_coral_kernel_entry",
             [](mlir::PassManager &pm, std::string targetKernelName,
                bool withContext) {
               pm.addPass(mlir::coral::createCoralKernelEntryPass(
                   std::move(targetKernelName), withContext));
             },
             py::arg("pm"), py::arg("target_kernel_name") = "",
             py::arg("with_context") = true);

  passes.def("add_coral_opt_pipeline",
             [](mlir::PassManager &pm, int64_t dtcmBudgetBytes,
                int64_t rvvVlenBits, bool enableKernelEntry) {
               auto &fpm = pm.nest<mlir::func::FuncOp>();
               fpm.addPass(mlir::coral::createCoralQdqFusionPass());
               fpm.addPass(mlir::coral::createCoralElementwiseFusionPass(16, 16));
               fpm.addPass(mlir::coral::createCoralDTCMTilingPass(
                   dtcmBudgetBytes, rvvVlenBits, false));
               fpm.addPass(mlir::coral::createCoralZvtPackingPass(16, 16, 4));
               fpm.addPass(mlir::coral::createCoralLoopInterchangePass());
               fpm.addPass(mlir::coral::createCoralLoopPtrCarryPass());
               fpm.addPass(mlir::coral::createCoralSinkI1ProducersPass());
               fpm.addPass(mlir::coral::createCoralStaticMemoryPlannerPass(
                   dtcmBudgetBytes));
               fpm.addPass(mlir::coral::createCoralSoftwarePipeliningPass());
               if (enableKernelEntry)
                 pm.addPass(mlir::coral::createCoralKernelEntryPass("", true));
             },
             py::arg("pm"), py::arg("dtcm_budget_bytes") = 24 * 1024,
             py::arg("rvv_vlen_bits") = 128,
             py::arg("enable_kernel_entry") = false);

  // End-to-end optimized Mid-End Structured Pipeline:
  //   TTIR -> tts (make_tptr/load/store) + linalg.generic
  //        -> StructuredToMemref -> Canonicalize/CSE
  //        -> CoralOpt (QDQ / ElementwiseFusion / DTCMTiling / ZvtPacking / LoopInterchange)
  //        -> Canonicalize/CSE -> OneShotBufferize
  //        -> CoralStaticMemoryPlanner -> CoralSoftwarePipelining
  //        -> StandardLLVM (32-bit index) -> BarePtr Coral ABI wrapper
  passes.def("add_coral_linalg_to_tile", [](mlir::PassManager &pm) {
    pm.addPass(mlir::coral::createLinalgToCoralTilePass());
  });
  passes.def("add_coral_tile_to_device_call", [](mlir::PassManager &pm) {
    pm.addPass(mlir::coral::createCoralTileToDeviceCallPass());
  });
  passes.def("add_coral_zvt_intrinsics", [](mlir::PassManager &pm) {
    pm.addPass(mlir::coral::createCoralZvtIntrinsicsPass());
  });
  passes.def("add_coral_reduce_to_rvv",
             [](mlir::PassManager &pm, int64_t vlenBits, int64_t lmul, int64_t numAcc) {
               pm.addNestedPass<mlir::func::FuncOp>(
                   mlir::coral::createCoralReduceToRvvPass(vlenBits, lmul, numAcc));
             },
             py::arg("pm"), py::arg("vlen_bits") = 128,
             py::arg("lmul") = 2, py::arg("num_acc") = 1);
  passes.def("add_coral_rvv_intrinsics",
             [](mlir::PassManager &pm, int64_t lmul) {
               pm.addPass(mlir::coral::createCoralRvvIntrinsicsPass(lmul));
             },
             py::arg("pm"), py::arg("lmul") = 1);
  passes.def("add_coral_vector_to_rvv_llvm",
             [](mlir::PassManager &pm, unsigned vlenBits, bool useScalable,
                int64_t lmul, bool fastMathReduce) {
               mlir::coral::addCoralVectorToRVVLLVM(
                   pm, vlenBits, useScalable, lmul, fastMathReduce);
             },
             py::arg("pm"), py::arg("vlen_bits") = 128,
             py::arg("use_scalable") = false,
             py::arg("lmul") = 1,
             py::arg("fast_math_reduce") = false);
  passes.def("add_coral_triton_to_structured", [](mlir::PassManager &pm) {
    pm.addPass(mlir::tts::createTritonToStructuredPass());
  });
  passes.def("add_coral_structured_to_memref", [](mlir::PassManager &pm) {
    pm.addNestedPass<mlir::func::FuncOp>(mlir::tts::createStructuredToMemrefPass());
  });
  passes.def("add_coral_structured_pipeline",
             [](mlir::PassManager &pm, int64_t dtcmBudgetBytes,
                int64_t rvvVlenBits, bool enableZvt) {
               pm.addPass(mlir::tts::createTritonToStructuredPass());
               pm.addNestedPass<mlir::func::FuncOp>(
                   mlir::tts::createStructuredToMemrefPass());
               pm.addPass(mlir::createCanonicalizerPass());
               pm.addPass(mlir::createCSEPass());
               {
                 auto &fpm = pm.nest<mlir::func::FuncOp>();
                 fpm.addPass(mlir::coral::createCoralQdqFusionPass());
                 fpm.addPass(mlir::coral::createCoralElementwiseFusionPass(16, 16));
                 fpm.addPass(mlir::coral::createCoralDTCMTilingPass(
                     dtcmBudgetBytes, rvvVlenBits, false));
                 fpm.addPass(mlir::coral::createCoralZvtPackingPass(16, 16, 4));
                 fpm.addPass(mlir::coral::createCoralLoopInterchangePass());
               }
               pm.addPass(mlir::createCanonicalizerPass());
               pm.addPass(mlir::createCSEPass());
               addCoralMidEndSliceFusion(pm);
               pm.addPass(mlir::createCanonicalizerPass());
               pm.addPass(mlir::createCSEPass());
               addCoralBufferize(pm);
               if (enableZvt) {
                 pm.addPass(mlir::coral::createLinalgToCoralTilePass());
                 pm.addPass(mlir::coral::createCoralTileToDeviceCallPass());
               }
               {
                 auto &fpm = pm.nest<mlir::func::FuncOp>();
                 fpm.addPass(mlir::coral::createCoralStaticMemoryPlannerPass(
                     dtcmBudgetBytes));
                 fpm.addPass(mlir::coral::createCoralSoftwarePipeliningPass());
               }
               addCoralStandardLLVM(pm);
               pm.addPass(mlir::tts::createCoralBarePtrWrapperPass());
             },
             py::arg("pm"), py::arg("dtcm_budget_bytes") = 24 * 1024,
             py::arg("rvv_vlen_bits") = 128,
             py::arg("enable_zvt") = false);
}

#include "TritonCoralToLLVM/TritonCoralToLLVM.h"

#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/LoweringOptions.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/IR/DataLayout.h"

#include "TritonCoralToLLVM/BlockLowering.h"

#include <cstdlib>
#include <optional>
#include <utility>

namespace mlir::triton::coral {
#define GEN_PASS_DEF_CONVERTTRITONCORALTOLLVM
#include "TritonCoralToLLVM/Passes.h.inc"

namespace tt = mlir::triton;

namespace {
// This matches the locked Coral SDK for riscv32-unknown-elf, ILP32.
// 锁定Coral SDK的RV32 ILP32三元组与数据布局
constexpr llvm::StringLiteral coralTriple = "riscv32-unknown-unknown-elf";
constexpr llvm::StringLiteral coralDataLayout = "e-m:e-p:32:32-i64:64-n32-S128";

// 判断一个类型是不是RV32IMF标量阶段支持的“纯标量值类型”
// - i1(布尔/掩码)、i8/i16/i32/i64(整数)、f32(RV32F单精度浮点)
bool isSupportedScalarType(Type type) {
  if (auto intTy = dyn_cast<IntegerType>(type)) {
    unsigned width = intTy.getWidth();
    return width == 1 || width == 8 || width == 16 || width == 32 || width == 64;
  }
  return type.isF32() || type.isF16() || type.isBF16();
}

// 指向受支持的标量全局地址空间指针(例如：!tt.ptr<i32>、!tt.ptr<f32>、
// !tt.ptr<i8>)
bool isGlobalScalarPointer(Type type) {
  auto pointer = dyn_cast<tt::PointerType>(type);
  return pointer && pointer.getAddressSpace() == tt::PtrAddrSpace::Global &&
         isSupportedScalarType(pointer.getPointeeType());
}

// 将公开 void tt.func降级位llvm.func
struct FuncLowering : OpConversionPattern<tt::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::FuncOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.isPublic() || op.isExternal() || !op.getResultTypes().empty())
      return rewriter.notifyMatchFailure(op, "expected a public void kernel");

    const auto &converter = *getTypeConverter<LLVMTypeConverter>();
    // The standard conversion rewrites the signature and moves the body.
    // 上游辅助函数按converter重写函数签名，并把函数体搬移进新的llvm.func
    auto function = convertFuncOpToLLVMFuncOp(op, rewriter, converter);

    if (failed(function))
      return failure();

    rewriter.eraseOp(op);
    return success();
  }
};

// 将空返回 tt.return 降级位 llvm.return
// Ch06: 消解 BlockRvvLowering 产生的 !tt.ptr -> !llvm.ptr 临时类型桥接
// Ch08/04-dropout: 标量指针 tt.bitcast 在不透明 !llvm.ptr 下为零开销透传
struct ScalarBitcastLowering : OpConversionPattern<tt::BitcastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::BitcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type srcTy = op.getSrc().getType(), dstTy = op.getResult().getType();
    if (isa<tt::PointerType>(srcTy) && isa<tt::PointerType>(dstTy)) {
      rewriter.replaceOp(op, adaptor.getSrc());
      return success();
    }
    if (srcTy.isIntOrFloat() && dstTy.isIntOrFloat() &&
        srcTy.getIntOrFloatBitWidth() == dstTy.getIntOrFloatBitWidth()) {
      rewriter.replaceOpWithNewOp<LLVM::BitcastOp>(op, dstTy, adaptor.getSrc());
      return success();
    }
    return rewriter.notifyMatchFailure(op, "unsupported bitcast type pair");
  }
};

struct BridgeCastLowering : OpConversionPattern<UnrealizedConversionCastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(UnrealizedConversionCastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.getNumOperands() != 1 || op.getNumResults() != 1)
      return failure();
    Type resTy = this->getTypeConverter()->convertType(op.getResult(0).getType());
    if (adaptor.getInputs()[0].getType() != resTy)
      return failure();
    rewriter.replaceOp(op, adaptor.getInputs()[0]);
    return success();
  }
};

static LLVM::LLVMFuncOp getOrDeclareLibm(ModuleOp mod, ConversionPatternRewriter &rewriter,
                                         StringRef sym, Type retTy, ArrayRef<Type> argTys) {
  if (auto existing = mod.lookupSymbol<LLVM::LLVMFuncOp>(sym))
    return existing;
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPointToStart(mod.getBody());
  auto fnTy = LLVM::LLVMFunctionType::get(retTy, argTys, /*isVarArg=*/false);
  return LLVM::LLVMFuncOp::create(rewriter, mod.getLoc(), sym, fnTy);
}

template <typename MathOp>
struct MathToCoralLibmLowering : OpConversionPattern<MathOp> {
  StringRef sym;
  MathToCoralLibmLowering(const LLVMTypeConverter &tc, MLIRContext *ctx, StringRef s)
      : OpConversionPattern<MathOp>(tc, ctx), sym(s) {}
  using typename OpConversionPattern<MathOp>::OpAdaptor;

  LogicalResult matchAndRewrite(MathOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Type resTy = op.getType();
    if (!resTy.isF32())
      return rewriter.notifyMatchFailure(op, "Coral libm only supports f32");
    auto mod = op->template getParentOfType<ModuleOp>();
    SmallVector<Type> argTys;
    for (Value a : adaptor.getOperands())
      argTys.push_back(a.getType());
    auto fn = getOrDeclareLibm(mod, rewriter, sym, resTy, argTys);
    rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, fn, adaptor.getOperands());
    return success();
  }
};

struct ExternElemLowering : OpConversionPattern<tt::ExternElementwiseOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(tt::ExternElementwiseOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Type resTy = this->getTypeConverter()->convertType(op.getType());
    auto mod = op->getParentOfType<ModuleOp>();
    SmallVector<Type> argTys;
    for (Value a : adaptor.getOperands())
      argTys.push_back(a.getType());
    auto fn = getOrDeclareLibm(mod, rewriter, op.getSymbol(), resTy, argTys);
    rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, fn, adaptor.getOperands());
    return success();
  }
};

struct ReturnLowering : OpConversionPattern<tt::ReturnOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::ReturnOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!adaptor.getOperands().empty())
      return rewriter.notifyMatchFailure(op, "expected a void return");

    rewriter.replaceOpWithNewOp<LLVM::ReturnOp>(op, ValueRange{});
    return success();
  }
};

// 将标量指针偏移tt.addptr(%ptr, %offset)改写为llvm.getelementptr
struct AddPtrLowering : OpConversionPattern<tt::AddPtrOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::AddPtrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // 必须从原始 op.getPtr() 读取带元素类型的!tt.ptr<T>
    // 因为adaptor.getPtr() 已经是不透明指针!llvm.ptr，不包含元素宽度信息
    auto ptrType = dyn_cast<tt::PointerType>(op.getPtr().getType());
    if (!isGlobalScalarPointer(ptrType))
      return rewriter.notifyMatchFailure(op,
                                         "expected a global scalar pointer");

    // 偏移量必须是标量整数(如i32/i64), 不接受张量偏移
    if (!isa<IntegerType>(op.getOffset().getType()))
      return rewriter.notifyMatchFailure(op,
                                         "expected a scalar integer offset");

    // 把元素类型如(i32 / f32 / i8) 映射为LLVM类型传给GEP
    // 让 GEP 自动按 offset * sizeof(elemType)计算字节地址
    Type elemType = getTypeConverter()->convertType(ptrType.getPointeeType());
    if (!elemType)
      return failure();

    rewriter.replaceOpWithNewOp<LLVM::GEPOp>(op, adaptor.getPtr().getType(),
                                             elemType, adaptor.getPtr(),
                                             ValueRange{adaptor.getOffset()});

    return success();
  }
};

// 标量LoadLowering(同时支持多类型、无mask与带mask/other)
struct LoadLowering : OpConversionPattern<tt::LoadOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isGlobalScalarPointer(op.getPtr().getType()))
      return rewriter.notifyMatchFailure(op, "expected a global scalar i32 pointer");
    if (op.getCachePolicy() || op.getIsVolatile())
      return rewriter.notifyMatchFailure(op, "unsupported Coral scalar load options");

    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    if (!resultType)
      return failure();

    // 路径A: 无mask,直接转llvm.load
    if (!op.getMask()) {
      rewriter.replaceOpWithNewOp<LLVM::LoadOp>(
          op, resultType, adaptor.getPtr(), /*aligment=*/1);
      return success();
    }

    // 路径B: 带mask, 必须把llvm.load放进scf.if的then分支保护起来
    // 绝不能"先无条件load再用select选other",否则mask=0时会解引用非法地址导致崩溃
    Location loc = op.getLoc();
    Value mask = adaptor.getMask();
    Value fallback = adaptor.getOther();

    auto ifOp = scf::IfOp::create(rewriter, loc, TypeRange{resultType}, mask,
                                  /*withElseRegion=*/true);
    {
      // then分支： 只有mask为真时才真正访问内存
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
      Value loaded = LLVM::LoadOp::create(rewriter, loc, resultType,
                                          adaptor.getPtr(), /*alignment=*/1);
      scf::YieldOp::create(rewriter, loc, ValueRange{loaded});
    }
    {
      // else 分支： 不碰内存，直接产出other
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&ifOp.getElseRegion().front());
      if (!fallback)
        fallback = LLVM::ZeroOp::create(rewriter, loc, resultType);
      scf::YieldOp::create(rewriter, loc, ValueRange{fallback});
    }

    // 用scf.if的结果替换原tt.load；
    // 同轮的SCFToControlFlow会把scf.if继续降成llvm.cond_br
    rewriter.replaceOp(op, ifOp.getResults());
    return success();
  }
};

// 无掩码标量i32写(tt.store -> llvm.store), 同时支持多类型，无mask和带mask
struct StoreLowering : OpConversionPattern<tt::StoreOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isGlobalScalarPointer(op.getPtr().getType()))
      return rewriter.notifyMatchFailure(op, "expected a global scalar i32 pointer");
    if (op.getCachePolicy() || op.getIgnoreCta())
      return rewriter.notifyMatchFailure(op, "unsupported Coral scalar store options");

    // 路径A: 无mask, 完全沿用2.2的直接llvm.store
    if (!op.getMask()) {
      rewriter.replaceOpWithNewOp<LLVM::StoreOp>(
          op, adaptor.getValue(), adaptor.getPtr(), /*alignment*/ 1);
      return success();
    }

    // 路径B : 带mask, 只在真分支执行llvm.store(无返回值、 无需else分支)
    Location loc = op.getLoc();
    // 只创建then block 先注册父if,再插入子操作，最后显示添加yield
    auto ifOp = scf::IfOp::create(rewriter, loc, TypeRange{}, adaptor.getMask(),
              /*addThenBlock=*/true, /*withElseRegion=*/false);
    {
      OpBuilder::InsertionGuard guard(rewriter);
      // 无结果 scf.if 默认自带空的scf.yield, 把strore插在它前面即可
      rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
      LLVM::StoreOp::create(rewriter, loc, adaptor.getValue(), adaptor.getPtr(),
                            /*alignment=*/1);
      scf::YieldOp::create(rewriter, loc);
    }

    rewriter.eraseOp(op);
    return success();
  }
};

// 检查某个Op的全部输入与输出类型是否都在本阶段支持的纯标量范围内
bool hasOnlySupportedScalarTypes(Operation *op) {
  const char *enableRvv = std::getenv("CORAL_ENABLE_RVV");
  const bool allowRvvVec = enableRvv && enableRvv[0] == '1';
  auto isLegalType = [allowRvvVec](Type t) {
    if (allowRvvVec) {
      if (auto vt = dyn_cast<VectorType>(t)) {
        return vt.getRank() == 1 && !vt.isScalable() &&
               isSupportedScalarType(vt.getElementType());
      }
    }
    return isSupportedScalarType(t) || isGlobalScalarPointer(t) || t.isIndex();
  };

  return llvm::all_of(op->getOperandTypes(), isLegalType) &&
         llvm::all_of(op->getResultTypes(), isLegalType);
}

// 预检整份module的arith与math操作：
// - arith: 放宽到全部标量算术/比较/选择/转换，
// 任要求addi无溢出标志(保留回绕语义)；
// - math : 只开放么能直接降成LLVM intrinsic / RV32F 硬件指令(如fsqrt.s)的操作，
LogicalResult verifyScalarArithmeticAndMath(ModuleOp module) {
  WalkResult walk = module.walk([](Operation *op) {
    StringRef dialect = op->getName().getDialectNamespace();

    if (dialect == arith::ArithDialect::getDialectNamespace()) {
      if (!hasOnlySupportedScalarTypes(op)) {
        op->emitOpError("Coral scalar pass only supports i1/i8/i16/i32/i64/f32 "
                        "scalar arith ops");
        return WalkResult::interrupt();
      }
      if (auto add = dyn_cast<arith::AddIOp>(op)) {
        if (add.getOverflowFlags() != arith::IntegerOverflowFlags::none) {
          op->emitOpError(
              "Coral scalar addi requires wrap-around (no nsw/nuw flags)");
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    }

    if (dialect == math::MathDialect::getDialectNamespace()) {
      if (!hasOnlySupportedScalarTypes(op)) {
        op->emitOpError("Coral scalar math only supports scalar types");
        return WalkResult::interrupt();
      }
      bool isSupportedMath = isa<math::AbsIOp, math::AbsFOp, math::SqrtOp,
                                 math::RsqrtOp, math::CbrtOp, math::PowFOp,
                                 math::CopySignOp, math::FmaOp,
                                 math::ExpOp, math::Exp2Op, math::ExpM1Op,
                                 math::LogOp, math::Log2Op, math::Log10Op, math::Log1pOp,
                                 math::TanhOp, math::SinhOp, math::CoshOp,
                                 math::ErfOp, math::ErfcOp,
                                 math::SinOp, math::CosOp, math::TanOp,
                                 math::AsinOp, math::AcosOp, math::AtanOp, math::Atan2Op,
                                 math::AsinhOp, math::AcoshOp, math::AtanhOp,
                                 math::FloorOp, math::CeilOp, math::TruncOp, math::RoundOp>(op);
      if (!isSupportedMath) {
        op->emitOpError("unsupported math op in Coral libm lowering");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    }
    return WalkResult::advance();
  });
  return walk.wasInterrupted() ? failure() : success();
}

// 前置步骤： 在执行Dialect Conversion之前，为每个公开void kernel的末尾追加
// 一个隐藏的ABI context参数(类型先写!tt.ptr<i32>, 后续LLVMTypeConverter会自动转成!llvm.ptr)
// 好处：
// 1. 与entry_codegen.py(with_context=True)传入的最后一个参数`const NckernelArgs *arg` 严格对齐
// 2. 彻底避免ContextFieldLowering 与 FuncLowering之间遍历顺序竞态
LogicalResult appendAbiContextArgument(ModuleOp module) {
  MLIRContext *ctx = module.getContext();
  auto ctxPtrTy = tt::PointerType::get(IntegerType::get(ctx, 32), tt::PtrAddrSpace::Global);
  for(tt::FuncOp func : module.getOps<tt::FuncOp>()) {
    if(!func.isPublic() || func.isExternal() || !func.getResultTypes().empty())
      continue;
    if(failed(func.insertArgument(func.getNumArguments(), ctxPtrTy,
              DictionaryAttr{}, func.getLoc())))
      return failure();
  }
  return success();
}

// 把tt.get_program_id(firstWord=2)和tt.get_num_programs(firstWord=5)
// 映射为从隐藏ABI context指针按32字偏移读取的llvm.load
// 
// 偏移对照(见1.2节NcKernelArgs 结构体)：
// word 0 (byte 0): abi
// word 1 (byte 4): size
// word 2..4(byte 8..16): program_id[0..2] --> firstWord = 2
// word 5..7(byte 20..28): grid[0..2]      --> firstWord = 5
template <typename Op, int firstWord>
struct ContextFieldLowering : OpConversionPattern<Op> {
  using OpConversionPattern<Op>::OpConversionPattern;
  using typename OpConversionPattern<Op>::OpAdaptor;

  LogicalResult 
  matchAndRewrite(Op op, OpAdaptor, 
                  ConversionPatternRewriter &rewriter) const override {
    // 使用FunctionOpInterface向上查找外层函数：
    // 1) 即使tl.program_id() 写在if/for循环内部也能正确找到函数;
    // 2) 同时兼容尚未转换的tt.func和已转换的llvm.func
    auto func = op->template getParentOfType<FunctionOpInterface>();
    if(!func || func.getFunctionBody().empty())
      return rewriter.notifyMatchFailure(op, "expected op inside a function");

    Block &entryBlock = func.getFunctionBody().front();
    if(entryBlock.getNumArguments() == 0)
      return rewriter.notifyMatchFailure(op, "missing ABI context argument");
    Value context = entryBlock.getArguments().back();

    // 校验坐标轴： Triton逻辑Grid仅包含x(0), y(1), z(2)
    const int axis = static_cast<int>(op.getAxis());
    if(axis < 0 || axis > 2)
      return rewriter.notifyMatchFailure(op, "expected axis in [0, 2]");
    
    auto i32 = rewriter.getI32Type();
    auto llvmPtrTy = LLVM::LLVMPointerType::get(rewriter.getContext());

    // 若外层tt.func尚未FuncLowering改写，context乃是!tt.ptr<i32>;
    // 通过标准TypeConverter::materializeTargetConversion桥接为!llvm.ptr
    // Dialect Conversion 结束时会自动消解临时类型转换
    if(!isa<LLVM::LLVMPointerType>(context.getType())) {
      context = this->getTypeConverter()->materializeTargetConversion(
        rewriter, op.getLoc(), llvmPtrTy, context);
      if(!context)
        return failure();
    }

    // 生辰llvm.getelementptr %ctx[firstWord + axis] (按i32步长自动乘4字节)，
    // 再按4字节对齐读取对应的uint32_t 字段(NckernelArgs保证4字节对齐)
    auto addr = LLVM::GEPOp::create(rewriter, op.getLoc(), llvmPtrTy, i32, context,
                                    ArrayRef<LLVM::GEPArg>{firstWord + axis});
    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, i32, addr.getResult(), /*alignment*/4);
    return success();
  }
};

// ttir 算术转换为标准的llvm ir
struct ConvertTritonCoralToLLVM
    : impl::ConvertTritonCoralToLLVMBase<ConvertTritonCoralToLLVM> {
  void runOnOperation() override {
    MLIRContext &context = getContext();
    ModuleOp module = getOperation();

    // Ch06: 开启 CORAL_ENABLE_RVV=1 时优先走 RVV 1.0 (vector<4xT>) 向量化，
    // 否则沿用 Ch03.1 标量化 BlockLowering（便于同二进制对比 cycles/insns）。
    const char *enableRvv = std::getenv("CORAL_ENABLE_RVV");
    if (enableRvv && enableRvv[0] == '1') {
      (void)vectorize1DBlocksRvv(module);
    }
    if (failed(scalarize1DBlocks(module))) {
      signalPassFailure();
      return;
    }

    // 标量范围预检
    if (failed(verifyScalarArithmeticAndMath(module))) {
      signalPassFailure();
      return;
    }

    // 为所有公开kernel追加隐藏ABI context指针参数
    if (failed(appendAbiContextArgument(module))) {
      signalPassFailure();
      return;
    }

    // 绑定RV32 DataLayout 并强制index位宽为32位
    // 防止循环计数或步长被MLIR默认降成64位i64
    LowerToLLVMOptions options(&context);
    options.dataLayout = llvm::DataLayout(coralDataLayout);
    options.overrideIndexBitwidth(32);
    LLVMTypeConverter converter(&context, options);

    // 全局受支持标量指针统一降成不透明!llvm.ptr
    converter.addConversion([](tt::PointerType type) -> std::optional<Type> {
      if (!isGlobalScalarPointer(type))
        return std::nullopt;
      return LLVM::LLVMPointerType::get(type.getContext());
    });

    // 把全部方言标位非法：tt\arith\math\scf\cf\ub必须全部降成llvm方言
    LLVMConversionTarget target(context);
    target.addLegalOp<ModuleOp>();
    target.addDynamicallyLegalOp<UnrealizedConversionCastOp>(
        [](UnrealizedConversionCastOp op) {
          if (op.getNumOperands() != 1 || op.getNumResults() != 1)
            return true;
          Type a = op.getOperand(0).getType(), b = op.getResult(0).getType();
          bool ptrBridge = (isa<tt::PointerType>(a) && isa<LLVM::LLVMPointerType>(b)) ||
                           (isa<LLVM::LLVMPointerType>(a) && isa<tt::PointerType>(b));
          return !ptrBridge;
        });
    target.addIllegalDialect<tt::TritonDialect, arith::ArithDialect,
                             math::MathDialect, scf::SCFDialect,
                             cf::ControlFlowDialect, ub::UBDialect>();

    // 注册全部标量与控制流转换Pattern
    RewritePatternSet patterns(&context);
    patterns.add<FuncLowering, ReturnLowering, AddPtrLowering, LoadLowering,
                 StoreLowering, ScalarBitcastLowering, BridgeCastLowering>(converter, &context);
    // 注册逻辑坐标与Grid尺寸降级规则
    patterns.add<ContextFieldLowering<tt::GetProgramIdOp, 2>,
                 ContextFieldLowering<tt::GetNumProgramsOp, 5>,
                 ExternElemLowering>(converter, &context);
    patterns.add<MathToCoralLibmLowering<math::ExpOp>>(converter, &context, "expf");
    patterns.add<MathToCoralLibmLowering<math::Exp2Op>>(converter, &context, "exp2f");
    patterns.add<MathToCoralLibmLowering<math::LogOp>>(converter, &context, "logf");
    patterns.add<MathToCoralLibmLowering<math::Log2Op>>(converter, &context, "log2f");
    patterns.add<MathToCoralLibmLowering<math::TanhOp>>(converter, &context, "tanhf");
    patterns.add<MathToCoralLibmLowering<math::ErfOp>>(converter, &context, "erff");
    patterns.add<MathToCoralLibmLowering<math::SinOp>>(converter, &context, "sinf");
    patterns.add<MathToCoralLibmLowering<math::CosOp>>(converter, &context, "cosf");
    patterns.add<MathToCoralLibmLowering<math::RsqrtOp>>(converter, &context, "__coral_rsqrt_f32");
    patterns.add<MathToCoralLibmLowering<math::FloorOp>>(converter, &context, "floorf");
    patterns.add<MathToCoralLibmLowering<math::CeilOp>>(converter, &context, "ceilf");
    patterns.add<MathToCoralLibmLowering<math::ExpM1Op>>(converter, &context, "expm1f");
    patterns.add<MathToCoralLibmLowering<math::Log10Op>>(converter, &context, "log10f");
    patterns.add<MathToCoralLibmLowering<math::Log1pOp>>(converter, &context, "log1pf");
    patterns.add<MathToCoralLibmLowering<math::SinhOp>>(converter, &context, "sinhf");
    patterns.add<MathToCoralLibmLowering<math::CoshOp>>(converter, &context, "coshf");
    patterns.add<MathToCoralLibmLowering<math::ErfcOp>>(converter, &context, "erfcf");
    patterns.add<MathToCoralLibmLowering<math::TanOp>>(converter, &context, "tanf");
    patterns.add<MathToCoralLibmLowering<math::AsinOp>>(converter, &context, "asinf");
    patterns.add<MathToCoralLibmLowering<math::AcosOp>>(converter, &context, "acosf");
    patterns.add<MathToCoralLibmLowering<math::AtanOp>>(converter, &context, "atanf");
    patterns.add<MathToCoralLibmLowering<math::Atan2Op>>(converter, &context, "atan2f");
    patterns.add<MathToCoralLibmLowering<math::AsinhOp>>(converter, &context, "asinhf");
    patterns.add<MathToCoralLibmLowering<math::AcoshOp>>(converter, &context, "acoshf");
    patterns.add<MathToCoralLibmLowering<math::AtanhOp>>(converter, &context, "atanhf");
    patterns.add<MathToCoralLibmLowering<math::CbrtOp>>(converter, &context, "cbrtf");
    patterns.add<MathToCoralLibmLowering<math::PowFOp>>(converter, &context, "powf");
    patterns.add<MathToCoralLibmLowering<math::TruncOp>>(converter, &context, "truncf");
    patterns.add<MathToCoralLibmLowering<math::RoundOp>>(converter, &context, "roundf");
    patterns.add<MathToCoralLibmLowering<arith::RemFOp>>(converter, &context, "fmodf");
    arith::populateArithToLLVMConversionPatterns(converter, patterns);
    populateMathToLLVMConversionPatterns(converter, patterns);
    populateSCFToControlFlowConversionPatterns(patterns);
    cf::populateControlFlowToLLVMConversionPatterns(converter, patterns);
    // 处理Triton动态循环前端产生的ub.poison(降成llvm.mlir.poison)
    ub::populateUBToLLVMConversionPatterns(converter, patterns);

    if (failed(applyFullConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
      return;
    }

    // Ch06: 消解已转为相同类型 (如 !llvm.ptr -> !llvm.ptr) 的临时 UnrealizedConversionCastOp
    SmallVector<UnrealizedConversionCastOp> deadCasts;
    module.walk([&](UnrealizedConversionCastOp cast) {
      if (cast.getNumOperands() == 1 && cast.getNumResults() == 1 &&
          cast.getOperand(0).getType() == cast.getResult(0).getType()) {
        cast.getResult(0).replaceAllUsesWith(cast.getOperand(0));
        deadCasts.push_back(cast);
      }
    });
    for (auto cast : deadCasts)
      cast.erase();

    // 写回RV32 target triple 与 data layout, 供后续llvm.to_module()导出文本IR
    StringAttr triple = StringAttr::get(&context, coralTriple);
    StringAttr layout = StringAttr::get(&context, coralDataLayout);
    module->setAttr(LLVM::LLVMDialect::getTargetTripleAttrName(), triple);
    module->setAttr(LLVM::LLVMDialect::getDataLayoutAttrName(), layout);
  }
};

} // namespace

} // namespace mlir::triton::coral

#include "TritonCoralToLLVM/BlockLowering.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"

#include "triton/Dialect/Triton/IR/Dialect.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include <cstdint>
#include <optional>

namespace mlir::triton::coral {

namespace tt = mlir::triton;

namespace {

// 检查张量类型是否为支持的一维静态形壮tensor<BLOCK X Elem>:
// 必须满足 1 <= BLOCK <= 1024 且为2的幂；超限或高维度张量在编译期直接拒绝
constexpr int64_t kMaxCoral1DBlock = 1024;

static std::optional<int64_t> get1DStaticLen(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if(!tensor || tensor.getRank() != 1 || !tensor.hasStaticShape() || tensor.getEncoding())
    return std::nullopt;
  int64_t len = tensor.getDimSize(0);
  if(len <= 0 || len > kMaxCoral1DBlock || (len & (len - 1)) != 0)
    return std::nullopt;
  return len;
}

// 检查单个Op是否属于本节支持的一维规则张量操作，并统一所有张量长度 == blocklen
static bool isSupported1DTensorOp(Operation *op, int64_t &blockLen) {
  bool hasTensor = false;
  auto checkType = [&](Type ty) -> bool {
    if(!isa<RankedTensorType>(ty))
      return true;
    hasTensor = true;
    auto len = get1DStaticLen(ty);
    if(!len)
      return false;
    if(blockLen < 0)
      blockLen = *len;
    return *len == blockLen;
  };

  if (!llvm::all_of(op->getOperandTypes(), checkType) || 
      !llvm::all_of(op->getResultTypes(), checkType))
    return false;
  
  if(!hasTensor)
    return false;
  
  // 允许的一维张量算子白名单：
  // - 构造/广播：tt.make_range、 tt.splat、arith.constant(dense splat)
  // - 指针与访存： tt.addptr、tt.load(含mask/other)、tt.store(含mask)
  // - 逐元素算术/比较/选择: arith常见标量兼容操作
  if(isa<tt::MakeRangeOp, tt::SplatOp, tt::AddPtrOp, tt::LoadOp, tt::StoreOp,
         tt::BitcastOp, tt::MulhiUIOp>(op))
    return true;
  if(auto cst = dyn_cast<arith::ConstantOp>(op)) {
    auto dense = dyn_cast<DenseElementsAttr>(cst.getValue());
    return dense && dense.isSplat();
  }

  return isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp,
             arith::RemSIOp, arith::AndIOp, arith::OrIOp, arith::XOrIOp,
             arith::ShLIOp, arith::ShRSIOp, arith::ShRUIOp,
             arith::SIToFPOp, arith::UIToFPOp, arith::FPToSIOp, arith::FPToUIOp,
             arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp,
             arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
             arith::CmpIOp, arith::CmpFOp, arith::SelectOp>(op);
  
}

// 在一个tt.func内部执行一维张量到有界scf.for标量循环的改写
// 前置假设：单基本快内的直通一维快计算(所有张量共享一个BLOCK长度)
static LogicalResult scalarizeFunc(tt::FuncOp func) {
  if(!llvm::hasSingleElement(func.getBody()))
    return success(); // 含多基本块的标量控制流

  Block &entry = func.getBody().front();
  int64_t blockLen = -1;
  SmallVector<Operation *> tensorOps;

  // 第一遍扫描： 收集全部张量Op并确定他们共享同一静态BLOCK长度
  for(Operation &op : entry) {
    bool touchesTensor = 
      llvm::any_of(op.getOperandTypes(), [](Type t) { return isa<RankedTensorType>(t); }) || 
      llvm::any_of(op.getResultTypes(), [](Type t) { return isa<RankedTensorType>(t); });
    
    if(!touchesTensor)
      continue;
    if(!isSupported1DTensorOp(&op, blockLen))
      return op.emitOpError("unsupported tensor op in Chapter 3 1D block loweing"), failure();
    tensorOps.push_back(&op);
  }

  // 如果函数完全没有张量操作(纯标量kernel), 原样保留
  if(tensorOps.empty())
    return success();

  // Fix: never erase a tensor op whose result is still used inside a nested region (e.g. scf.for).
  for(Operation *op : tensorOps) {
    for(Operation *user : op->getUsers()) {
      if(user->getBlock() != &entry) {
        return op->emitOpError("tensor value is used inside a nested region; "
                               "loop/reduction lowering is required"), failure();
      }
    }
  }

  // 最后一条张量操作(通常是tt.store)的位置构造有界循环：
  // scf.for %lane = 0 to BLOCK step 1 : i32 { ... }
  // 循环体代表任意一个lane的标量执行逻辑，编译期只需构造一次
  Operation *anchor = tensorOps.back();
  Location loc = anchor->getLoc();
  OpBuilder builder(anchor);

  Type i32 = builder.getI32Type();
  Value zero = arith::ConstantIntOp::create(builder, loc, i32, 0);
  Value limit = arith::ConstantIntOp::create(builder, loc, i32, blockLen);
  Value step = arith::ConstantIntOp::create(builder, loc, i32, 1);
  auto loop = scf::ForOp::create(builder, loc, zero, limit, step);

  // 保存“原张量SSA值-> 当前lane对应的标量SSA值”映射表
  DenseMap<Value, Value> laneMap;
  auto mapValue = [&](Value v) -> Value {
    auto it = laneMap.find(v);
    return it != laneMap.end() ? it->second : v; // 标量值(如 pid * BLOCK 或基指针)直接复用
  };

  // 进入循环体(插在默认scf.yield之前)，按原拓扑顺序逐条构造标量版Op
  builder.setInsertionPoint(loop.getBody()->getTerminator());
  Value lane = loop.getInductionVar();

  for(Operation *op : tensorOps) {
    Location opLoc = op->getLoc();

    // 1. tt.make_range { start, end } -> start + lane(标量i32)
    if(auto range = dyn_cast<tt::MakeRangeOp>(op)) {
      Value val = lane;
      if (range.getStart() != 0) {
        Value start = arith::ConstantIntOp::create(builder, opLoc, i32, range.getStart());
        val = arith::AddIOp::create(builder, opLoc, start, lane);
      }

      laneMap[range.getResult()] = val;
      continue;
    }

    // 2. tt.splat %scalar -> 直接映射到原标量值，零开销消除广播
    if(auto splat = dyn_cast<tt::SplatOp>(op)) {
      laneMap[splat.getResult()] = mapValue(splat.getSrc());
      continue;
    }

    // 3. arith.constant dense<v> -> 标量arith.constant v
    if(auto cst = dyn_cast<arith::ConstantOp>(op)) {
      auto dense = cast<DenseElementsAttr>(cst.getValue());
      auto scalarAttr = dense.getSplatValue<TypedAttr>();
      auto scalarCst = arith::ConstantOp::create(builder, opLoc, scalarAttr);
      laneMap[cst.getResult()] = scalarCst.getResult();
      continue;
    }

    // 4. tt.addptr %ptr, %offs -> 标量tt.addptr %base, %off
    // 随后会被2.4节AddPtrLowering自动转为llvm.getelementptr!
    if(auto adaptr = dyn_cast<tt::AddPtrOp>(op)) {
      Value ptr = mapValue(adaptr.getPtr());
      Value off = mapValue(adaptr.getOffset());
      auto scalarAddptr = tt::AddPtrOp::create(builder, opLoc, ptr.getType(), ptr, off);
      laneMap[adaptr.getResult()] = scalarAddptr.getResult();
      continue;
    }

    // 4b. tt.bitcast %ptr -> 标量tt.bitcast (如 !tt.ptr<i1> -> !tt.ptr<i8>)
    if(auto bc = dyn_cast<tt::BitcastOp>(op)) {
      Value src = mapValue(bc.getSrc());
      Type resTy = bc.getResult().getType();
      if(auto rt = dyn_cast<RankedTensorType>(resTy))
        resTy = rt.getElementType();
      auto scalarBc = tt::BitcastOp::create(builder, opLoc, resTy, src);
      laneMap[bc.getResult()] = scalarBc.getResult();
      continue;
    }

    // 4c. tt.mulhiui %a, %b -> i64 无符号乘积高 32 位 (Philox RNG / 04-low-memory-dropout)
    if(auto mhi = dyn_cast<tt::MulhiUIOp>(op)) {
      Value a = mapValue(mhi.getX());
      Value b = mapValue(mhi.getY());
      Type i64 = builder.getI64Type();
      Value ea = arith::ExtUIOp::create(builder, opLoc, i64, a);
      Value eb = arith::ExtUIOp::create(builder, opLoc, i64, b);
      Value prod = arith::MulIOp::create(builder, opLoc, ea, eb);
      Value shift = arith::ConstantIntOp::create(builder, opLoc, i64, 32);
      Value hi = arith::ShRUIOp::create(builder, opLoc, prod, shift);
      Value res = arith::TruncIOp::create(builder, opLoc, i32, hi);
      laneMap[mhi.getResult()] = res;
      continue;
    }

    // 5. tt.load %ptrs[, %mask [, %other]] -> 标量tt.load
    // 随后会被2.4 节的LoadLowering自动包进scf.if, 绝不越界读
    if(auto load = dyn_cast<tt::LoadOp>(op)) {
      Value ptr = mapValue(load.getPtr());
      Value mask = load.getMask() ? mapValue(load.getMask()) : Value();
      Value other = load.getOther() ? mapValue(load.getOther()) : Value();
      auto scalarLoad = tt::LoadOp::create(
        builder, opLoc, ptr, mask, other,
        load.getCachePolicy().value_or(Attribute()), load.getIsVolatile());
      laneMap[load.getResult()] = scalarLoad.getResult();
      continue;
    }
    
    // 6. tt.store %ptrs, %vals [, %mask] -> 标量tt.store
    // 随后被storeLoweing自动包进scf.if保护写回
    if(auto store = dyn_cast<tt::StoreOp>(op)) {
      Value ptr = mapValue(store.getPtr());
      Value val = mapValue(store.getValue());
      Value mask = store.getMask() ? mapValue(store.getMask()) : Value();
      tt::StoreOp::create(builder, opLoc, ptr, val, mask,
                          store.getCachePolicy().value_or(Attribute()),
                          store.getIgnoreCta());
      continue;
    }

    // 7. 其余逐元素arith(addi/subi/muli/addf/cmpi/cmpf/select等)：
    // 通过OperationState按相同Op名与属性，把张量操作数/结果类型替换成标量元素类型
    OperationState state(opLoc, op->getName());
    for(Value operand : op->getOperands())
      state.addOperands(mapValue(operand));
    for(Type resTy : op->getResultTypes()) {
      auto tensorTy = dyn_cast<RankedTensorType>(resTy);
      state.addTypes(tensorTy ? tensorTy.getElementType() : resTy); 
    }

    state.addAttributes(op->getAttrs());
    Operation *scalarOp = builder.create(state);
    for(auto [oldRes, newRes] : llvm::zip(op->getResults(), scalarOp->getResults()))
      laneMap[oldRes] = newRes;
  }

  // 反向删除所有已被标量替换的旧张量Op(反向遍历保证先删使用、再删定义者)
  for (Operation *op : llvm::reverse(tensorOps))
    op->erase();

  return success();
}

} // namespace 

LogicalResult scalarize1DBlocks(ModuleOp module) {
  for(tt::FuncOp func : module.getOps<tt::FuncOp>()) {
    if(failed(scalarizeFunc(func)))
      return failure();
  }
  return success();
}

} // namespace mlir::triton::coral

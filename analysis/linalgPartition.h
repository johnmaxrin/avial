#pragma once

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "analysis/bodyWrites.h"
#include "includes/utils.h"

namespace mlir {
namespace dhir {

inline int64_t getOperandSliceDim(linalg::LinalgOp op, OpOperand &opd,
                                  int64_t dp) {
  AffineMap m = op.getMatchingIndexingMap(&opd);
  for (auto [i, r] : llvm::enumerate(m.getResults()))
    if (auto d = mlir::dyn_cast<AffineDimExpr>(r))
      if (d.getPosition() == static_cast<unsigned>(dp))
        return static_cast<int64_t>(i);
  return -1;
}

// Returns the loop dim to distribute, or -1 for a single unpartitioned task.
// An op whose body writes memory is not distributed: which part of the buffer
// each node would write is unknown, so it could not be communicated.
inline int64_t chooseParallelDim(linalg::LinalgOp op) {
  if (op.getNumDpsInits() == 0)
    return -1;
  if (!collectBodyWrites(op->getRegion(0)).empty())
    return -1;
  for (Type t : op->getOperandTypes())
    if (mlir::isa<TensorType>(t))
      return -1;

  AffineMap m0 = op.getMatchingIndexingMap(op.getDpsInitOperand(0));
  if (m0.getNumResults() == 0)
    return -1;
  auto e = mlir::dyn_cast<AffineDimExpr>(m0.getResult(0));
  if (!e)
    return -1;
  int64_t d = e.getPosition();

  auto iters = op.getIteratorTypesArray();
  auto ranges = op.getStaticLoopRanges();
  if (d >= static_cast<int64_t>(iters.size()) ||
      iters[d] != utils::IteratorType::parallel)
    return -1;
  if (ShapedType::isDynamic(ranges[d]) || ranges[d] < 2)
    return -1;

  for (OpOperand &opd : op->getOpOperands()) {
    AffineMap m = op.getMatchingIndexingMap(&opd);
    int count = 0;
    for (AffineExpr r : m.getResults()) {
      if (auto de = mlir::dyn_cast<AffineDimExpr>(r);
          de && de.getPosition() == static_cast<unsigned>(d))
        ++count;
      else if (r.isFunctionOfDim(d))
        return -1;
    }

    if (count > 1)
      return -1;

    int64_t sliceDim = getOperandSliceDim(op, opd, d);
    if (sliceDim > 0)
      return -1;
    if (op.isDpsInit(&opd) && sliceDim != 0)
      return -1;
  }
  return d;
}

// Whether the op's body reads none of its outputs and touches no memory, so
// that what it writes depends only on its inputs.
inline bool bodyIgnoresOutputsAndIsPure(linalg::LinalgOp op) {
  Block *body = op.getBlock();
  return llvm::all_of(body->getArguments().drop_front(op.getNumDpsInputs()),
                      [](BlockArgument arg) { return arg.use_empty(); }) &&
         llvm::all_of(body->without_terminator(),
                      [](Operation &o) { return isMemoryEffectFree(&o); });
}

// Pure initializers are not turned into tasks; they later run on every rank as
// non-task ops. That is fill, or an input-less map/generic whose body ignores
// its outs and touches no memory.
inline bool isPureInitLinalgOp(linalg::LinalgOp op) {
  if (isa<linalg::FillOp>(op))
    return true;
  if (op.getNumDpsInputs() != 0 || !isa<linalg::MapOp, linalg::GenericOp>(op))
    return false;
  return bodyIgnoresOutputsAndIsPure(op);
}

// Ops that read only constant globals (through views) are not turned into
// tasks either, so that their result is neither gathered nor broadcast: every
// rank computes it, as for a pure initializer. That is torch-mlir's transpose
// of a weight. The op must be outside loops, write buffers the function
// allocates, and its body must read none of its outputs and touch no memory.
inline bool isConstantInputLinalgOp(linalg::LinalgOp op) {
  if (op.getNumDpsInputs() == 0 || !op.hasPureBufferSemantics())
    return false;
  for (Operation *p = op->getParentOp(); p; p = p->getParentOp())
    if (isa<LoopLikeOpInterface>(p))
      return false;
  for (Value in : op.getDpsInputs()) {
    auto get = getUnderlyingMemRef(in).getDefiningOp<memref::GetGlobalOp>();
    if (!get)
      return false;
    auto global = SymbolTable::lookupNearestSymbolFrom<memref::GlobalOp>(
        get, get.getNameAttr());
    if (!global || !global.getConstant())
      return false;
  }
  for (Value out : op.getDpsInits()) {
    Value base = getUnderlyingMemRef(out);
    if (!base.getDefiningOp<memref::AllocOp>() &&
        !base.getDefiningOp<memref::AllocaOp>())
      return false;
  }
  return bodyIgnoresOutputsAndIsPure(op);
}

// Whether convert-linalg-to-dhir turns the op into tasks; the others run on
// every rank as non-task ops.
inline bool becomesLinalgTasks(linalg::LinalgOp op) {
  return !isPureInitLinalgOp(op) && !isConstantInputLinalgOp(op);
}

inline bool linalgOutputNeedsBroadcast(linalg::LinalgOp producer, Value out) {
  Operation *scope = producer->getParentOfType<func::FuncOp>();
  if (!scope)
    scope = producer->getParentOp();
  if (!scope)
    return false;

  // In a loop, ops before the producer read its output on the next iteration.
  Operation *loop = nullptr;
  for (Operation *p = producer->getParentOp(); p && p != scope;
       p = p->getParentOp())
    if (isa<LoopLikeOpInterface>(p))
      loop = p;

  Value baseOut = getUnderlyingMemRef(out);
  bool producerPartitioned = chooseParallelDim(producer) >= 0;
  bool seen = false, need = false;
  auto touchesBaseOut = [&](ValueRange values) {
    return llvm::any_of(
        values, [&](Value v) { return getUnderlyingMemRef(v) == baseOut; });
  };
  scope->walk<WalkOrder::PreOrder>([&](Operation *op) -> WalkResult {
    if (op == scope)
      return WalkResult::advance();
    if (op == producer.getOperation()) {
      seen = true;
      return WalkResult::skip();
    }
    if (op->isAncestor(producer))
      return WalkResult::advance();
    if (!seen && !(loop && loop->isAncestor(op)))
      return isa<dhir::TaskOp>(op) ? WalkResult::skip() : WalkResult::advance();

    if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
      if (!isPureInitLinalgOp(linalgOp)) {
        int64_t dp = chooseParallelDim(linalgOp);
        // A partitioned consumer whose body captures the buffer reads all of
        // it.
        bool bodyReads = false;
        if (dp >= 0)
          linalgOp->walk([&](Operation *inner) {
            if (inner != op && touchesBaseOut(inner->getOperands()))
              bodyReads = true;
          });
        if (bodyReads) {
          need = true;
          return WalkResult::interrupt();
        }
        for (OpOperand &opd : linalgOp->getOpOperands()) {
          if (getUnderlyingMemRef(opd.get()) != baseOut || dp < 0)
            continue;
          if (!producerPartitioned || opd.get() != out ||
              getOperandSliceDim(linalgOp, opd, dp) != 0) {
            need = true;
            return WalkResult::interrupt();
          }
        }
      }
      return WalkResult::skip();
    }

    if (isa<ViewLikeOpInterface>(op) || op->hasTrait<OpTrait::IsTerminator>())
      return WalkResult::advance();

    if (op->getNumRegions() > 0 && touchesBaseOut(op->getOperands())) {
      need = true;
      return WalkResult::interrupt();
    }

    auto effectsOpt = getEffectsRecursively(op);
    if (!effectsOpt) {
      if (touchesBaseOut(op->getOperands())) {
        need = true;
        return WalkResult::interrupt();
      }
      return WalkResult::skip();
    }

    if (op->getNumRegions() > 0)
      return WalkResult::advance();

    for (const auto &inst : *effectsOpt) {
      if (!isa<MemoryEffects::Read>(inst.getEffect()))
        continue;
      Value val = inst.getValue();
      if ((val && getUnderlyingMemRef(val) == baseOut) ||
          (!val && touchesBaseOut(op->getOperands()))) {
        need = true;
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return need;
}

// True if nothing reads `out` after `producer` writes it, so the rows each
// node computes need not be gathered or broadcast: it is a buffer the
// function allocates, and its other users are views, deallocs, and ops before
// `producer` in its block that write it and read nothing of it (its
// initializers). Anything else (a function argument, a producer in a loop, an
// op that lets the buffer escape, any other user) keeps it.
inline bool linalgOutputIsDead(linalg::LinalgOp producer, Value out) {
  Value base = getUnderlyingMemRef(out);
  if (!base.getDefiningOp<memref::AllocOp>() &&
      !base.getDefiningOp<memref::AllocaOp>())
    return false;
  Operation *prod = producer.getOperation();
  Block *block = prod->getBlock();
  for (Operation *p = prod->getParentOp(); p; p = p->getParentOp())
    if (isa<LoopLikeOpInterface>(p))
      return false;

  SmallVector<Value> aliases{base};
  while (!aliases.empty()) {
    Value v = aliases.pop_back_val();
    for (Operation *user : v.getUsers()) {
      if (user == prod || isa<memref::DeallocOp>(user))
        continue;
      if (auto view = dyn_cast<ViewLikeOpInterface>(user);
          view && view.getViewSource() == v) {
        aliases.append(user->result_begin(), user->result_end());
        continue;
      }
      Operation *ancestor = block->findAncestorOpInBlock(*user);
      auto effects = dyn_cast<MemoryEffectOpInterface>(user);
      if (!ancestor || !ancestor->isBeforeInBlock(prod) || !effects)
        return false;
      SmallVector<MemoryEffects::EffectInstance> instances;
      effects.getEffects(instances);
      bool writesIt = false;
      for (const auto &inst : instances) {
        if (inst.getValue() && inst.getValue() != v)
          continue;
        if (!isa<MemoryEffects::Write>(inst.getEffect()))
          return false;
        writesIt = true;
      }
      // An op with no effect on the buffer (e.g. one that takes its address)
      // is not an initializer: the buffer may escape through it.
      if (!writesIt)
        return false;
    }
  }
  return true;
}

} // namespace dhir
} // namespace mlir

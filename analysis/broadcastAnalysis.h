#ifndef BROADCAST_ANALYSIS_H
#define BROADCAST_ANALYSIS_H

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "analysis/bodyWrites.h"
#include "linalgPartition.h"

#include "includes/dhirOps.h"
#include "includes/dhirDialect.h"

#include <optional>

namespace mlir {
namespace dhir {

// After a replicated loop, each node has only the rows it computed and node 0
// has all of them. Every node must get all of them (a broadcast) unless
// whatever uses the output later needs only the rows its own node computed.

// The loop a dhir.replicate splits over the nodes. Its bounds and step alone
// decide which rows each node gets (see haveSameShares).
struct ReplicatedLoop {
  Value iv;
  // Index attributes if they are constant.
  OpFoldResult lb, ub;
  int64_t step;

  bool hasConstantBounds() const {
    return isa<Attribute>(lb) && isa<Attribute>(ub);
  }
};

// Returns nothing if the step is not constant, or if a bound is neither
// constant nor an index value (as in an affine.for, where it is a map);
// lower-replicate rejects that.
inline std::optional<ReplicatedLoop> getReplicatedLoop(ReplicateOp op) {
  for (Operation &inner : op.getRegion().front().without_terminator()) {
    if (auto loop = dyn_cast<affine::AffineForOp>(inner)) {
      if (!loop.hasConstantBounds())
        return std::nullopt;
      Builder b(loop.getContext());
      return ReplicatedLoop{
          loop.getInductionVar(), b.getIndexAttr(loop.getConstantLowerBound()),
          b.getIndexAttr(loop.getConstantUpperBound()), loop.getStepAsInt()};
    }
    if (auto loop = dyn_cast<scf::ForOp>(inner)) {
      auto step = getConstantIntValue(loop.getStep());
      if (!step)
        return std::nullopt;
      auto getBound = [&](Value bound) -> OpFoldResult {
        if (auto constant = getConstantIntValue(bound))
          return Builder(loop.getContext()).getIndexAttr(*constant);
        return bound.getType().isIndex() ? bound : Value();
      };
      OpFoldResult lb = getBound(loop.getLowerBound());
      OpFoldResult ub = getBound(loop.getUpperBound());
      if (!lb || !ub)
        return std::nullopt;
      return ReplicatedLoop{loop.getInductionVar(), lb, ub, *step};
    }
  }
  return std::nullopt;
}

// The value that is the first index of a load or store of `memref`, or null if
// `op` is anything else or the index is an expression such as i + 1.
inline Value getRowIndex(Operation *op, Value memref) {
  auto fromMap = [](AffineMap map, OperandRange operands) -> Value {
    if (map.getNumResults() == 0)
      return nullptr;
    if (auto d = dyn_cast<AffineDimExpr>(map.getResult(0)))
      return operands[d.getPosition()];
    if (auto s = dyn_cast<AffineSymbolExpr>(map.getResult(0)))
      return operands[map.getNumDims() + s.getPosition()];
    return nullptr;
  };
  auto first = [](OperandRange indices) -> Value {
    return indices.empty() ? Value() : indices.front();
  };
  if (auto load = dyn_cast<affine::AffineLoadOp>(op))
    if (load.getMemRef() == memref)
      return fromMap(load.getAffineMap(), load.getMapOperands());
  if (auto store = dyn_cast<affine::AffineStoreOp>(op))
    if (store.getMemRef() == memref)
      return fromMap(store.getAffineMap(), store.getMapOperands());
  if (auto load = dyn_cast<memref::LoadOp>(op))
    if (load.getMemRef() == memref)
      return first(load.getIndices());
  if (auto store = dyn_cast<memref::StoreOp>(op))
    if (store.getMemRef() == memref)
      return first(store.getIndices());
  return nullptr;
}

// Whether `v` may point into one of `bases`. A value whose source cannot be
// traced (a call result, a loop's iter_arg) may point into any buffer.
inline bool mayAlias(Value v, ArrayRef<Value> bases) {
  SmallVector<Value> vBases;
  if (!collectUnderlyingMemRefs(v, vBases))
    return true;
  return llvm::any_of(vBases,
                      [&](Value b) { return llvm::is_contained(bases, b); });
}

inline bool usesBuffer(Operation *op, ArrayRef<Value> bases) {
  return llvm::any_of(op->getOperands(), [&](Value v) {
    return isa<BaseMemRefType>(v.getType()) && mayAlias(v, bases);
  });
}

// Whether two loops surely have the same bound. A value computed inside a loop
// is another one in each iteration, and the two may run in different ones.
inline bool isSameBound(OpFoldResult a, OpFoldResult b) {
  if (a != b)
    return false;
  auto value = dyn_cast<Value>(a);
  if (!value)
    return true;
  for (Operation *p = value.getParentRegion()->getParentOp(); p;
       p = p->getParentOp())
    if (isa<LoopLikeOpInterface>(p))
      return false;
  return true;
}

// Whether each node surely gets the same iterations of both loops, so that it
// needs no rows of the other nodes to use in one what it wrote in the other.
// This holds only as long as the shares depend on nothing but the bounds, the
// step and the schedule's devices (computeCostBasedChunks and
// computeSharesAtRunTime).
inline bool haveSameShares(const ReplicatedLoop &a, const ReplicatedLoop &b) {
  return isSameBound(a.lb, b.lb) && isSameBound(a.ub, b.ub) && a.step == b.step;
}

// Whether each node, running its share of `user`, touches only rows of `out`
// that it computed itself in `producer`. Stores count as well as loads: the
// node sends whole rows to node 0 afterwards, including the elements the loop
// did not write.
inline bool usesOnlyOwnRows(ReplicateOp user, ReplicateOp producer, Value out,
                            ArrayRef<Value> bases) {
  auto loop = getReplicatedLoop(user);
  auto producerLoop = getReplicatedLoop(producer);
  bool sameShares =
      loop && producerLoop && haveSameShares(*loop, *producerLoop);
  return !user.getRegion()
              .walk([&](Operation *op) {
                if (!usesBuffer(op, bases) ||
                    (sameShares && getRowIndex(op, out) == loop->iv))
                  return WalkResult::advance();
                return WalkResult::interrupt();
              })
              .wasInterrupted();
}

inline bool replicateOutputNeedsBroadcast(ReplicateOp producer, Value out) {
  Operation *scope = producer->getParentOfType<ScheduleOp>();
  if (!scope)
    scope = producer->getParentOfType<func::FuncOp>();
  if (!scope)
    return true;

  // In a loop, ops before the producer use its output on the next iteration,
  // and so does the producer itself.
  Operation *loop = nullptr;
  for (Operation *p = producer->getParentOp(); p != scope; p = p->getParentOp())
    if (isa<LoopLikeOpInterface>(p))
      loop = p;

  // The buffers `out` may be, and that later ops may reach it through.
  SmallVector<Value> bases;
  if (!collectUnderlyingMemRefs(out, bases))
    return true;
  bool seen = false;
  auto needsAllRows = [&](Operation *op) -> WalkResult {
    bool runsLater = seen || (loop && loop->isAncestor(op));
    if (op == producer)
      seen = true;
    if (auto replicate = dyn_cast<ReplicateOp>(op)) {
      if (runsLater && !usesOnlyOwnRows(replicate, producer, out, bases))
        return WalkResult::interrupt();
      return WalkResult::skip();
    }
    // A dhir.converge lists the buffers its body uses; look at the body.
    if (!runsLater || isa<ConvergeOp>(op) || isa<ViewLikeOpInterface>(op))
      return WalkResult::advance();
    // So does a loop or a dhir.task: unless it takes the output itself, the
    // ops in it decide.
    if (!usesBuffer(op, bases) &&
        (isa<TaskOp>(op) || op->hasTrait<OpTrait::HasRecursiveMemoryEffects>()))
      return WalkResult::advance();

    // Every node runs the remaining ops in full, so one that may read the
    // output needs all of it. It need not take the output as an operand: a
    // called function may read a global, and an llvm.load goes through a
    // pointer that may have been made from any buffer.
    auto effects = getEffectsRecursively(op);
    if (!effects)
      return WalkResult::interrupt();
    for (const MemoryEffects::EffectInstance &effect : *effects) {
      Value value = effect.getValue();
      if (isa<MemoryEffects::Read>(effect.getEffect()) &&
          (!value || !isa<BaseMemRefType>(value.getType()) ||
           mayAlias(value, bases)))
        return WalkResult::interrupt();
    }
    return WalkResult::advance();
  };
  return scope->walk<WalkOrder::PreOrder>(needsAllRows).wasInterrupted();
}

// Whether every node needs all of what `producer` writes to `outputMemref`.
inline bool doesOutputNeedBroadcast(Operation *producer, Value outputMemref) {
  if (auto replicate = dyn_cast<ReplicateOp>(producer))
    return replicateOutputNeedsBroadcast(replicate, outputMemref);
  return false;
}

} // namespace dhir
} // namespace mlir

#endif // BROADCAST_ANALYSIS_H

#include "analysis/arrayPartitionAnalysis.h"

#include "analysis/accessDependence.h"
#include "analysis/bodyWrites.h"
#include "analysis/shardRegion.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace mlir {
namespace dhir {

std::optional<ReplicatedLoop> getReplicatedLoop(ReplicateOp op) {
  for (Operation &inner : op.getRegion().front().without_terminator()) {
    if (auto loop = dyn_cast<affine::AffineForOp>(inner)) {
      if (!loop.hasConstantBounds())
        return std::nullopt;
      Builder b(loop.getContext());
      return ReplicatedLoop{loop.getInductionVar(),
                            b.getIndexAttr(loop.getConstantLowerBound()),
                            b.getIndexAttr(loop.getConstantUpperBound()),
                            loop.getStepAsInt(), getPartitionRounding(op)};
    }
    if (auto loop = dyn_cast<scf::ForOp>(inner)) {
      if (!loop.getInductionVar().getType().isIndex() || loop.getUnsignedCmp())
        return std::nullopt;
      auto step = getConstantIntValue(loop.getStep());
      if (!step)
        return std::nullopt;
      auto getBound = [&](Value bound) -> OpFoldResult {
        if (auto constant = getConstantIntValue(bound))
          return Builder(loop.getContext()).getIndexAttr(*constant);
        return bound;
      };
      return ReplicatedLoop{
          loop.getInductionVar(), getBound(loop.getLowerBound()),
          getBound(loop.getUpperBound()), *step, getPartitionRounding(op)};
    }
  }
  return std::nullopt;
}

bool BufferAccess::usesRow(Value iv) const {
  return accessIVOffset(op, memref, 0, iv) == 0;
}

Operation *getLoopOf(Value iv) { return iv.getParentRegion()->getParentOp(); }

// Whether `memref` can only be a buffer allocated inside `root`, which each
// iteration of `root` has for itself.
static bool isAllocatedInside(Operation *root, Value memref) {
  SmallVector<Value> bases;
  return collectUnderlyingMemRefs(memref, bases) &&
         llvm::all_of(bases, [&](Value base) {
           Operation *def = base.getDefiningOp();
           return def && root->isProperAncestor(def) &&
                  !isa<memref::GetGlobalOp>(def);
         });
}

Operation *collectBufferAccesses(Operation *root,
                                 SmallVectorImpl<BufferAccess> &accesses) {
  Operation *unknown = nullptr;
  root->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (op == root)
      return WalkResult::advance();
    auto fail = [&]() {
      unknown = op;
      return WalkResult::interrupt();
    };
    auto interface = dyn_cast<MemoryEffectOpInterface>(op);
    if (!interface)
      return op->hasTrait<OpTrait::HasRecursiveMemoryEffects>()
                 ? WalkResult::advance()
                 : fail();
    SmallVector<MemoryEffects::EffectInstance> effects;
    interface.getEffects(effects);
    for (const MemoryEffects::EffectInstance &effect : effects) {
      if (isa<MemoryEffects::Allocate>(effect.getEffect()))
        continue;
      Value memref = effect.getValue();
      if (!memref || !isa<BaseMemRefType>(memref.getType()))
        return fail();
      if (isAllocatedInside(root, memref))
        continue;
      bool isRead = isa<MemoryEffects::Read>(effect.getEffect());
      bool isWrite = isa<MemoryEffects::Write>(effect.getEffect());
      // A written buffer becomes an output of the tasks, so it must have a
      // name outside `root`.
      Value external = memref;
      if (auto task = dyn_cast<TaskOp>(root))
        external = resolveTaskOperand(task, memref);
      if (!isRead && !(isWrite && definedOutsideScope(external, root) &&
                       isa<MemRefType>(memref.getType())))
        return fail();
      accesses.push_back({op, memref, isWrite});
    }
    return WalkResult::advance();
  });
  return unknown;
}

bool isSizeFromOutside(memref::DimOp dim, Operation *root) {
  return definedOutsideScope(dim.getSource(), root) &&
         (dim.getConstantIndex() || definedOutsideScope(dim.getIndex(), root));
}

bool usesOnlyRow(Operation *root, Value memref, Value iv) {
  bool used = false;
  WalkResult result = root->walk([&](Operation *user) {
    if (user == root || !llvm::is_contained(user->getOperands(), memref))
      return WalkResult::advance();
    if (auto dim = dyn_cast<memref::DimOp>(user))
      return isSizeFromOutside(dim, root) ? WalkResult::advance()
                                          : WalkResult::interrupt();
    used = true;
    return accessIVOffset(user, memref, 0, iv) == 0 ? WalkResult::advance()
                                                    : WalkResult::interrupt();
  });
  return used && !result.wasInterrupted();
}

bool independentOfRowWrites(const ReplicatedLoop &loop,
                            const BufferAccess &read) {
  if (read.usesRow(loop.iv))
    return true;
  if (!loop.hasConstantBounds() || loop.step <= 0)
    return false;
  auto lower = *getConstantIntValue(loop.lb),
       upper = *getConstantIntValue(loop.ub);
  if (lower < 0 || upper <= lower)
    return false;
  auto access = getAccessOperands(read.op);
  if (!access || access->buffer != read.memref)
    return false;
  std::optional<int64_t> row;
  if (!access->map && !access->indices.empty())
    row = getConstantIntValue(access->indices.front());
  else if (access->map && access->map.getNumResults()) {
    if (auto c = dyn_cast<AffineConstantExpr>(access->map.getResult(0)))
      row = c.getValue();
  }
  return row &&
         (*row < lower || *row >= upper || (*row - lower) % loop.step != 0);
}

} // namespace dhir
} // namespace mlir

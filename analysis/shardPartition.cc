#include "analysis/shardPartition.h"

#include "analysis/accessDependence.h"
#include "analysis/integerScatterAnalysis.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::dhir {

bool supportsPartitionTransfer(MemRefType type) {
  return type && type.getRank() >= 1 && type.getRank() <= 3 &&
         !llvm::is_contained(type.getShape(), 0);
}

namespace {
// Keep compound affine bounds opaque. They can still be covered by an
// unconditional scalar access, without expanding or speculating arithmetic.
OpFoldResult projectedBound(AffineMap map, ValueRange operands) {
  if (map.getNumResults() != 1)
    return {};
  AffineExpr expr = map.getResult(0);
  if (auto c = dyn_cast<AffineConstantExpr>(expr))
    return Builder(map.getContext()).getIndexAttr(c.getValue());
  if (auto d = dyn_cast<AffineDimExpr>(expr))
    return operands[d.getPosition()];
  if (auto s = dyn_cast<AffineSymbolExpr>(expr))
    return operands[map.getNumDims() + s.getPosition()];
  return {};
}
// An enclosing iteration witnesses a nonempty inner interval with the
// same exclusive end and an equal or earlier origin. The successor of a
// signed IV cannot overflow because the IV is strictly below its end.
static bool containsOuterIteration(Operation *inner, Operation *outer) {
  Value origin;
  if (auto f = dyn_cast<scf::ForOp>(inner)) {
    auto parent = dyn_cast<scf::ForOp>(outer);
    if (!parent || f.getUpperBound() != parent.getUpperBound())
      return false;
    origin = f.getLowerBound();
    if (parent.getLowerBound() == origin)
      return true;
    if (constantIVOffset(parent.getLowerBound(), origin) != 1)
      return false;
  } else if (auto f = dyn_cast<affine::AffineForOp>(inner)) {
    auto parent = dyn_cast<affine::AffineForOp>(outer);
    if (!parent || f.getUpperBoundMap() != parent.getUpperBoundMap() ||
        !llvm::equal(f.getUpperBoundOperands(),
                     parent.getUpperBoundOperands()) ||
        parent.getLowerBoundMap().getNumResults() != 1)
      return false;
    auto lb = projectedBound(f.getLowerBoundMap(), f.getLowerBoundOperands());
    origin = lb ? dyn_cast<Value>(lb) : Value();
    if (!origin ||
        constantIVOffset(parent.getLowerBoundMap(),
                         parent.getLowerBoundOperands(), 0, origin) != 1)
      return false;
  } else
    return false;
  auto arg = dyn_cast<BlockArgument>(origin);
  if (!arg)
    return false;
  auto *owner = arg.getOwner()->getParentOp();
  if (auto f = dyn_cast<scf::ForOp>(owner))
    return !f.getUnsignedCmp() && f.getInductionVar() == arg;
  auto f = dyn_cast<affine::AffineForOp>(owner);
  return f && f.getInductionVar() == arg;
}

// A nonempty surrounding loop is an obligation even for an unconditional
// access in its body. For IV-relative bounds prove the full signed range
// before using an offset as a mathematical integer (rather than modulo).
bool executesThroughout(Operation *access, Value iv, std::optional<int64_t> lo,
                        std::optional<int64_t> hi) {
  auto *loop = iv.getParentRegion()->getParentOp();
  if (!loop->isProperAncestor(access))
    return false;
  auto bound = [&](OpFoldResult value, std::optional<int64_t> delta,
                   bool maximum) -> std::optional<int64_t> {
    if (value)
      if (auto c = getConstantIntValue(value))
        return c;
    if (!lo || !hi || !delta)
      return std::nullopt;
    unsigned width = DataLayout::closest(loop)
                         .getTypeSizeInBits(iv.getType())
                         .getFixedValue();
    if (!width || width > 64)
      return std::nullopt;
    __int128 first = __int128(*lo) + *delta;
    __int128 last = __int128(*hi) - 1 + *delta;
    if (first < llvm::minIntN(width) || last > llvm::maxIntN(width))
      return std::nullopt;
    return static_cast<int64_t>(maximum ? last : first);
  };
  for (Operation *p = access->getParentOp(); p != loop; p = p->getParentOp()) {
    std::optional<int64_t> lower, upper;
    if (auto f = dyn_cast<scf::ForOp>(p)) {
      if (f.getUnsignedCmp() || !f.getInductionVar().getType().isIndex())
        return false;
      lower = bound(f.getLowerBound(), constantIVOffset(f.getLowerBound(), iv),
                    true);
      upper = bound(f.getUpperBound(), constantIVOffset(f.getUpperBound(), iv),
                    false);
    } else if (auto f = dyn_cast<affine::AffineForOp>(p)) {
      auto extreme = [&](AffineMap map, ValueRange values,
                         bool maximum) -> std::optional<int64_t> {
        if (map.getNumResults() != 1)
          return std::nullopt;
        return bound(projectedBound(map, values),
                     constantIVOffset(map, values, 0, iv), maximum);
      };
      lower = extreme(f.getLowerBoundMap(), f.getLowerBoundOperands(), true);
      upper = extreme(f.getUpperBoundMap(), f.getUpperBoundOperands(), false);
    }
    if ((!lower || !upper || *lower >= *upper) &&
        !containsOuterIteration(p, loop))
      return false;
  }
  return true;
}
} // namespace

bool coversPartitionInterval(Value iv, Value buffer, unsigned axis) {
  auto type = dyn_cast<MemRefType>(buffer.getType());
  if (!type || axis >= type.getRank() || !iv.getType().isIndex())
    return false;
  Operation *loop = iv.getParentRegion()->getParentOp();
  OpFoldResult lower, upper;
  int64_t step;
  if (auto f = dyn_cast<scf::ForOp>(loop)) {
    if (f.getUnsignedCmp() || f.getInductionVar() != iv)
      return false;
    lower = f.getLowerBound();
    upper = f.getUpperBound();
    step = getConstantIntValue(f.getStep()).value_or(0);
  } else if (auto f = dyn_cast<affine::AffineForOp>(loop)) {
    if (f.getInductionVar() != iv)
      return false;
    lower = projectedBound(f.getLowerBoundMap(), f.getLowerBoundOperands());
    upper = projectedBound(f.getUpperBoundMap(), f.getUpperBoundOperands());
    step = f.getStepAsInt();
  } else {
    return false;
  }
  if (step <= 0)
    return false;
  auto lo = lower ? getConstantIntValue(lower) : std::nullopt;
  auto hi = upper ? getConstantIntValue(upper) : std::nullopt;
  if (lo && *lo < 0)
    return false;
  if (lo && hi && *hi <= *lo)
    return true;
  if (lo && hi && !type.isDynamicDim(axis)) {
    // The final static share ends just after the last executed IV.
    int64_t last = *lo + (*hi - *lo - 1) / step * step;
    return last < type.getDimSize(axis);
  }
  if (lo && upper && matchesDimension(upper, buffer, axis))
    return true;
  // Recover only facts implied by the enclosing true arm. Check the
  // actual operands again after cloning or loading a checkpoint.
  if (lower && upper) {
    bool nonnegative = lo.has_value(), fits = false;
    for (auto branch = loop->getParentOfType<scf::IfOp>(); branch;
         branch = branch->getParentOfType<scf::IfOp>()) {
      if (!branch.getThenRegion().isAncestor(loop->getParentRegion()))
        continue;
      for (Value term : positiveConjuncts(branch.getCondition())) {
        auto cmp = term.getDefiningOp<arith::CmpIOp>();
        if (!cmp)
          continue;
        nonnegative |= cmp.getPredicate() == arith::CmpIPredicate::sge &&
                       cmp.getLhs() == dyn_cast<Value>(lower) &&
                       getConstantIntValue(cmp.getRhs()) == 0;
        fits |= cmp.getPredicate() == arith::CmpIPredicate::sle &&
                equalIndexExpressions(cmp.getLhs(), upper).isProven() &&
                matchesDimension(cmp.getRhs(), buffer, axis);
        if (nonnegative && fits)
          return true;
      }
    }
  }
  // A guaranteed access at the exact owner coordinate establishes both
  // endpoints. Interior holes (including skipped IVs) lie in the same extent.
  return llvm::any_of(buffer.getUsers(), [&](Operation *op) {
    return accessIVOffset(op, buffer, axis, iv) == 0 &&
           executesThroughout(op, iv, lo, hi);
  });
}

void ShardWrites::record(std::optional<std::pair<int, int64_t>> address) {
  if (!address || address->second != 0 || (seen && axis != address->first))
    axis.reset();
  else
    axis = address->first;
  seen = true;
}

static AccessProof
checkShardAccesses(scf::ForOp loop, ArrayRef<ScalarAccess> accesses,
                   llvm::MapVector<Value, ShardWrites> &axes,
                   llvm::SmallPtrSetImpl<Value> &reductions,
                   SmallVectorImpl<PartitionExtent> *pending = nullptr) {
  Value iv = loop.getInductionVar();
  auto lower = getConstantIntValue(loop.getLowerBound());
  if (lower && *lower < 0)
    return {ProofStatus::Disproven, "negative partition origin"};
  for (const ScalarAccess &access : accesses) {
    if (!isa<memref::LoadOp, memref::StoreOp, affine::AffineLoadOp>(access.op))
      return {ProofStatus::Unknown, "unsupported memory access"};
    if (!access.writes)
      continue;
    auto output = cast<MemRefType>(access.memref.getType());
    if (!supportsPartitionTransfer(output) || !output.getLayout().isIdentity())
      return {ProofStatus::Unknown, "unsupported output shape or layout"};
    if (!loop.isDefinedOutsideOfLoop(access.memref))
      return {ProofStatus::Unknown, "output is defined inside the loop"};
    auto addr = ArrayPartitioningAnalysis::getUnitStrideDimensionAndOffset(
        access.op, iv);
    if (!addr) {
      auto type = dyn_cast<IntegerType>(output.getElementType());
      if (!type || (type.getWidth() != 8 && type.getWidth() != 16 &&
                    type.getWidth() != 32 && type.getWidth() != 64))
        return {
            ProofStatus::Unknown,
            "cannot prove independent stores or an exact integer reduction"};
      reductions.insert(access.memref);
      continue;
    }
    auto &writes = axes[access.memref];
    writes.record(addr);
    if (!writes.axis)
      return {ProofStatus::Unknown, "stores do not share a partition axis"};
  }

  for (auto &[buffer, writes] : axes) {
    if (reductions.contains(buffer))
      continue;
    unsigned axis = *writes.axis;
    if (coversPartitionInterval(iv, buffer, axis))
      continue;
    Value upper = loop.getUpperBound();
    auto type = cast<MemRefType>(buffer.getType());
    if (!pending || (getConstantIntValue(upper) && !type.isDynamicDim(axis)))
      return {ProofStatus::Unknown, "cannot prove partition bounds"};
    pending->push_back(
        {lower ? Value{} : loop.getLowerBound(), upper, buffer, axis});
  }

  // Every ordinary store writes coordinate iv on its buffer's owner axis.
  // Require that same coordinate for every read of the buffer. With identity
  // layout this single invariant separates all RAW, WAR and WAW pairs across
  // iterations, including self-pairs, without a quadratic access-pair walk.
  for (const ScalarAccess &access : accesses) {
    auto axis = axes.find(access.memref);
    if (access.writes || axis == axes.end() ||
        reductions.contains(access.memref))
      continue;
    unsigned dim = *axis->second.axis;
    if (accessIVOffset(access.op, access.memref, dim, iv) != 0)
      return {ProofStatus::Unknown,
              "a read may depend on another iteration's write"};
  }

  return {ProofStatus::Proven, "partitioned accesses"};
}

bool hasLocalShardAccesses(scf::ForOp loop, ArrayRef<ScalarAccess> accesses) {
  llvm::MapVector<Value, ShardWrites> axes;
  llvm::SmallPtrSet<Value, 4> reductions;
  return checkShardAccesses(loop, accesses, axes, reductions).isProven() &&
         reductions.empty();
}

std::optional<ScfShardPlan> analyzeScfShard(scf::ForOp loop,
                                            StringRef *reason) {
  auto refuse = [&](StringRef why) {
    if (reason)
      *reason = why;
    return std::nullopt;
  };
  Value iv = loop.getInductionVar();
  if (!iv.getType().isIndex() || loop.getUnsignedCmp() ||
      getConstantIntValue(loop.getStep()) != 1)
    return refuse("partitioning requires a signed unit-step index loop");
  if (iv.use_empty())
    return refuse("the induction variable is unused");
  if (!loop.getInitArgs().empty())
    return refuse("the loop carries values (iter_args)");

  auto summary = summarizeScfAccesses(loop);
  if (!summary.proof.isProven())
    return refuse(summary.proof.reason);
  if (summary.writes.empty())
    return std::nullopt; // No output to distribute.
  llvm::MapVector<Value, ShardWrites> axes;
  llvm::SmallPtrSet<Value, 4> reductions;
  ScfShardPlan plan;
  auto accesses = checkShardAccesses(loop, summary.accesses, axes, reductions,
                                     &plan.extents);
  if (!accesses.isProven())
    return refuse(accesses.reason);
  if (!reductions.empty()) {
    auto scatter = analyzeIntegerScatter(loop, reductions);
    if (!scatter.proof.isProven())
      return refuse(scatter.proof.reason);
    plan.hasReduction = true;
    plan.runtimeDisjoint = std::move(scatter.runtimeDisjoint);
    return plan;
  }

  // Alias queries concern storage, so ask once per distinct buffer pair.
  AliasAnalysis aliases(loop->getParentOp());
  SmallVector<Value> buffers(summary.writes);
  for (Value input : summary.reads)
    if (!axes.count(input))
      buffers.push_back(input);
  for (auto [i, output] : llvm::enumerate(summary.writes)) {
    for (Value other : ArrayRef<Value>(buffers).drop_front(i + 1)) {
      auto separation = disjointStorage(aliases, output, other);
      if (separation.status == ProofStatus::Disproven)
        return refuse(separation.reason);
      if (!separation.isProven()) {
        if (axes.count(other))
          plan.runtimeDisjoint.emplace_back(output, other);
        else
          plan.runtimeDisjoint.emplace_back(other, output);
      }
    }
  }
  return plan;
}

// One walk computes both the write axis (what must be transferred) and the
// common access axis (what can be sliced). Any unknown access precludes
// slicing.
ArrayPartitioningAnalysis::ArrayPartitioningAnalysis(Operation *root,
                                                     Value iv) {
  if (!iv)
    return;
  root->walk([&](Operation *op) {
    auto access = getAccessOperands(op);
    if (!access)
      return;
    Value buffer = access->buffer;
    auto [it, first] = partitions.try_emplace(buffer);
    auto &info = it->second;
    info.memref = buffer;
    auto exact = getUnitStrideDimensionAndOffset(op, iv);
    if (access->writes)
      info.writes.record(exact);
    if (!supportsPartitionTransfer(cast<MemRefType>(buffer.getType())) ||
        !exact || exact->first > 1 || exact->second == INT64_MIN ||
        (!first && exact->first != info.partitionDimension)) {
      info.strategy = ArrayPartitioningInfo::NO_PARTITION;
      info.partitionDimension = -1;
      info.haloLeft = info.haloRight = 0;
      info.partitionReason = "no common supported access axis";
      return;
    }
    auto [axis, offset] = *exact;
    info.partitionDimension = axis;
    info.strategy = axis == 0 ? ArrayPartitioningInfo::ROW_PARTITION
                              : ArrayPartitioningInfo::COL_PARTITION;
    info.haloLeft = std::max(info.haloLeft, -offset);
    info.haloRight = std::max(info.haloRight, offset);
    info.partitionReason = "common unit-stride access axis";
  });
}

// A local IV translates every use by -start. Follow only translations that
// commute with that change of origin. A store's value and index can use the
// same SSA value, so checking the user operation alone is insufficient.
std::optional<SmallVector<ShardIndexUse>> collectShardIndexUses(Value iv) {
  SmallVector<ShardIndexUse> result;
  SmallVector<Value> pending{iv};
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    for (OpOperand &use : value.getUses()) {
      Operation *op = use.getOwner();
      if (isa<arith::AddIOp, arith::SubIOp>(op)) {
        auto flags = cast<arith::ArithIntegerOverflowFlagsInterface>(op);
        if (flags.hasNoSignedWrap() || flags.hasNoUnsignedWrap() ||
            !constantIVOffset(op->getResult(0), iv))
          return std::nullopt;
        pending.push_back(op->getResult(0));
        continue;
      }
      auto operands = getAccessOperands(op);
      if (!operands || operands->indices.empty())
        return std::nullopt;
      AffineMap map = operands->map;
      unsigned first = operands->indices.getBeginOperandIndex();
      if (use.getOperandNumber() < first ||
          use.getOperandNumber() >= first + operands->indices.size())
        return std::nullopt;
      auto access =
          ArrayPartitioningAnalysis::getUnitStrideDimensionAndOffset(op, iv);
      if (!access)
        return std::nullopt;
      unsigned axis = access->first;
      unsigned pos = use.getOperandNumber() - first;
      if (map) {
        // Updating this operand must not shift any other map result.
        for (auto [dim, expr] : llvm::enumerate(map.getResults())) {
          bool uses = pos < map.getNumDims()
                          ? expr.isFunctionOfDim(pos)
                          : expr.isFunctionOfSymbol(pos - map.getNumDims());
          if (uses != (dim == axis))
            return std::nullopt;
        }
      } else if (pos != axis) {
        return std::nullopt;
      }
      result.push_back({op, operands->buffer, use.getOperandNumber(), axis});
    }
  }
  return result;
}

std::optional<std::pair<int, int64_t>>
ArrayPartitioningAnalysis::getUnitStrideDimensionAndOffset(Operation *op,
                                                           Value iv) {
  auto access = getAccessOperands(op);
  if (!access)
    return std::nullopt;
  unsigned rank = cast<MemRefType>(access->buffer.getType()).getRank();
  std::optional<std::pair<int, int64_t>> result;
  for (unsigned axis = 0; axis < rank; ++axis) {
    if (auto offset =
            constantIVOffset(access->map, access->indices, axis, iv)) {
      if (result)
        return std::nullopt;
      result = std::make_pair(axis, *offset);
    }
  }
  return result;
}

} // namespace mlir::dhir

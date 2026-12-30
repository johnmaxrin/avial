#include "analysis/shardRegion.h"
#include "analysis/accessProof.h"
#include "analysis/placementDemand.h"
#include "analysis/arrayPartitionAnalysis.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"

namespace mlir::dhir {

Value resolveTaskOperand(TaskOp task, Value mem) {
  if (auto arg = dyn_cast<BlockArgument>(mem))
    if (arg.getOwner() == &task.getBody().front() &&
        arg.getArgNumber() < task.getInputs().size() + task.getOutputs().size())
      return task->getOperand(arg.getArgNumber());
  return mem;
}

// A tiled dimension covers the original interval only when the outer
// stride equals the inner extent and the address is exactly outer + inner.
static bool tileCoordinate(Value value, Value outer, Value inner) {
  auto add = value.getDefiningOp<arith::AddIOp>();
  if (!add)
    return false;
  auto matches = [&](Value x, Value y) {
    if (x != outer)
      return false;
    // tileParallelLoop keeps a multiplication by the original step in
    // its tail test. A non-unit factor could discard an in-bounds cell.
    if (auto mul = y.getDefiningOp<arith::MulIOp>();
        mul && getConstantIntValue(mul.getRhs()) == 1)
      y = mul.getLhs();
    return y == inner;
  };
  return matches(add.getLhs(), add.getRhs()) ||
         matches(add.getRhs(), add.getLhs());
}

static Operation *fullTileDomain(memref::StoreOp store, MemRefType type) {
  auto guard = dyn_cast<scf::IfOp>(store->getParentOp());
  if (guard && store->getParentRegion() != &guard.getThenRegion())
    return nullptr;
  auto inner = dyn_cast<scf::ParallelOp>(guard ? guard->getParentOp()
                                               : store->getParentOp());
  if (!inner || inner.getNumLoops() != type.getRank() || !type.hasStaticShape())
    return nullptr;
  auto outer = dyn_cast<scf::ParallelOp>(inner->getParentOp());
  if (!outer || outer.getNumLoops() != inner.getNumLoops())
    return nullptr;
  // Check both directions. Each partial tile needs a limit, and each
  // conjunct must be true on every element in the requested rectangle.
  SmallVector<bool> limited(inner.getNumLoops(), false);
  if (guard) {
    for (Value term : positiveConjuncts(guard.getCondition())) {
      if (auto c = term.getDefiningOp<arith::ConstantOp>();
          c && cast<IntegerAttr>(c.getValue()).getValue().isOne())
        continue;
      auto cmp = term.getDefiningOp<arith::CmpIOp>();
      if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::ult)
        return nullptr;
      bool valid = false;
      for (unsigned i = 0; i < inner.getNumLoops(); ++i)
        if (getConstantIntValue(cmp.getRhs()) == type.getDimSize(i) &&
            tileCoordinate(cmp.getLhs(), outer.getInductionVars()[i],
                           inner.getInductionVars()[i]))
          valid = limited[i] = true;
      if (!valid)
        return nullptr;
    }
  }
  for (unsigned i = 0; i < inner.getNumLoops(); ++i) {
    auto tile = getConstantIntValue(outer.getStep()[i]);
    int64_t n = type.getDimSize(i);
    if (!tile || *tile <= 0 || n > INT64_MAX - (*tile - 1) ||
        (n % *tile && !limited[i]) ||
        !tileCoordinate(store.getIndices()[i], outer.getInductionVars()[i],
                        inner.getInductionVars()[i]) ||
        getConstantIntValue(outer.getLowerBound()[i]) != 0 ||
        getConstantIntValue(inner.getLowerBound()[i]) != 0 ||
        getConstantIntValue(inner.getStep()[i]) != 1 ||
        getConstantIntValue(inner.getUpperBound()[i]) != tile ||
        getConstantIntValue(outer.getUpperBound()[i]) != n)
      return nullptr;
  }
  return outer;
}

Operation *fullStoreDomain(Operation *op) {
  auto store = dyn_cast<memref::StoreOp>(op);
  if (!store)
    return nullptr;
  Value buffer = store.getMemRef();
  auto type = cast<MemRefType>(buffer.getType());
  if (auto *tiles = fullTileDomain(store, type))
    return tiles;
  Operation *domain = op;
  // Peel a rectangular, unconditionally executed nest from the inside.
  // A singleton coordinate can also be covered by a single scalar store.
  int64_t remaining = type.getRank();
  auto covers = [&](Value iv, Value lower, Value upper, Value step) {
    if (!remaining || getConstantIntValue(step) != 1)
      return false;
    int64_t dim = --remaining;
    Value index = store.getIndices()[dim];
    auto lo = getConstantIntValue(lower);
    if (index == iv && lo == 0)
      return matchesDimension(upper, buffer, dim);
    // Direct tasks retain the global IV and subtract the slice origin.
    auto hi = getConstantIntValue(upper);
    auto sub = index.getDefiningOp<arith::SubIOp>();
    return sub && sub.getLhs() == iv && lo && *lo >= 0 && hi && *hi >= *lo &&
           getConstantIntValue(sub.getRhs()) == lo &&
           type.getDimSize(dim) == *hi - *lo;
  };
  while (remaining) {
    if (type.getDimSize(remaining - 1) == 1 &&
        getConstantIntValue(store.getIndices()[remaining - 1]) == 0) {
      --remaining;
      continue;
    }
    Operation *parent = domain->getParentOp();
    if (auto loop = dyn_cast<scf::ForOp>(parent)) {
      if (loop.getUnsignedCmp() || !loop.getInitArgs().empty() ||
          !covers(loop.getInductionVar(), loop.getLowerBound(),
                  loop.getUpperBound(), loop.getStep()))
        return nullptr;
    } else if (auto band = dyn_cast<scf::ParallelOp>(parent)) {
      if (!band.getNumLoops())
        return nullptr;
      for (int64_t i = band.getNumLoops(); i-- > 0;)
        if (!covers(band.getInductionVars()[i], band.getLowerBound()[i],
                    band.getUpperBound()[i], band.getStep()[i]))
          return nullptr;
    } else
      return nullptr;
    domain = parent;
  }
  return domain;
}

bool matchesShardSlice(const ShardRegion &region, Value view) {
  auto slab = getSlabRegion(view, region.axis);
  return slab && slab->base == region.logical &&
         equalIndexExpressions(slab->offset, region.start).isProven() &&
         matchesIntervalSize(slab->extent, region.start, region.end);
}

namespace {
// A positive-step subloop may start inside its owner interval. Require a
// signed no-wrap proof before treating a translated origin as ordered.
bool atOrAbove(Value lower, OpFoldResult start) {
  if (equalIndexExpressions(lower, start).isProven())
    return true;
  auto add = lower.getDefiningOp<arith::AddIOp>();
  if (!add || !add.hasNoSignedWrap())
    return false;
  auto nonnegative = [](Value value) {
    if (auto c = getConstantIntValue(value))
      return *c >= 0;
    auto arg = dyn_cast<BlockArgument>(value);
    if (!arg)
      return false;
    auto band = dyn_cast<scf::ParallelOp>(arg.getOwner()->getParentOp());
    return band && arg.getArgNumber() < band.getNumLoops() &&
           getConstantIntValue(band.getLowerBound()[arg.getArgNumber()])
                   .value_or(-1) >= 0;
  };
  return (equalIndexExpressions(add.getLhs(), start).isProven() &&
          nonnegative(add.getRhs())) ||
         (equalIndexExpressions(add.getRhs(), start).isProven() &&
          nonnegative(add.getLhs()));
}

FailureOr<int64_t> displacementInLoop(Operation *access, Operation *loop,
                                      const ShardRegion &region, Value view,
                                      OpFoldResult checkedDomainEnd,
                                      bool containment) {
  Value iv, lower, upper, stride;
  if (auto band = dyn_cast<scf::ParallelOp>(loop)) {
    if (band.getNumLoops() == 0)
      return failure();
    iv = band.getInductionVars()[0];
    lower = band.getLowerBound()[0];
    upper = band.getUpperBound()[0];
    stride = band.getStep()[0];
  } else if (auto f = dyn_cast<scf::ForOp>(loop)) {
    if (f.getUnsignedCmp())
      return failure();
    iv = f.getInductionVar();
    lower = f.getLowerBound();
    upper = f.getUpperBound();
    stride = f.getStep();
  } else {
    return failure();
  }
  auto step = getConstantIntValue(stride).value_or(0);
  if (!iv.getType().isIndex() || step <= 0 || (!containment && step != 1))
    return failure();
  auto zero = Builder(access->getContext()).getIndexAttr(0);
  auto startsAt = [&](OpFoldResult start) {
    return containment ? atOrAbove(lower, start)
                       : equalIndexExpressions(lower, start).isProven();
  };
  if (view == region.logical && startsAt(region.start) &&
      equalIndexExpressions(upper, region.end).isProven())
    return accessDisplacement(access, region.axis, iv, zero, checkedDomainEnd);
  if (startsAt(zero) && matchesIntervalSize(upper, region.start, region.end)) {
    OpFoldResult origin =
        view == region.logical ? region.start : OpFoldResult(zero);
    return accessDisplacement(access, region.axis, iv, origin,
                              checkedDomainEnd);
  }
  return failure();
}
} // namespace

FailureOr<int64_t> getShardDisplacement(Operation *access,
                                        const ShardRegion &region, Value view,
                                        OpFoldResult checkedDomainEnd) {
  auto task = access->getParentOfType<TaskOp>();
  if (!task || region.axis < 0)
    return failure();
  Operation *outer = task.getBody().front().findAncestorOpInBlock(*access);
  return displacementInLoop(access, outer, region, view, checkedDomainEnd,
                            false);
}

// Both loads and stores can use containment. Search enclosing domains so
// guarded, nested and cyclic subloops use the same rule as ordinary bands.
static bool accessesOwnedCoordinate(Operation *access, TaskOp task,
                                    const ShardRegion &region, Value view) {
  for (Operation *loop = access->getParentOp(); loop && loop != task;
       loop = loop->getParentOp()) {
    auto delta = displacementInLoop(access, loop, region, view, {}, true);
    if (succeeded(delta) && *delta == 0)
      return true;
  }
  return false;
}

bool shardOwnsView(const ShardRegion &region, Value view) {
  if (!view || region.axis < 0)
    return false;
  if (region.sliced())
    return isSameOrSafeViewOf(view, region.written) ||
           shardRegionContains(region.written, view).isProven() ||
           containsStaticRegion({region.written}, {view});
  return matchesShardSlice(region, view) ||
         containsStaticRegion(
             {region.logical, region.axis, region.start, region.end}, {view});
}

bool shardOwnsRead(const ShardRegion &region, TaskOp task,
                   const BufferAccess &access, Value view) {
  // A well-defined access through a contained view cannot address any
  // neighboring interval. For a whole-field load, check its coordinates.
  return shardOwnsView(region, view) ||
         (region.axis >= 0 && view == region.logical &&
          accessesOwnedCoordinate(access.op, task, region, view));
}

LogicalResult verifyShardWriters(TaskOp task, ArrayRef<ShardRegion> regions,
                                 SmallVectorImpl<BufferAccess> *inventory) {
  DenseMap<Value, unsigned> destinations;
  for (auto [i, region] : llvm::enumerate(regions))
    if (!destinations.try_emplace(region.written, i).second)
      return task.emitOpError("duplicate shard output operand");
  SmallVector<BufferAccess> local;
  auto &accesses = inventory ? *inventory : local;
  accesses.clear();
  if (Operation *unknown = collectBufferAccesses(task, accesses))
    return unknown->emitOpError("cannot establish shard write footprint");
  for (const auto &access : accesses) {
    if (!access.isWrite)
      continue;
    Value mem = resolveTaskOperand(task, access.memref);
    auto found = destinations.find(mem);
    if (found == destinations.end())
      return access.op->emitOpError("write outside declared shard outputs");
    const auto &region = regions[found->second];
    if (region.axis < 0)
      continue; // Private reduction buffers have no owner interval.
    // A standalone scalar store can be contained by the checked view
    // itself. A whole-buffer operand has no such local coordinate system.
    if (region.sliced() && access.op->getParentOp() == task) {
      auto store = dyn_cast<memref::StoreOp>(access.op);
      auto extent = cast<MemRefType>(mem.getType()).getDimSize(region.axis);
      if (store && !ShapedType::isDynamic(extent)) {
        auto index = getConstantIntValue(store.getIndices()[region.axis]);
        if (index && *index >= 0 && *index < extent)
          continue;
      }
    }
    if (!accessesOwnedCoordinate(access.op, task, region, mem))
      return task.emitOpError()
             << "region mismatch for output " << found->second
             << ": cannot prove the store at " << access.op->getLoc()
             << " writes its owned coordinate";
  }
  return success();
}

LogicalResult importTaskRegions(TaskOp task, ShardRegions &regions,
                                ShardAccesses &accesses) {
  auto &slots = regions[task];
  auto &effects = accesses[task];
  if (task.getOutputPartitionDimsAttr()) {
    for (unsigned i = 0; i < task.getOutputs().size(); ++i) {
      auto region = getShardRegion(task, i);
      if (failed(region))
        return failure();
      slots.push_back(*region);
    }
    return verifyShardWriters(task, slots, &effects);
  }
  Builder b(task.getContext());
  auto part = task->getAttrOfType<BoolAttr>("partitioned");
  auto range = task.getOutRanges();
  bool checkStores = false;
  for (Value out : task.getOutputs()) {
    auto type = cast<MemRefType>(out.getType());
    ShardRegion region{out, out, ShardRegion::Whole, {}, {}};
    if (out.getDefiningOp<memref::SubViewOp>()) {
      // Recover the projected axis from the view itself. Arbitrary views
      // remain exact operands and already include their own offset.
      for (int64_t axis = 0; axis < type.getRank(); ++axis) {
        auto slab = getSlabRegion(out, axis);
        if (!slab)
          continue;
        auto start = getConstantIntValue(slab->offset);
        auto size = getConstantIntValue(slab->extent);
        int64_t end;
        if (!start || !size || *start < 0 || *size < 0 ||
            llvm::AddOverflow(*start, *size, end))
          continue;
        auto parent = cast<MemRefType>(slab->base.getType());
        if (!parent.isDynamicDim(axis) && end > parent.getDimSize(axis))
          return task.emitOpError()
                 << "region mismatch for output " << slots.size()
                 << ": view exceeds logical extent";
        region = {slab->base, out, axis, b.getIndexAttr(*start),
                  b.getIndexAttr(end)};
        break;
      }
    } else if (type.getRank() && (!part || part.getValue())) {
      if (!type.isDynamicDim(0) && range[0] != range[1] &&
          range[1] > type.getDimSize(0))
        return task.emitError()
               << "task's outRanges [" << range[0] << ", " << range[1]
               << ") exceed dimension 0 of its output " << type;
      region = {out, out, 0, b.getIndexAttr(range[0]),
                b.getIndexAttr(range[1])};
      checkStores |= range[0] || range[1] != type.getDimSize(0);
    }
    slots.push_back(region);
  }
  // A narrowed transport of an unsliced operand needs a coordinate proof.
  if (auto *unknown = collectBufferAccesses(task, effects)) {
    if (checkStores)
      return unknown->emitOpError(
          "cannot establish partitioned write footprint");
    effects.clear();
    return success();
  }
  if (checkStores)
    for (const auto &access : effects) {
      if (!access.isWrite)
        continue;
      Value out = resolveTaskOperand(task, access.memref);
      for (auto [i, r] : llvm::enumerate(slots)) {
        if (out != r.written || r.whole() || r.sliced())
          continue;
        if (auto store = dyn_cast<memref::StoreOp>(access.op)) {
          auto index = getConstantIntValue(store.getIndices().front());
          if (index && *index >= range[0] && *index < range[1])
            continue;
        }
        if (!accessesOwnedCoordinate(access.op, task, r, out))
          return task.emitOpError() << "region mismatch for output " << i
                                    << ": cannot prove store inside outRanges";
      }
    }
  return success();
}

FailureOr<ShardRegion> getShardRegion(TaskOp task, unsigned i) {
  Builder b(task.getContext());
  auto range = task.getRangeOperands();
  auto endpoint = [&](int n) -> OpFoldResult {
    if (range.empty())
      return b.getIndexAttr(task.getOutRanges()[n]);
    return range[n];
  };
  ShardRegion r{
      task.getActualBuffer()[i], task.getOutputs()[i],
      task->getAttrOfType<DenseI64ArrayAttr>("outputPartitionDims")[i],
      endpoint(0), endpoint(1)};
  auto mismatch = [&](StringRef why) -> FailureOr<ShardRegion> {
    return task.emitOpError()
           << "region mismatch for output " << i << ": " << why;
  };
  auto type = cast<MemRefType>(r.logical.getType());
  if (r.axis < 0) {
    auto alloc = r.written.getDefiningOp<memref::AllocOp>();
    if (!alloc || !type.getLayout().isIdentity())
      return mismatch("expected private reduction allocation");
    unsigned n = 0;
    for (int64_t d = 0; d < type.getRank(); ++d)
      if (type.isDynamicDim(d) &&
          !matchesDimension(alloc.getDynamicSizes()[n++], r.logical, d))
        return mismatch("private reduction extent differs from destination");
    return r;
  }
  auto lo = getConstantIntValue(r.start), hi = getConstantIntValue(r.end);
  if ((lo && *lo < 0) || (hi && (*hi < 0 || (lo && *lo > *hi))))
    return mismatch("invalid endpoints");
  if (hi && !type.isDynamicDim(r.axis) && *hi > type.getDimSize(r.axis))
    return mismatch("transfer exceeds the logical extent");
  if (!r.sliced())
    return r;
  if (!matchesShardSlice(r, r.written))
    return mismatch(
        "expected a complete unit-stride slab matching the transfer");
  return r;
}

} // namespace mlir::dhir

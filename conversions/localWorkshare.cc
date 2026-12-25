#include "conversions/localWorkshare.h"
#include "includes/dhirOps.h"
#include "includes/clusterConfig.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "runtimeMemoryGuards.h"
#include "analysis/localWorkshareAnalysis.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/MapVector.h"
#include <cstdint>
#include <optional>

namespace mlir::dhir {
namespace local_workshare {

// Transforms local thread scheduling following the resolution of MPI ownership
// and index rebasing. For 3-D rectangular pointwise loop nests, this pass
// distributes outer row iterations across threads while preserving contiguous
// inner column loops for SIMD vectorization, replacing linearized coordinate
// decomposition and eliminating integer division/modulo overhead. Buffer
// independence is not inferred solely from distinct SSA values; dynamic
// disambiguation guards are synthesized to verify storage disjointness at
// runtime prior to executing the optimized schedule.

inline std::optional<int64_t> constant(Value v) {
  if (auto t = dyn_cast<IntegerType>(v.getType()); t && t.getWidth() > 64)
    return std::nullopt;
  return getConstantIntValue(v);
}

inline bool outside(Value v, Operation *root) {
  Operation *owner = v.getDefiningOp();
  if (auto arg = dyn_cast<BlockArgument>(v))
    owner = arg.getOwner()->getParentOp();
  return owner && !root->isAncestor(owner);
}

// Affine lowering often introduces side-effect-free definitions between loop
// headers. Hoist only speculatable operations whose transitive operands are
// invariant with respect to all induction variables within the enclosing loop
// nest.
inline bool canHoist(Value v, Operation *root) {
  if (outside(v, root))
    return true;
  Operation *def = v.getDefiningOp();
  if (!def || def->getNumRegions() || !isPure(def))
    return false;
  return llvm::all_of(def->getOperands(),
                      [&](Value x) { return canHoist(x, root); });
}

inline Value hoist(Value v, Operation *root, IRRewriter &b, IRMapping &map) {
  if (outside(v, root))
    return v;
  if (map.contains(v))
    return map.lookup(v);
  Operation *def = v.getDefiningOp();
  for (Value x : def->getOperands()) {
    Value h = hoist(x, root, b, map);
    if (h != x)
      map.map(x, h);
  }
  b.clone(*def, map);
  return map.lookup(v);
}

using Guards = RuntimeMemoryGuards;

// Matches an affine offset expression relative to an atomic base value.
// Reassociation of addition operations across narrowing casts is prohibited,
// as modular arithmetic composed with sign extension violates affine linear
// equivalence. Specifically, an index_cast over an integer addition is treated
// as an atomic base expression to preserve wrapping semantics.
struct Expr {
  Value base;
  int64_t offset;
};
inline Expr expression(Value v) {
  if (auto c = constant(v))
    return {{}, *c};
  if (auto c = v.getDefiningOp<arith::IndexCastOp>())
    return {c.getIn(), 0};
  auto base = [](Value v) {
    if (auto c = v.getDefiningOp<arith::IndexCastOp>())
      return c.getIn();
    return v;
  };
  if (auto a = v.getDefiningOp<arith::AddIOp>()) {
    if (auto c = constant(a.getRhs()))
      return {base(a.getLhs()), *c};
    if (auto c = constant(a.getLhs()))
      return {base(a.getRhs()), *c};
  }
  return {v, 0};
}

inline bool narrowColumnRange(scf::ForOp col) {
  if (constant(col.getLowerBound()) != 0 || constant(col.getStep()) != 1)
    return false;
  if (auto ub = constant(col.getUpperBound()))
    return *ub >= 0 && *ub <= INT32_MAX;
  Value bound = col.getUpperBound();
  if (auto add = bound.getDefiningOp<arith::AddIOp>()) {
    auto c = constant(add.getRhs());
    if (!c || *c < -1 || *c > 0)
      return false;
    bound = add.getLhs();
  }
  auto cast = bound.getDefiningOp<arith::IndexCastOp>();
  auto t = cast ? dyn_cast<IntegerType>(cast.getIn().getType()) : IntegerType();
  return t && t.getWidth() <= 32;
}

inline bool columnCastsAreWideEnough(Value v) {
  // The induction variable range proof is established for signed 32-bit
  // indices. Reject narrower intermediate integer types (e.g., index -> i8 ->
  // index) where modular truncation could alter boundary conditions.
  if (auto t = dyn_cast<IntegerType>(v.getType()))
    if (t.getWidth() < 32)
      return false;
  if (auto cast = v.getDefiningOp<arith::IndexCastOp>())
    return columnCastsAreWideEnough(cast.getIn());
  if (auto add = v.getDefiningOp<arith::AddIOp>())
    return columnCastsAreWideEnough(add.getLhs()) &&
           columnCastsAreWideEnough(add.getRhs());
  return true;
}

inline std::optional<int64_t> columnOffset(Value v, Value iv) {
  if (auto cast = v.getDefiningOp<arith::IndexCastOp>())
    v = cast.getIn();
  auto add = v.getDefiningOp<arith::AddIOp>();
  if (!add)
    return std::nullopt;
  Value base = add.getLhs();
  auto delta = constant(add.getRhs());
  if (!delta) {
    delta = constant(add.getLhs());
    base = add.getRhs();
  }
  if (!delta || (*delta != -1 && *delta != 1))
    return std::nullopt;
  if (auto cast = base.getDefiningOp<arith::IndexCastOp>())
    base = cast.getIn();
  if (base != iv || !columnCastsAreWideEnough(v))
    return std::nullopt;
  return delta;
}

inline bool boundaryCondition(Value cond, scf::ForOp col, int64_t delta) {
  auto cmp = cond.getDefiningOp<arith::CmpIOp>();
  if (!cmp || !columnCastsAreWideEnough(cmp.getLhs()))
    return false;
  Expr lhs = expression(cmp.getLhs()), rhs = expression(cmp.getRhs());
  if (lhs.base != col.getInductionVar() || lhs.offset != 0)
    return false;
  if (delta == -1)
    return cmp.getPredicate() == arith::CmpIPredicate::sgt && !rhs.base &&
           rhs.offset == 0;
  Expr ub = expression(col.getUpperBound());
  return delta == 1 && cmp.getPredicate() == arith::CmpIPredicate::slt &&
         rhs.base == ub.base && rhs.offset == ub.offset - 1;
}

inline void normalizeColumns(scf::ForOp col, IRRewriter &b) {
  Location loc = col.getLoc();
  bool narrowSafe = narrowColumnRange(col), split = false;
  SmallVector<scf::IfOp> candidates;
  for (Operation &op : col.getBody()->without_terminator())
    if (auto branch = dyn_cast<scf::IfOp>(op))
      candidates.push_back(branch);
  for (auto branch : candidates) {
    if (branch.getNumResults() != 1 || !branch.elseBlock())
      continue;
    auto ty = dyn_cast<scf::YieldOp>(branch.thenBlock()->getTerminator());
    auto ey = dyn_cast<scf::YieldOp>(branch.elseBlock()->getTerminator());
    auto ld = ty.getOperand(0).getDefiningOp<memref::LoadOp>();
    auto center = ey.getOperand(0).getDefiningOp<memref::LoadOp>();
    if (!ld || !center || center->getBlock() != col.getBody() ||
        ld->getBlock() != branch.thenBlock() ||
        ld.getMemRef() != center.getMemRef() ||
        ld.getIndices().size() != center.getIndices().size() ||
        !branch.elseBlock()->without_terminator().empty())
      continue;
    bool pure = true;
    for (Operation &op : branch.thenBlock()->without_terminator())
      if (&op != ld.getOperation() &&
          (op.getNumRegions() || !isPure(&op) || !isSpeculatable(&op)))
        pure = false;
    if (!pure)
      continue;
    int changed = -1;
    for (unsigned d = 0; d < ld.getIndices().size(); ++d)
      if (ld.getIndices()[d] != center.getIndices()[d]) {
        if (changed != -1) {
          changed = -2;
          break;
        }
        changed = d;
      }
    if (changed < 0)
      continue;
    b.setInsertionPoint(branch);
    IRMapping map;
    for (Operation &op : branch.thenBlock()->without_terminator())
      if (&op != ld.getOperation())
        b.clone(op, map);
    SmallVector<Value> indices(center.getIndices());
    Value neighbor = map.lookupOrDefault(ld.getIndices()[changed]);
    auto delta = columnOffset(ld.getIndices()[changed], col.getInductionVar());
    bool columnNeighbor =
        narrowSafe && center.getIndices()[changed] == col.getInductionVar() &&
        delta && boundaryCondition(branch.getCondition(), col, *delta);
    if (columnNeighbor) {
      Value offset = b.create<arith::ConstantIndexOp>(loc, *delta);
      neighbor = b.create<arith::AddIOp>(loc, col.getInductionVar(), offset);
    }
    auto select = b.create<arith::SelectOp>(loc, branch.getCondition(),
                                            neighbor, indices[changed]);
    if (columnNeighbor) {
      select->setAttr("dhir.column_neighbor", b.getUnitAttr());
      split = true;
    }
    indices[changed] = select;
    Value result = b.create<memref::LoadOp>(loc, ld.getMemRef(), indices);
    b.replaceOp(branch, result);
  }
  // Hoist loop-invariant index and predicate computations—strictly excluding
  // memory access operations—above the inner column loop.
  for (Operation &op :
       llvm::make_early_inc_range(col.getBody()->without_terminator()))
    if (!op.getNumRegions() && isPure(&op) &&
        llvm::all_of(op.getOperands(),
                     [&](Value v) { return outside(v, col); }))
      op.moveBefore(col);
  if (!split)
    return;
  b.setInsertionPoint(col);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  Value leftEnd = b.create<arith::MinSIOp>(loc, col.getUpperBound(), one);
  Value last = b.create<arith::SubIOp>(loc, col.getUpperBound(), one);
  Value rightStart = b.create<arith::MaxSIOp>(loc, leftEnd, last);
  SmallVector<Value> lbs{col.getLowerBound(), leftEnd, rightStart};
  SmallVector<Value> ubs{leftEnd, rightStart, col.getUpperBound()};
  for (unsigned part = 0; part < 3; ++part) {
    b.setInsertionPoint(col);
    auto loop = b.create<scf::ForOp>(loc, lbs[part], ubs[part], one);
    IRMapping map;
    map.map(col.getInductionVar(), loop.getInductionVar());
    b.setInsertionPointToStart(loop.getBody());
    for (Operation &op : col.getBody()->without_terminator()) {
      if (op.hasAttr("dhir.column_neighbor") && part == 1) {
        auto select = cast<arith::SelectOp>(op);
        map.map(select.getResult(), map.lookupOrDefault(select.getTrueValue()));
      } else {
        Operation *cloned = b.clone(op, map);
        cloned->removeAttr("dhir.column_neighbor");
      }
    }
  }
  b.eraseOp(col);
}

inline void transformGeneral(LocalWorksharePlan &plan, IRRewriter &b) {
  auto outer = plan.outer;
  Location loc = outer.getLoc();
  b.setInsertionPoint(outer);
  IRMapping boundsMap;
  SmallVector<std::pair<Value, Value>> bounds{
      {outer.getLowerBound()[0], outer.getUpperBound()[0]}};
  for (auto loop : plan.inner)
    bounds.push_back({hoist(loop.getLowerBound(), outer, b, boundsMap),
                      hoist(loop.getUpperBound(), outer, b, boundsMap)});
  Guards guards(b, loc);
  llvm::MapVector<Value, std::pair<Value, Value>> spans;
  for (Value mem : llvm::concat<Value>(plan.memory.reads, plan.memory.writes))
    if (!spans.count(mem))
      spans[mem] = guards.span(mem);
  for (auto [a, c] : plan.runtimeDisjoint)
    guards.disjoint(spans[a], spans[c]);

  SmallVector<Value> extents;
  Value points = guards.one;
  auto limit =
      b.create<arith::ConstantIntOp>(loc, INT64_MAX - plan.tileSize, 64);
  for (auto [lb, ub] : bounds) {
    Value lo = guards.i64(lb), hi = guards.i64(ub);
    // Guard subtraction, tiling, and increment overflow; invalid or empty
    // ranges fall back.
    guards.require(guards.cmp(arith::CmpIPredicate::sge, lo, guards.zero));
    guards.require(guards.cmp(arith::CmpIPredicate::sge, hi, lo));
    guards.require(guards.cmp(arith::CmpIPredicate::sle, hi, limit));
    Value extent = b.create<arith::SubIOp>(loc, hi, lo);
    extents.push_back(extent);
    points = guards.mul(points, extent);
  }
  Value workers = extents[1];
  if (plan.tileSize != 1) {
    auto extra = b.create<arith::ConstantIntOp>(loc, plan.tileSize - 1, 64);
    auto divisor = b.create<arith::ConstantIntOp>(loc, plan.tileSize, 64);
    workers =
        b.create<arith::DivUIOp>(loc, guards.add(workers, extra), divisor);
  }
  // Local CPU policy only; fallback preserves the original schedule.
  guards.require(guards.cmp(arith::CmpIPredicate::ugt, workers, extents[0]));
  guards.require(guards.cmp(arith::CmpIPredicate::uge, points,
                            b.create<arith::ConstantIntOp>(loc, 4096, 64)));
  auto branch = b.create<scf::IfOp>(loc, guards.valid, true);
  branch->setAttr("dhir.local_workshare_general_guard", b.getUnitAttr());
  b.setInsertionPointToStart(branch.elseBlock());
  b.clone(*outer);
  b.setInsertionPointToStart(branch.thenBlock());
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  Value tileStep = b.create<arith::ConstantIndexOp>(loc, plan.tileSize);
  auto workersLoop = b.create<scf::ParallelOp>(loc, ValueRange{bounds[1].first},
                                               ValueRange{bounds[1].second},
                                               ValueRange{tileStep});
  workersLoop->setAttr("dhir.local_workshare_general", b.getUnitAttr());
  b.setInsertionPointToStart(workersLoop.getBody());
  auto layers =
      b.create<scf::ForOp>(loc, bounds[0].first, bounds[0].second, one);
  b.setInsertionPointToStart(layers.getBody());
  IRMapping mapping;
  mapping.map(outer.getInductionVars()[0], layers.getInductionVar());
  for (Operation &op : outer.getBody()->without_terminator()) {
    if (&op == plan.inner.front().getOperation())
      break;
    b.clone(op, mapping);
  }
  Value workerIV = workersLoop.getInductionVars()[0];
  if (plan.tileSize != 1) {
    auto end = b.create<arith::MinSIOp>(
        loc, bounds[1].second,
        b.create<arith::AddIOp>(loc, workerIV, tileStep));
    auto columns = b.create<scf::ForOp>(loc, workerIV, end, one);
    columns->setAttr("dhir.local_column_tile", b.getUnitAttr());
    b.setInsertionPointToStart(columns.getBody());
    workerIV = columns.getInductionVar();
  }
  mapping.map(plan.inner.front().getInductionVar(), workerIV);
  scf::ForOp newColumn;
  for (Operation &op : plan.inner.front().getBody()->without_terminator()) {
    auto *cloned = b.clone(op, mapping);
    if (plan.inner.size() == 2 && &op == plan.inner[1].getOperation())
      newColumn = cast<scf::ForOp>(cloned);
  }
  // Preserve branchless column peeling for clean 3-D bands with no
  // read-after-write.
  if (newColumn && plan.inner.size() == 2) {
    bool readsWritten = llvm::any_of(plan.memory.writes, [&](Value w) {
      return llvm::is_contained(plan.memory.reads, w);
    });
    bool nestedLoop = false;
    newColumn.getBody()->walk([&](Operation *op) {
      if (isa<scf::ForOp, scf::WhileOp>(op))
        nestedLoop = true;
    });
    if (!readsWritten && !nestedLoop)
      normalizeColumns(newColumn, b);
  }
  b.eraseOp(outer);
}
} // namespace local_workshare

#define GEN_PASS_DEF_LOCALWORKSHAREPASS
#include "dialect/Passes.h.inc"
struct LocalWorksharePass : impl::LocalWorksharePassBase<LocalWorksharePass> {
  using LocalWorksharePassBase::LocalWorksharePassBase;
  void runOnOperation() override {
    SmallVector<scf::ParallelOp> candidates;
    getOperation()->walk([&](scf::ParallelOp op) { candidates.push_back(op); });
    IRRewriter b(&getContext());
    for (auto op : candidates) {
      bool alreadyGuarded = false;
      bool isCpuRegion = false;
      bool isGpuRegion = false;
      for (Operation *p = op; p; p = p->getParentOp()) {
        if (p->hasAttr("dhir.local_workshare_general_guard") ||
            p->hasAttr("dhir.local_workshare_general")) {
          alreadyGuarded = true;
          break;
        }
        if (isa<gpu::GPUModuleOp, gpu::LaunchOp>(p)) {
          isGpuRegion = true;
          break;
        }
        if (p->hasAttr("dhir.local_cpu_region")) {
          isCpuRegion = true;
          break;
        }
        if (auto task = dyn_cast<dhir::TaskOp>(p)) {
          auto target = dyn_cast<TargetDeviceSpecAttr>(task.getTarget());
          isCpuRegion = target && !deviceHasGpus(target);
          break;
        }
      }
      if (alreadyGuarded || isGpuRegion || !isCpuRegion)
        continue;
      auto plan = analyzeLocalWorkshare(op);
      if (plan.proof.isProven())
        for (Value mem :
             llvm::concat<Value>(plan.memory.reads, plan.memory.writes))
          if (!RuntimeMemoryGuards::supports(mem))
            plan.proof = {ProofStatus::Unknown,
                          "lowering:unsupported-memory-layout-or-type"};
      if (printDecisions)
        llvm::errs() << "[local-workshare] "
                     << (plan.proof.isProven() ? "accepted " : "refused ")
                     << plan.proof.reason << "\n";
      if (!plan.proof.isProven())
        continue;
      local_workshare::transformGeneral(plan, b);
      getOperation()->setAttr("dhir.local_workshare_optimized",
                              b.getUnitAttr());
    }
  }
};
} // namespace mlir::dhir

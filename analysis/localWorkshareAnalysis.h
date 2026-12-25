#ifndef DHIR_LOCAL_WORKSHARE_ANALYSIS_H
#define DHIR_LOCAL_WORKSHARE_ANALYSIS_H

#include "accessDependence.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace mlir::dhir {

inline bool definedOutsideBand(Value value, Operation *scope) {
  Operation *owner = value.getDefiningOp();
  if (auto arg = dyn_cast<BlockArgument>(value))
    owner = arg.getOwner()->getParentOp();
  return owner && owner != scope && !scope->isAncestor(owner);
}

inline bool canHoistBandBound(Value value, Operation *scope) {
  if (definedOutsideBand(value, scope))
    return true;
  auto *op = value.getDefiningOp();
  return op && !op->getNumRegions() && isPure(op) &&
         llvm::all_of(op->getOperands(), [&](Value operand) {
           return canHoistBandBound(operand, scope);
         });
}

// Matches a perfectly nested loop with only pure invariant header ops.
inline scf::ForOp nextWorkshareLoop(Block *body) {
  scf::ForOp result;
  for (Operation &op : body->without_terminator()) {
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (result || loop.getNumResults())
        return {};
      result = loop;
    } else if (result || op.getNumRegions() || !isPure(&op))
      return {};
  }
  return result;
}

struct LocalWorksharePlan {
  AccessProof proof{ProofStatus::Unknown, "not-a-rectangular-band"};
  scf::ParallelOp outer;
  SmallVector<scf::ForOp> inner;
  ScalarAccessSummary memory;
  SmallVector<std::pair<Value, Value>> runtimeDisjoint;
  // 2-D bands tile columns for locality; deeper bands share the first inner
  // dim.
  int64_t tileSize = 1;
};

inline LocalWorksharePlan analyzeLocalWorkshare(scf::ParallelOp outer) {
  LocalWorksharePlan plan;
  plan.outer = outer;
  auto refuse = [&](llvm::StringLiteral reason) {
    plan.proof = {ProofStatus::Unknown, reason};
    return plan;
  };
  if (outer.getNumLoops() != 1 || outer.getNumResults() ||
      getConstantIntValue(outer.getStep()[0]) != std::optional<int64_t>(1))
    return refuse("recognition:unsupported-outer-loop");
  Block *body = outer.getBody();
  while (auto loop = nextWorkshareLoop(body)) {
    if (plan.inner.size() == 7)
      return refuse("recognition:band-budget");
    if (!loop.getInductionVar().getType().isIndex() || loop.getUnsignedCmp() ||
        !loop.getInitArgs().empty() ||
        getConstantIntValue(loop.getStep()) != std::optional<int64_t>(1))
      return refuse("recognition:unsupported-step-or-carry");
    for (Value bound : {loop.getLowerBound(), loop.getUpperBound()})
      if (!canHoistBandBound(bound, outer))
        return refuse("proof:nonrectangular-or-unsafe-header");
    plan.inner.push_back(loop);
    body = loop.getBody();
  }
  if (plan.inner.empty())
    return refuse("recognition:no-inner-band");
  bool hasNestedLoopBelowFront = false;
  plan.inner.front().getBody()->walk([&](Operation *op) {
    if (isa<scf::ForOp, scf::WhileOp>(op))
      hasNestedLoopBelowFront = true;
  });
  plan.tileSize = (plan.inner.size() == 1 && !hasNestedLoopBelowFront) ? 64 : 1;
  plan.memory = summarizeScalarAccesses(outer, [&](Operation *op) {
    if (isa<scf::IfOp>(op))
      return true;
    if (op == plan.inner.front())
      return true;
    // Nested scf.for loops move intact with the (outer, inner.front) point.
    return isa<scf::ForOp>(op) && plan.inner.front()->isProperAncestor(op);
  });
  if (!plan.memory.proof.isProven())
    return refuse("proof:unsupported-effect-or-region");
  if (plan.memory.writes.empty())
    return refuse("recognition:no-output");
  if (plan.memory.accesses.size() > 256)
    return refuse("proof:access-budget");
  for (const auto &access : plan.memory.accesses) {
    if (!plan.inner.front()->isAncestor(access.op))
      return refuse("proof:effectful-header");
    if (!definedOutsideBand(access.memref, outer))
      return refuse("proof:iteration-local-storage");
  }

  AliasAnalysis aliases(outer->getParentOp());
  auto &accesses = plan.memory.accesses;
  for (unsigned i = 0; i < accesses.size(); ++i) {
    for (unsigned j = i; j < accesses.size(); ++j) {
      const auto &a = accesses[i], &b = accesses[j];
      if (!a.writes && !b.writes)
        continue;
      if (a.memref == b.memref) {
        // Verify WAW (including self-dependence), RAW, and WAR along both moved
        // IVs.
        for (Value iv : {outer.getInductionVars()[0],
                         plan.inner.front().getInductionVar()})
          if (!disjointIterationSlices(a.indices, b.indices, iv).isProven()) {
            // Row slices on later nodes subtract the same loop-invariant
            // starting row from the global IV. This is still injective.
            bool sameRow = llvm::any_of(
                llvm::zip(a.indices, b.indices), [&](auto indices) {
                  auto [lhs, rhs] = indices;
                  auto sub = lhs.template getDefiningOp<arith::SubIOp>();
                  return lhs == rhs && sub && sub.getLhs() == iv &&
                         definedOutsideBand(sub.getRhs(), outer);
                });
            if (!sameRow)
              return refuse("proof:cross-iteration-access");
          }
      } else if (!disjointStorage(aliases, a.memref, b.memref).isProven()) {
        auto pair = std::make_pair(a.memref, b.memref);
        auto reverse = std::make_pair(b.memref, a.memref);
        if (!llvm::is_contained(plan.runtimeDisjoint, pair) &&
            !llvm::is_contained(plan.runtimeDisjoint, reverse))
          plan.runtimeDisjoint.push_back(pair);
      }
    }
  }
  plan.proof = {ProofStatus::Proven, "proof:independent-worksharing-slices"};
  return plan;
}

} // namespace mlir::dhir
#endif

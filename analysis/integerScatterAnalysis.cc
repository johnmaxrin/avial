#include "analysis/integerScatterAnalysis.h"

namespace mlir::dhir {
IntegerScatterPlan
analyzeIntegerScatter(scf::ForOp loop,
                      const llvm::SmallPtrSetImpl<Value> &histograms) {
  IntegerScatterPlan plan;
  auto refuse = [&](llvm::StringLiteral reason) {
    plan.proof = {ProofStatus::Unknown, reason};
    return plan;
  };
  IntegerAttr step;
  if (!loop.getInductionVar().getType().isIndex() || loop.getUnsignedCmp() ||
      !loop.getInitArgs().empty() ||
      !matchPattern(loop.getStep(), m_Constant(&step)) || step.getInt() != 1)
    return refuse("unsupported-scatter-step-or-carry");

  auto summary = summarizeScfAccesses(loop);
  const auto &accesses = summary.accesses;
  const auto &writes = summary.writes;
  llvm::SmallPtrSet<Operation *, 8> reductionLoads;
  if (!summary.proof.isProven())
    return refuse("unsupported-scatter-effect");

  AliasAnalysis aliases(loop->getParentOp());
  for (const ScalarAccess &access : accesses) {
    if (!access.writes || !histograms.contains(access.memref))
      continue;
    auto store = dyn_cast<memref::StoreOp>(access.op);
    if (!store)
      return refuse("unsupported-scatter-op");
    auto reduction = matchIntegerReduction(store, &aliases);
    if (!reduction)
      return refuse("unsupported-scatter-combiner");
    auto target = llvm::find_if(plan.reductions, [&](const auto &target) {
      return target.buffer == access.memref;
    });
    if (target == plan.reductions.end())
      plan.reductions.push_back({access.memref, reduction->kind});
    else if (target->kind != reduction->kind)
      return refuse("mixed-combiners-on-one-target");
    reductionLoads.insert(reduction->accumulator);
  }
  if (plan.reductions.empty())
    return refuse("no-histogram-update");
  for (const ScalarAccess &access : accesses)
    if (histograms.contains(access.memref) && !access.writes &&
        !reductionLoads.contains(access.op))
      return refuse("observed-accumulator-state");

  for (Value written : writes) {
    if (!definedOutsideScope(written, loop))
      return refuse("iteration-local-buffer");
    if (!histograms.contains(written))
      plan.ordinaryWrites.push_back(written);
    for (const ScalarAccess &a : accesses) {
      if (a.memref == written) {
        if (histograms.contains(written))
          continue;
        for (const ScalarAccess &b : accesses)
          if (b.memref == written && (a.writes || b.writes) &&
              !disjointIterationSlices(a.indices, b.indices,
                                       loop.getInductionVar())
                   .isProven())
            return refuse("ordinary-output-has-cross-iteration-access");
      } else if (!disjointStorage(aliases, written, a.memref).isProven()) {
        if (!definedOutsideScope(a.memref, loop))
          return refuse("iteration-local-alias");
        auto pair = std::make_pair(written, a.memref);
        auto reverse = std::make_pair(a.memref, written);
        if (!llvm::is_contained(plan.runtimeDisjoint, pair) &&
            !llvm::is_contained(plan.runtimeDisjoint, reverse))
          plan.runtimeDisjoint.push_back(pair);
      }
    }
  }
  plan.proof = {ProofStatus::Proven,
                "integer-scatter-with-independent-outputs"};
  return plan;
}

} // namespace mlir::dhir

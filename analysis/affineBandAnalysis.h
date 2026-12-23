#ifndef DHIR_AFFINE_BAND_ANALYSIS_H
#define DHIR_AFFINE_BAND_ANALYSIS_H

#include "accessProof.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/LoopUtils.h"

namespace mlir::dhir {

inline bool &printAffineBandDecisions() {
  static bool enabled = false;
  return enabled;
}

struct AffineBandPlan {
  AccessProof proof{ProofStatus::Unknown, "unsupported-band"};
  SmallVector<affine::AffineForOp> loops;
  SmallVector<unsigned> permutation;
  SmallVector<Value> outputs;
  unsigned parallelLoops = 0;
};

// Analyze a top-level rectangular band without modifying it. Distinct memrefs
// must be proven non-aliasing before dependence checks; self-dependences are included.
inline AffineBandPlan analyzeAffineBand(affine::AffineForOp outer) {
  AffineBandPlan plan;
  affine::getPerfectlyNestedLoops(plan.loops, outer);
  auto refuse = [&](llvm::StringLiteral reason) {
    plan.proof = {ProofStatus::Unknown, reason};
    return plan;
  };
  if (plan.loops.size() < 2)
    return refuse("not-a-loop-band");
  if (outer->getParentOfType<affine::AffineForOp>())
    return refuse("nested-affine-band");
  for (auto loop : plan.loops) {
    if (loop.getStepAsInt() != 1 || loop.getNumRegionIterArgs())
      return refuse("unsupported-step-or-carry");
    for (Value bound : loop.getLowerBoundOperands())
      if (!outer.isDefinedOutsideOfLoop(bound))
        return refuse("nonrectangular-band");
    for (Value bound : loop.getUpperBoundOperands())
      if (!outer.isDefinedOutsideOfLoop(bound))
        return refuse("nonrectangular-band");
  }

  SmallVector<affine::MemRefAccess> accesses;
  for (Operation &op : plan.loops.back().getBody()->without_terminator()) {
    if (isa<affine::AffineLoadOp, affine::AffineStoreOp>(op)) {
      accesses.emplace_back(&op);
      auto type = cast<MemRefType>(accesses.back().memref.getType());
      if (!type.getLayout().isIdentity())
        return refuse("unsupported-access-layout");
      if (accesses.back().isStore() &&
          !llvm::is_contained(plan.outputs, accesses.back().memref))
        plan.outputs.push_back(accesses.back().memref);
    } else if (op.getNumRegions() || !isMemoryEffectFree(&op)) {
      return refuse("unsupported-body-effect-or-region");
    }
  }
  if (plan.outputs.empty())
    return refuse("no-written-output");

  AliasAnalysis aliases(outer->getParentOp());
  for (const auto &src : accesses)
    for (const auto &dst : accesses)
      if ((src.isStore() || dst.isStore()) && src.memref != dst.memref &&
          !disjointStorage(aliases, src.memref, dst.memref).isProven())
        return refuse("unproven-storage-independence");

  SmallVector<bool> parallel(plan.loops.size(), true);
  for (const auto &src : accesses) {
    for (const auto &dst : accesses) {
      if ((!src.isStore() && !dst.isStore()) || src.memref != dst.memref)
        continue;
      for (unsigned depth = 1; depth <= plan.loops.size(); ++depth) {
        SmallVector<affine::DependenceComponent, 2> components;
        auto result = affine::checkMemrefAccessDependence(
            src, dst, depth, nullptr, &components);
        if (result.value == affine::DependenceResult::Failure)
          return refuse("unknown-affine-dependence");
        if (result.value == affine::DependenceResult::NoDependence)
          continue;
        if (components.size() != plan.loops.size())
          return refuse("incomplete-dependence-components");
        for (auto [i, component] : llvm::enumerate(components))
          if (component.lb != 0 || component.ub != 0)
            parallel[i] = false;
      }
    }
  }
  // Expose hidden outer parallelism while preserving sequential loop order.
  if (parallel.front())
    return refuse("already-outer-parallel");
  plan.parallelLoops = llvm::count(parallel, true);
  if (!plan.parallelLoops)
    return refuse("no-parallel-dimension");
  unsigned nextParallel = 0, nextSequential = plan.parallelLoops;
  for (bool isParallel : parallel)
    plan.permutation.push_back(isParallel ? nextParallel++ : nextSequential++);
  if (!affine::isValidLoopInterchangePermutation(plan.loops, plan.permutation))
    return refuse("illegal-loop-permutation");
  plan.proof = {ProofStatus::Proven, "legal-affine-band-permutation"};
  return plan;
}

} // namespace mlir::dhir

#endif

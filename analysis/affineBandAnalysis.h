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
  SmallVector<std::pair<Value, Value>> runtimeDisjoint;
  unsigned parallelLoops = 0;
};

inline bool supportsRuntimeDisjointMemRef(Value value, Operation *scope) {
  Operation *owner = value.getDefiningOp();
  if (auto arg = dyn_cast<BlockArgument>(value))
    owner = arg.getOwner()->getParentOp();
  if (!owner || owner == scope || scope->isAncestor(owner)) return false;
  auto type = dyn_cast<MemRefType>(value.getType());
  if (!type || !type.getElementType().isIntOrFloat()) return false;
  unsigned bits = type.getElementType().getIntOrFloatBitWidth();
  if (bits != 8 && bits != 16 && bits != 32 && bits != 64) return false;
  if (auto space = type.getMemorySpace()) {
    auto integer = dyn_cast<IntegerAttr>(space);
    if (!integer || integer.getInt() != 0) return false;
  }
  SmallVector<int64_t> strides;
  int64_t offset;
  return succeeded(type.getStridesAndOffset(strides, offset));
}

// Analyze a top-level rectangular band without modifying it. Distinct memrefs must
// be non-aliasing (or recorded in runtimeDisjoint when allowed); self-dependences included.
inline AffineBandPlan analyzeAffineBand(affine::AffineForOp outer,
                                        bool allowRuntimeDisjoint = false) {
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
  bool supportedBody = true;
  plan.loops.back().getBody()->walk([&](Operation *op) {
    if (isa<affine::AffineLoadOp, affine::AffineStoreOp>(op)) {
      accesses.emplace_back(op);
      auto type = cast<MemRefType>(accesses.back().memref.getType());
      if (!type.getLayout().isIdentity())
        supportedBody = false;
      if (accesses.back().isStore() &&
          !llvm::is_contained(plan.outputs, accesses.back().memref))
        plan.outputs.push_back(accesses.back().memref);
    } else if (isa<affine::AffineForOp, affine::AffineIfOp,
                   affine::AffineYieldOp>(op)) {
      return;
    } else if (op->getNumRegions() || !isMemoryEffectFree(op)) {
      supportedBody = false;
    }
  });
  if (!supportedBody)
    return refuse("unsupported-body-effect-or-region");
  if (plan.outputs.empty())
    return refuse("no-written-output");

  AliasAnalysis aliases(outer->getParentOp());
  for (const auto &src : accesses)
    for (const auto &dst : accesses)
      if ((src.isStore() || dst.isStore()) && src.memref != dst.memref) {
        auto sep = disjointStorage(aliases, src.memref, dst.memref);
        if (sep.isProven()) continue;
        if (sep.status == ProofStatus::Disproven || !allowRuntimeDisjoint ||
            !supportsRuntimeDisjointMemRef(src.memref, outer) ||
            !supportsRuntimeDisjointMemRef(dst.memref, outer))
          return refuse("unproven-storage-independence");
        auto pair = std::make_pair(src.memref, dst.memref);
        auto rev = std::make_pair(dst.memref, src.memref);
        if (!llvm::is_contained(plan.runtimeDisjoint, pair) &&
            !llvm::is_contained(plan.runtimeDisjoint, rev))
          plan.runtimeDisjoint.push_back(pair);
      }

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
        if (components.size() < plan.loops.size())
          return refuse("incomplete-dependence-components");
        for (unsigned i = 0; i < plan.loops.size(); ++i)
          if (components[i].lb != 0 || components[i].ub != 0)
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

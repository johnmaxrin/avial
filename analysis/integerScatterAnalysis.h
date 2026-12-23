#ifndef DHIR_INTEGER_SCATTER_ANALYSIS_H
#define DHIR_INTEGER_SCATTER_ANALYSIS_H

#include "accessDependence.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace mlir::dhir {

struct IntegerScatterPlan {
  AccessProof proof{ProofStatus::Unknown, "not-an-integer-scatter"};
  Value histogram;
  SmallVector<Value> ordinaryWrites;
  SmallVector<std::pair<Value, Value>> runtimeDisjoint;
};

inline bool scatterValueDefinedOutside(Value value, Operation *scope) {
  Operation *owner = value.getDefiningOp();
  if (auto arg = dyn_cast<BlockArgument>(value))
    owner = arg.getOwner()->getParentOp();
  return owner && !scope->isAncestor(owner);
}

// Permits only a modular integer sum as shared state; ordinary writes must be
// iteration-disjoint, with possible aliases returned as runtime check obligations.
inline IntegerScatterPlan analyzeIntegerScatter(
    scf::ForOp loop, const llvm::SmallPtrSetImpl<Value> &histograms) {
  IntegerScatterPlan plan;
  auto refuse = [&](llvm::StringLiteral reason) {
    plan.proof = {ProofStatus::Unknown, reason};
    return plan;
  };
  IntegerAttr step;
  if (!loop.getInductionVar().getType().isIndex() || loop.getUnsignedCmp() ||
      !loop.getInitArgs().empty() ||
      !matchPattern(loop.getStep(), m_Constant(&step)) ||
      step.getInt() != 1)
    return refuse("unsupported-scatter-step-or-carry");

  struct Access { Operation *op; Value memref; SmallVector<Value> indices; bool writes; };
  SmallVector<Access> accesses;
  llvm::SetVector<Value> writes;
  llvm::SmallPtrSet<Operation *, 8> reductionLoads;
  bool supported = true;
  loop.getBody()->walk([&](Operation *op) {
    if (auto load = dyn_cast<memref::LoadOp>(op))
      accesses.push_back({op, load.getMemRef(), SmallVector<Value>(load.getIndices()), false});
    else if (auto store = dyn_cast<memref::StoreOp>(op)) {
      accesses.push_back({op, store.getMemRef(), SmallVector<Value>(store.getIndices()), true});
      writes.insert(store.getMemRef());
    } else if (isa<CallOpInterface>(op) ||
               (!isa<scf::ForOp, scf::IfOp, scf::WhileOp>(op) &&
                (op->getNumRegions() || !isMemoryEffectFree(op))))
      supported = false;
  });
  if (!supported)
    return refuse("unsupported-scatter-effect");

  for (const Access &access : accesses) {
    if (!access.writes || !histograms.contains(access.memref))
      continue;
    if (plan.histogram && plan.histogram != access.memref)
      return refuse("multiple-histograms");
    plan.histogram = access.memref;
    auto store = cast<memref::StoreOp>(access.op);
    auto type = cast<MemRefType>(access.memref.getType());
    auto add = store.getValueToStore().getDefiningOp<arith::AddIOp>();
    if (!isa<IntegerType>(type.getElementType()) || !add || !add->hasOneUse() ||
        add.hasNoSignedWrap() || add.hasNoUnsignedWrap())
      return refuse("unsupported-scatter-combiner");
    auto sameCell = [&](Value value) -> memref::LoadOp {
      auto load = value.getDefiningOp<memref::LoadOp>();
      if (!load || load.getMemRef() != access.memref ||
          load.getIndices().size() != access.indices.size()) return {};
      for (auto [a, b] : llvm::zip(load.getIndices(), access.indices))
        if (!equalIndexExpressions(a, b).isProven()) return {};
      return load;
    };
    auto lhs = sameCell(add.getLhs()), rhs = sameCell(add.getRhs());
    if (bool(lhs) == bool(rhs))
      return refuse("not-an-additive-rmw");
    auto load = lhs ? lhs : rhs;
    if (!loop->isAncestor(load) || !load->hasOneUse())
      return refuse("observed-accumulator-state");
    reductionLoads.insert(load);
  }
  if (!plan.histogram)
    return refuse("no-histogram-update");
  for (const Access &access : accesses)
    if (access.memref == plan.histogram && !access.writes &&
        !reductionLoads.contains(access.op))
      return refuse("observed-accumulator-state");

  AliasAnalysis aliases(loop->getParentOp());
  for (Value written : writes) {
    if (!scatterValueDefinedOutside(written, loop))
      return refuse("iteration-local-buffer");
    if (written != plan.histogram)
      plan.ordinaryWrites.push_back(written);
    for (const Access &a : accesses) {
      if (a.memref == written) {
        if (written == plan.histogram) continue;
        for (const Access &b : accesses)
          if (b.memref == written && (a.writes || b.writes) &&
              !disjointIterationSlices(a.indices, b.indices,
                                       loop.getInductionVar()).isProven())
            return refuse("ordinary-output-has-cross-iteration-access");
      } else if (!disjointStorage(aliases, written, a.memref).isProven()) {
        if (!scatterValueDefinedOutside(a.memref, loop))
          return refuse("iteration-local-alias");
        auto pair = std::make_pair(written, a.memref);
        auto reverse = std::make_pair(a.memref, written);
        if (!llvm::is_contained(plan.runtimeDisjoint, pair) &&
            !llvm::is_contained(plan.runtimeDisjoint, reverse))
          plan.runtimeDisjoint.push_back(pair);
      }
    }
  }
  plan.proof = {ProofStatus::Proven, "integer-scatter-with-independent-outputs"};
  return plan;
}

} // namespace mlir::dhir
#endif

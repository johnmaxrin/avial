#include "conversions/entryGuard.h"
#include "analysis/accessProof.h"
#include "analysis/bodyWrites.h"
#include "analysis/depGraph.h"
#include "includes/dhirDialect.h"
#include "includes/dhirOps.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::dhir {
// Snapshot the ordered computation before introducing any parallelism.
AliasDecision
guardArgumentAliases(Operation *scope, bool requireLayoutGuard,
                     func::FuncOp original, ArrayRef<Value> splitOutputs,
                     ArrayRef<std::pair<Value, Value>> requiredPairs) {
  using D = AliasDecision;
  auto func = dyn_cast<func::FuncOp>(scope);
  if ((!func && !isa<ScheduleOp>(scope)) ||
      !scope->getRegion(0).hasOneBlock() || (func && func.getNumResults() != 0))
    return D::Unsupported;
  Block &entry = scope->getRegion(0).front();
  // Never copy a supplied task or communication into an ordered arm. A
  // top-level user replicate with a plain captured loop can instead be
  // expanded to its original loop in that arm.
  if (entry
          .walk([&](Operation *op) {
            if (auto rep = dyn_cast<ReplicateOp>(op)) {
              if (rep->getBlock() != &entry ||
                  rep.getRegion().front().getNumArguments())
                return WalkResult::interrupt();
              return WalkResult::advance();
            }
            if (isa<YieldOp>(op) &&
                isa<ReplicateOp, ScheduleOp>(op->getParentOp()))
              return WalkResult::advance();
            return isa_and_nonnull<DhirDialect>(op->getDialect()) ||
                           op->getName().getDialectNamespace() == "mpi"
                       ? WalkResult::interrupt()
                       : WalkResult::advance();
          })
          .wasInterrupted())
    return D::Unsupported;

  SmallVector<Value> args;
  for (auto arg : entry.getArguments())
    if (isa<BaseMemRefType>(arg.getType()) && !arg.use_empty())
      args.push_back(arg);
  if (args.size() < 2)
    return requireLayoutGuard || !requiredPairs.empty() ? D::Unsupported
                                                        : D::Independent;

  DenseSet<Value> written;
  bool unknown = false;

  auto record = [&](Value value) {
    SmallVector<Value> bases;
    if (!collectUnderlyingMemRefs(value, bases, nullptr, nullptr,
                                  ViewTraversal::Contained))
      unknown = true;
    written.insert(bases.begin(), bases.end());
  };
  if (!splitOutputs.empty()) {
    // Structured placement already knows its actual distributed writes.
    // Counting each region operand as a write would also vote on read-only
    // inputs, even for a computation producing only fresh private storage.
    for (Value value : splitOutputs)
      record(value);
  } else {
    for (Operation &op : entry.without_terminator()) {
      SmallVector<Value> reads, writes;
      if (!isa<affine::AffineForOp, scf::ForOp, linalg::LinalgOp, ReplicateOp>(
              op))
        continue;
      collectMemoryEffects(&op, reads, writes, unknown);
      for (Value value : writes)
        record(value);
    }
  }

  SmallVector<Value> pairs;
  // One vote per unordered pair, even when several rewrites need the same
  // check. A required pair outside the live entry descriptors forces rollback.
  DenseSet<std::pair<Value, Value>> pending(requiredPairs.begin(),
                                            requiredPairs.end());
  for (auto [i, a] : llvm::enumerate(args))
    for (Value b : ArrayRef<Value>(args).drop_front(i + 1)) {
      bool required = pending.erase({a, b});
      required |= pending.erase({b, a});
      if (!required && !unknown && !written.contains(a) && !written.contains(b))
        continue;
      if (!supportsRuntimeDisjointLayout(a) ||
          !supportsRuntimeDisjointLayout(b))
        return D::Unsupported;
      pairs.push_back(a);
      pairs.push_back(b);
    }
  if (!pending.empty())
    return D::Unsupported;
  if (pairs.empty())
    return requireLayoutGuard ? D::Unsupported : D::Independent;

  // An arbitrary reinterpretation need not lie inside the descriptor used
  // for the span check. Do not justify a split using that check.
  if (entry
          .walk(
              [](memref::ReinterpretCastOp) { return WalkResult::interrupt(); })
          .wasInterrupted())
    return D::Unsupported;

  IRRewriter builder(scope->getContext());
  builder.setInsertionPointToStart(&entry);
  auto branch = DisjointOp::create(builder, scope->getLoc(), pairs);
  for (Region &region : branch->getRegions()) {
    builder.createBlock(&region);
    YieldOp::create(builder, scope->getLoc());
  }
  IRMapping fallback;
  builder.setInsertionPoint(branch.getOrdered().front().getTerminator());
  if (original) {
    fallback.map(original.getArguments(), entry.getArguments());
    for (Operation &op : original.front().without_terminator())
      builder.clone(op, fallback);
  }
  for (Operation &op : llvm::make_early_inc_range(
           llvm::make_range(std::next(branch->getIterator()),
                            entry.getTerminator()->getIterator()))) {
    if (!original) {
      if (auto rep = dyn_cast<ReplicateOp>(op)) {
        for (auto &child : rep.getRegion().front().without_terminator())
          builder.clone(child, fallback);
      } else
        builder.clone(op, fallback);
    }
    builder.moveOpBefore(&op, branch.getDistributed().front().getTerminator());
  }
  return D::Guarded;
}

} // namespace mlir::dhir

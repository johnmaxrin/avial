#ifndef DHIR_OWNERSHIP_ANALYSIS_H
#define DHIR_OWNERSHIP_ANALYSIS_H

// ===========================================================================
// Per-output, per-version distributed OWNERSHIP decision.
//
// Following a partitioned level execution, each rank retains only its local
// shard. Whether this shard must be transferred prior to the next consumer
// depends on the access pattern of subsequent readers for this specific buffer
// version:
//
//   * only same-owner shard readers            -> retain shard locally
//   * externally observable terminal outputs   -> assemble on root node
//   * whole-buffer / cross-owner / unpartitioned readers -> materialize across
//   all ranks
//
// Residency changes when a version is synchronized. A separate verified
// per-input plan owns any face exchanges required before loop exit.

#include "analysis/depGraph.h"
#include "analysis/accessProof.h"
#include "analysis/scheduleControl.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "llvm/ADT/SmallVector.h"
#include <algorithm>
#include <limits>
#include <string>

namespace mlir {
namespace dhir {
// The strategies for handling a produced output version at level
// synchronization, ordered from least to most communication overhead.
enum class OwnershipKind {
  RetainOwnedShard,  // zero communication: each rank retains its written slab
  MaterializeOnRoot, // gather and assemble buffer onto root rank 0
  MaterializeOnAllRanks // assemble on root, then broadcast to all participating
                        // ranks
};

inline llvm::StringRef ownershipKindName(OwnershipKind k) {
  switch (k) {
  case OwnershipKind::RetainOwnedShard:
    return "RetainOwnedShard";
  case OwnershipKind::MaterializeOnRoot:
    return "MaterializeOnRoot";
  case OwnershipKind::MaterializeOnAllRanks:
    return "MaterializeOnAllRanks";
  }
  return "MaterializeOnAllRanks";
}

// Ownership decision for a single (task, output-index) buffer version.
struct OutputOwnership {
  OwnershipKind kind = OwnershipKind::MaterializeOnAllRanks;
  int64_t partitionDim = -1; // axis sharded by the producer

  // Explicit emission directives so consumers do not need to infer intent.
  bool needsRootGather = true; // send owner shards to root (assemble)
  bool needsAllRanksBroadcast =
      true; // broadcast assembled buffer from root to workers
  std::string reason;
};

// ------------------------------------------------------------------
// Structural helpers (alias-aware, dynamic-shape safe).
// ------------------------------------------------------------------

inline mlir::Attribute taskPlacement(mlir::Operation *op) {
  if (auto taskOp = mlir::dyn_cast_or_null<mlir::dhir::TaskOp>(op))
    return taskOp.getTarget();
  return mlir::Attribute();
}

// Locates the enclosing operation scope that encapsulates all potential
// readers: the parent ScheduleOp if available, or the outermost ancestor below
// ModuleOp.
inline mlir::Operation *ownershipScope(mlir::Operation *op) {
  mlir::Operation *best = op->getParentOp();
  for (mlir::Operation *p = best; p; p = p->getParentOp()) {
    if (mlir::isa<mlir::dhir::ScheduleOp>(p))
      return p;
    if (!mlir::isa<mlir::ModuleOp>(p))
      best = p;
  }
  return best;
}

// ===================================================================
// PROFITABILITY FALLBACK: Decline distribution for communication-dominated
// regions where collective transfer overhead cannot be amortized.
//
// While sharding analysis determines communication mechanics for partitioned
// buffers, partition selection determines whether a region should be
// sharded initially. Post-hoc communication elision risks leaving partial
// buffers ungathered, causing subsequent readers to observe incomplete data.
// Declining distribution before partitioning avoids this risk entirely by
// preserving the original replicated loop structure: each rank redundantly
// computes the complete output, satisfying all local readers without
// introducing sharding, ownership, or aliasing hazards. A conservative
// decline decision affects execution speed rather than program correctness.
//
// Two structural, IR-driven rules are evaluated under a common precondition,
// without kernel-specific heuristics or weakened dependence constraints
// (the ReplicateOp loop-independence proof is reused to drive thread-level
// rather than rank-level parallelism):
//
//   PRECONDITION (All rules): All output buffers produced by the region
//     are consumed by replicated code. Distributing the region would
//     therefore require a global assemble-and-broadcast across all ranks
//     to materialize the full buffer. This mirrors the MaterializeOnAllRanks
//     condition identified in ShardOwnership::decide, evaluated here prior
//     to lowering.
//
//   RULE 1 ("Dead Payload"): The region writes to strictly fewer axes
//     than the gather operation moves. When gather operations transfer
//     full rank-R volumes while the kernel only writes across D < R axes,
//     communication volume scales asymptotically as O(N^(R-D)) relative
//     to computed work. For large problem sizes, communication overhead
//     dominates computational throughput. (Example: Gaussian elimination
//     updating a 1D column slice within a 2D matrix).
//
//   RULE 2 ("Constant Fill"): The region computes no dynamic values and
//     only stores loop-invariant constants. Sharding distributes no
//     arithmetic while still paying the full collective materialization
//     cost. Local redundant initialization is strictly faster than
//     network transfer. (Example: zero-initializing accumulators in K-means).
//
// The policy uses dimensional and structural analysis rather than static
// cost modeling, ensuring robustness when dynamic buffer shapes and runtime
// loop counts prevent static FLOP and byte quantification.
//
// CONSERVATIVE SAFEGUARDS:
//   * Non-uniform iteration cost: If an unwritten dimension has a small
//     static bound or iterations have high computational intensity,
//     Rule 1 may decline distribution even if partitioning would be
//     profitable; the region executes redundantly and correctly.
//   * Interprocedural calls: Function calls inside the region inhibit
//     declining, as work volume cannot be analyzed locally.
//   * Syntactic store indexing: Unrecognized store patterns (e.g. copies,
//     aliased views, or unresolvable indexing) inhibit declining and
//     retain default distribution.
//   * Reductions and scatters: Partial-reduction and scatter outputs are
//     excluded; their transfers perform accumulation rather than redundant
//     buffer gathering.
//   Any ambiguous condition defaults to distribution, preserving baseline
//   lowering behavior.
//
// SOUNDNESS OF REDUNDANT EXECUTION:
// Redundant recomputation is deterministic (free of call operations and
// side effects) and all input operands originate from replicated state
// already consistent across ranks. In addition, computing the entire
// output space on each rank guarantees that all buffer elements are
// fully defined, preventing uninitialized memory reads.
// ===================================================================

struct DistributionDecision {
  bool distribute = true;
  llvm::StringRef rule = "none"; // Specific profitability rule applied.
  std::string reason;
  // Dimensional metrics recorded for diagnostic auditing.
  int64_t writtenDims = -1;
  int64_t outputRank = -1;
};

// Determines whether `op` is nested within a distributed region (either an
// already-lowered dhir.task or a pending dhir.replicate). During lowering,
// both operations coexist; recognizing both prevents unlowered sibling
// replicates from being incorrectly classified as replicated code.
inline bool isInsideDistributedRegion(mlir::Operation *op) {
  for (mlir::Operation *p = op->getParentOp(); p; p = p->getParentOp())
    if (mlir::isa<mlir::dhir::TaskOp, mlir::dhir::ReplicateOp>(p))
      return true;
  return false;
}

// Pre-lowering counterpart to hasUndistributedReaderIn: determines whether
// `base` (or an alias resolving to the same underlying allocation) is read
// by code executing on all ranks. Uses alias analysis via getMemRefAccess.
// Returns false if readers cannot be conclusively established, ensuring
// conservative retention of distribution.
inline bool hasReplicatedReaderPreLowering(mlir::Operation *scope,
                                           mlir::Value base,
                                           mlir::Operation *origin,
                                           const DependencyGraph &graph) {
  if (!scope || !base)
    return false; // Precondition unverified; retain distribution.
  bool found = false;
  scope->walk([&](mlir::Operation *op) {
    if (found)
      return mlir::WalkResult::interrupt();
    if (mlir::isa<mlir::dhir::TaskOp, mlir::dhir::ReplicateOp>(op) ||
        isInsideDistributedRegion(op))
      return mlir::WalkResult::advance();
    if (inMutuallyExclusiveRankAgreedBranch(origin, op, scope, &graph))
      return mlir::WalkResult::advance();
    for (mlir::Value operand : op->getOperands()) {
      if (!mlir::isa<mlir::MemRefType>(operand.getType()))
        continue;
      if (uniqueBufferBase(operand) != base)
        continue;
      auto memory = dyn_cast<MemoryEffectOpInterface>(op);
      if (memory && memory.getEffectOnValue<MemoryEffects::Read>(operand)) {
        found = true;
        return mlir::WalkResult::interrupt();
      }
    }
    return mlir::WalkResult::advance();
  });
  return found;
}

// Determines whether `value` varies across loop iterations internal to
// `region`. Returns true for loop induction variables and dependent
// intermediate values defined inside `region`. Values defined outside
// (such as kernel arguments, outer loop variables, or constants) are
// invariant across this region's execution.
inline bool varsWithinRegion(mlir::Operation *region, mlir::Value value,
                             unsigned depth = 0) {
  if (depth > 24)
    return true; // Recursion limit reached; assume varying.
  if (!region || !value)
    return true;
  if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(value)) {
    mlir::Operation *owner = arg.getOwner()->getParentOp();
    // Block arguments belonging to nested blocks represent induction
    // variables or region-carried loop state.
    return owner && region->isAncestor(owner);
  }
  mlir::Operation *def = value.getDefiningOp();
  if (!def || !region->isAncestor(def))
    return false; // Defined externally; invariant across region execution.
  for (mlir::Value operand : def->getOperands())
    if (varsWithinRegion(region, operand, depth + 1))
      return true;
  return false;
}

// Counts the number of distinct dimensions of `out` modified by stores
// within `region` whose index expressions vary across inner iterations.
// The count is unioned across all stores to conservatively overestimate
// written axes (favoring distribution).
//
// Returns -1 if store indices cannot be statically verified (such as
// indirect stores through views, copies, or unhandled access patterns),
// which prevents distribution from being declined.
inline int64_t countVaryingStoreDims(mlir::Operation *region, mlir::Value out) {
  auto type = out ? mlir::dyn_cast<mlir::MemRefType>(out.getType())
                  : mlir::MemRefType();
  if (!region || !out || !type)
    return -1;
  mlir::Value base = uniqueBufferBase(out);
  llvm::SmallVector<bool> varying(type.getRank(), false);
  bool sawStore = false;
  bool unclear = false;

  region->walk([&](mlir::Operation *op) {
    mlir::Value target;
    llvm::SmallVector<mlir::Value> indices;
    if (auto st = mlir::dyn_cast<mlir::memref::StoreOp>(op)) {
      target = st.getMemRef();
      indices.assign(st.getIndices().begin(), st.getIndices().end());
    } else if (auto st = mlir::dyn_cast<mlir::affine::AffineStoreOp>(op)) {
      target = st.getMemRef();
      indices.assign(st.getMapOperands().begin(), st.getMapOperands().end());
    } else if (auto cp = mlir::dyn_cast<mlir::memref::CopyOp>(op)) {
      // Full-buffer copy operations are not represented by the
      // element-wise store proxy.
      if (uniqueBufferBase(cp.getTarget()) == base)
        unclear = true;
      return;
    } else
      return;

    if (uniqueBufferBase(target) != base)
      return;
    if (target != out) {
      // Target accesses the base allocation via an alias or view.
      unclear = true;
      return;
    }
    sawStore = true;

    if (auto affineStore = mlir::dyn_cast<mlir::affine::AffineStoreOp>(op)) {
      // In affine stores, dimension d corresponds to the d-th affine
      // map result. Mark dimension d varying if any dependent operand
      // varies within the region.
      mlir::AffineMap map = affineStore.getAffineMap();
      if ((int64_t)map.getNumResults() != type.getRank()) {
        unclear = true;
        return;
      }
      for (int64_t d = 0; d < type.getRank(); ++d) {
        mlir::AffineExpr expr = map.getResult(d);
        for (unsigned pos = 0; pos < indices.size(); ++pos) {
          bool used = pos < map.getNumDims()
                          ? expr.isFunctionOfDim(pos)
                          : expr.isFunctionOfSymbol(pos - map.getNumDims());
          if (used && varsWithinRegion(region, indices[pos])) {
            varying[d] = true;
            break;
          }
        }
      }
      return;
    }

    if ((int64_t)indices.size() != type.getRank()) {
      unclear = true;
      return;
    }
    for (int64_t d = 0; d < type.getRank(); ++d)
      if (varsWithinRegion(region, indices[d]))
        varying[d] = true;
  });

  if (unclear || !sawStore)
    return -1;
  int64_t count = 0;
  for (bool v : varying)
    if (v)
      ++count;
  return count;
}

// Identifies whether `region` performs constant initialization (fill),
// storing only loop-invariant values into memory. Such regions involve
// no distributed arithmetic to offset buffer gather/scatter overhead.
//
// Verification is structural: control-flow and terminators are ignored,
// stores must write region-invariant values, and all other operations
// must be side-effect free (excluding loads, copies, calls, and allocations).
inline bool isConstantFillRegion(mlir::Operation *region) {
  if (!region)
    return false;
  bool fill = true;
  bool sawStore = false;
  region->walk([&](mlir::Operation *op) {
    if (!fill)
      return mlir::WalkResult::interrupt();
    if (op == region)
      return mlir::WalkResult::advance();
    if (mlir::isa<mlir::scf::ForOp, mlir::affine::AffineForOp,
                  mlir::scf::ParallelOp>(op)) {
      // Loop carrying values represents iterative computation rather
      // than pure initialization.
      if (op->getNumResults() != 0) {
        fill = false;
        return mlir::WalkResult::interrupt();
      }
      return mlir::WalkResult::advance();
    }
    if (op->hasTrait<mlir::OpTrait::IsTerminator>())
      return mlir::WalkResult::advance();

    mlir::Value stored;
    if (auto st = mlir::dyn_cast<mlir::memref::StoreOp>(op))
      stored = st.getValue();
    else if (auto st = mlir::dyn_cast<mlir::affine::AffineStoreOp>(op))
      stored = st.getValue();
    if (stored) {
      sawStore = true;
      if (varsWithinRegion(region, stored)) {
        fill = false;
        return mlir::WalkResult::interrupt();
      }
      return mlir::WalkResult::advance();
    }

    // Remaining operations must be purely computational (e.g. constant
    // definitions or index calculations) without side effects.
    if (!mlir::isMemoryEffectFree(op)) {
      fill = false;
      return mlir::WalkResult::interrupt();
    }
    return mlir::WalkResult::advance();
  });
  return fill && sawStore;
}

// Evaluates whether `op` should be distributed or executed locally.
// `outs` specifies declared output buffers and `partialReduceOut` indicates
// per-output scatter/reduction status.
inline DistributionDecision
decideDistribution(mlir::dhir::ReplicateOp op, llvm::ArrayRef<mlir::Value> outs,
                   llvm::ArrayRef<bool> partialReduceOut, bool isStencil,
                   bool profitability) {
  DistributionDecision keep;
  mlir::Operation *region = op.getOperation();

  if (!profitability) {
    keep.reason = "policy off (--profitability-fallback not given)";
    return keep;
  }
  if (isStencil) {
    keep.reason = "stencil: halo contract owns this region";
    return keep;
  }
  if (outs.empty()) {
    keep.reason = "no declared outputs";
    return keep;
  }
  for (bool pr : partialReduceOut)
    if (pr) {
      keep.reason = "scatter/reduction output: the transfer is a "
                    "sum, which IS the distribution";
      return keep;
    }
  // Functions containing calls cannot be statically audited for work volume.
  bool sawCall = false;
  region->walk([&](mlir::Operation *inner) {
    if (mlir::isa<mlir::CallOpInterface>(inner))
      sawCall = true;
  });
  if (sawCall) {
    keep.reason = "region contains a call: work not analysable";
    return keep;
  }

  // PRECONDITION: All outputs must have replicated readers, requiring
  // complete buffer gathering and broadcasting if distributed.
  mlir::Operation *scope = ownershipScope(region);
  // The task graph does not exist yet. Recheck enclosing SCF votes before
  // excluding readers in the opposite arm, exactly as in planShards.
  DependencyGraph graph;
  if (auto schedule = dyn_cast<ScheduleOp>(scope)) {
    for (auto *parent = region->getParentOp(); parent && parent != scope;
         parent = parent->getParentOp()) {
      if (auto branch = dyn_cast<scf::IfOp>(parent)) {
        auto pairs = verifyScfVote(branch, schedule);
        if (!pairs.empty())
          graph.guards.try_emplace(branch, std::move(pairs));
      }
    }
  }
  for (mlir::Value out : outs) {
    mlir::Value base = uniqueBufferBase(out);
    if (!base || !hasReplicatedReaderPreLowering(scope, base, region, graph)) {
      keep.reason = "an output has no proven replicated reader; "
                    "its shard may not need materializing";
      return keep;
    }
  }

  // RULE 2: Constant fill regions contain no arithmetic to distribute.
  if (isConstantFillRegion(region)) {
    DistributionDecision decline;
    decline.distribute = false;
    decline.rule = "constant-fill";
    decline.reason = "region only stores region-invariant values, so "
                     "sharding distributes no arithmetic while still "
                     "materializing every output on every rank";
    return decline;
  }

  // RULE 1: Lower-dimensional writes relative to gathered buffer volume.
  // Requiring this condition across all outputs ensures that partially-written
  // buffers do not trigger false declines.
  int64_t minWritten = std::numeric_limits<int64_t>::max();
  int64_t maxRank = 0;
  for (mlir::Value out : outs) {
    auto type = mlir::dyn_cast<mlir::MemRefType>(out.getType());
    if (!type) {
      keep.reason = "output is not a ranked memref";
      return keep;
    }
    int64_t written = countVaryingStoreDims(region, out);
    if (written < 0) {
      keep.reason = "output's written axes could not be established";
      return keep;
    }
    if (written >= type.getRank()) {
      keep.writtenDims = written;
      keep.outputRank = type.getRank();
      keep.reason = "output is written on every axis the transfer "
                    "moves: payload matches the work produced";
      return keep;
    }
    minWritten = std::min(minWritten, written);
    maxRank = std::max(maxRank, type.getRank());
  }

  DistributionDecision decline;
  decline.distribute = false;
  decline.rule = "dead-payload";
  decline.writtenDims = minWritten;
  decline.outputRank = maxRank;
  decline.reason = "region writes a lower-dimensional slice than the "
                   "gather moves, so the payload grows faster than the "
                   "work being distributed";
  return decline;
}

// Emits diagnostic logging for partition decisions under
// --print-distribution-decisions.
inline void logDistributionDecision(mlir::dhir::ReplicateOp op,
                                    const DistributionDecision &d,
                                    int64_t numDevices, bool print) {
  if (!print)
    return;
  llvm::StringRef schedule = "<unknown>";
  if (auto sch = op->getParentOfType<mlir::dhir::ScheduleOp>())
    schedule = sch.getScheduleName();
  int64_t repId = -1;
  if (auto attr = op->getAttrOfType<mlir::IntegerAttr>("replicateID"))
    repId = attr.getInt();
  llvm::errs() << "[distribute] schedule=" << schedule << " repId=" << repId
               << " P=" << numDevices << " -> "
               << (d.distribute ? "DISTRIBUTE" : "DECLINE")
               << " rule=" << d.rule;
  if (d.writtenDims >= 0)
    llvm::errs() << " writtenDims=" << d.writtenDims
                 << " outputRank=" << d.outputRank;
  llvm::errs() << " (" << d.reason << ")\n";
}

} // namespace dhir
} // namespace mlir

#endif // DHIR_OWNERSHIP_ANALYSIS_H

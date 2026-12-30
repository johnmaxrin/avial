#pragma once

#include "analysis/kernelPlacement.h"
#include "analysis/scheduleControl.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace mlir::dhir {

struct ScfCandidate {
  scf::ForOp loop;
  ScfShardPlan proof;
};
using ScfCandidates = SmallVector<ScfCandidate, 2>;
// A failed whole-loop proof is provisional until projection and SCC
// separation have had a chance to distribute the same computation.
using ScfRejections = DenseMap<Operation *, StringRef>;

ScfCandidates describeScfLoops(func::FuncOp func, LoopRecipes &recipes,
                               bool hostOnly, ScfRejections &rejected);
void materializeScf(func::FuncOp func, ArrayRef<ScfCandidate> candidates,
                    const KernelPlacements &placements, int64_t &repId);
void distributeSCCs(func::FuncOp func, int64_t &repId, int64_t messageWork,
                    ScfRejections &rejected);
// Every returned pair must be checked even if neither loop becomes a task.
GuardPairs splitCpuOutputs(func::FuncOp func);

} // namespace mlir::dhir

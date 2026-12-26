#pragma once

#include "analysis/kernelPlacement.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace mlir::dhir {

struct ScfCandidate {
  scf::ForOp loop;
  ScfShardPlan proof;
};
using ScfCandidates = SmallVector<ScfCandidate, 2>;

ScfCandidates describeScfLoops(func::FuncOp func, LoopRecipes &recipes,
                               bool hostOnly);
void materializeScf(func::FuncOp func, ArrayRef<ScfCandidate> candidates,
                    const KernelPlacements &placements, int64_t &repId);
void distributeSCCs(func::FuncOp func, int64_t &repId, int64_t messageWork);
bool splitCpuOutputs(func::FuncOp func);

} // namespace mlir::dhir

#pragma once

#include "analysis/accessProof.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace mlir::dhir {

struct SCCSplitPlan {
  AccessProof proof{ProofStatus::Unknown, "scc:not-a-candidate"};
  scf::ForOp loop;
  SmallVector<Operation *> independentOps;
  SmallVector<Operation *> cyclicOps;
  SmallVector<Value> materializedValues;
  SmallVector<std::pair<Value, Value>> runtimeDisjoint;
};

// Decomposes an scf.for body into acyclic and cyclic SCCs over SSA, iter_arg,
// and memory edges. Only scalar values may cross the split; MayAlias pairs are
// recorded in runtimeDisjoint when allowed.
SCCSplitPlan analyzeSCCDistribution(scf::ForOp loop,
                                    bool allowRuntimeDisjoint = false);

} // namespace mlir::dhir

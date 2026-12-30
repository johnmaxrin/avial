#pragma once

#include "analysis/shardRegion.h"
#include "mlir/Analysis/AliasAnalysis.h"

namespace mlir::dhir {
struct DependencyGraph;
struct TaskOpInfo;
enum class IntegerReductionKind;
struct ReductionCompletion {
  IntegerReductionKind kind;
  // Indexed by logical device. Seeded owner zero precedes every fold.
  SmallVector<Value, 2> partials;
};

// Check a complete group on the same schedule revision as the access summary.
FailureOr<ReductionCompletion>
planReductionCompletion(const DependencyGraph &graph, const TaskOpInfo &leader,
                        unsigned output, const ShardAccesses &accesses,
                        AliasAnalysis &aliases);
} // namespace mlir::dhir

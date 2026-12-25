#pragma once

#include "analysis/arrayPartitionAnalysis.h"
#include "analysis/shardRegion.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace mlir::dhir {
struct DependencyGraph;

// Indexed by logical node. Cuts are taken from the consuming group after
// checking equality with each field's writers. This keeps every operand live
// at the exchange even when the next writer follows the consumer in the IR.
struct HaloOwner {
  OpFoldResult start, end;
  int64_t left = 0, right = 0;
};
struct InputHaloExchange {
  Value base;
  int64_t axis;
  SmallVector<HaloOwner> owners;
};
// Verified on the same task body. Discard both snapshots together on rewrite.
using ShardRegions = DenseMap<Operation *, SmallVector<ShardRegion>>;
using ShardAccesses = DenseMap<Operation *, SmallVector<BufferAccess>>;

// Loop membership and complete input exchanges, frozen before MPI lowering.
// Each exchange runs once, at the level containing its group's first owner.
class ResidentStencilPlan {
  DenseMap<Operation *, SmallVector<InputHaloExchange, 1>> inputs;
  llvm::SmallPtrSet<Operation *, 8> loops;

public:
  LogicalResult build(Operation *scope, const DependencyGraph &graph,
                      const ShardRegions &regions,
                      const ShardAccesses &accesses, bool print);
  bool contains(Operation *loop) const { return loops.contains(loop); }
  ArrayRef<InputHaloExchange> lookup(Operation *task) const {
    auto it = inputs.find(task);
    return it == inputs.end() ? ArrayRef<InputHaloExchange>() : it->second;
  }
};
} // namespace mlir::dhir

#pragma once

#include "analysis/shardRegion.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace mlir::dhir {
struct DependencyGraph;
class ScheduleObservations;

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
// Loop membership and complete input exchanges, frozen before MPI lowering.
// Each exchange runs once, at the level containing its group's first owner.
class LoopResidencyPlan {
  DenseMap<Operation *, SmallVector<InputHaloExchange, 1>> inputs;
  // Whole fields available on logical node zero, in collective order. These
  // precede the first face exchange and run only when the loop executes.
  DenseMap<Operation *, SmallVector<Value>> publications;
  llvm::SmallPtrSet<Operation *, 8> loops;

public:
  LogicalResult build(Operation *scope, const DependencyGraph &graph,
                      const ShardRegions &regions,
                      const ShardAccesses &accesses,
                      ScheduleObservations &inventory, bool print);
  bool contains(Operation *loop) const { return loops.contains(loop); }
  ArrayRef<Value> initialPublications(Operation *loop) const {
    auto it = publications.find(loop);
    return it == publications.end() ? ArrayRef<Value>() : it->second;
  }
  ArrayRef<InputHaloExchange> lookup(Operation *task) const {
    auto it = inputs.find(task);
    return it == inputs.end() ? ArrayRef<InputHaloExchange>() : it->second;
  }
};
} // namespace mlir::dhir

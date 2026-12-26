#pragma once

#include "includes/outputDelivery.h"
#include "analysis/depGraph.h"
#include "analysis/shardRegion.h"
#include "mlir/Analysis/AliasAnalysis.h"

namespace mlir::dhir {

struct ScalarDeliveryPlan;

// A serial read whose possible storage cannot be enumerated would prevent
// safe inference of a new peer delivery after direct task formation.
bool hasUnresolvedRead(Operation *op);

// One immutable schedule revision. A task observes its operands at the task
// boundary, including old cells that a conditional write can leave in a slab.
// A null view denotes an unnamed effect, never an empty set of locations.
struct BufferObservation {
  enum Kind { Read, RootRead, Write, Release, Escape, Opaque, Task } kind;
  Operation *op;
  Value view, base;
};

struct OutputDemand {
  Operation *serialReader = nullptr;
  bool rootReader = false;
  OutputDelivery directReader = OutputDelivery::Local;
  bool laterStage = false;
  bool unresolvedAlias = false;
  bool afterLoop = false;
  bool serialConflictInLoop = false;
};

using DirectTransfers = DenseMap<Operation *, SmallVector<OutputDelivery>>;

class ScheduleObservations {
  ScheduleOp scope;
  AliasAnalysis aliases;
  SmallVector<BufferObservation> observations;
  DenseMap<Operation *, unsigned> stages;
  DenseMap<Operation *, TaskOpInfo> tasks;
  DenseMap<Value, SmallVector<unsigned>> byBase;
  SmallVector<unsigned> external, unknown;

  void add(Operation *op, Value view, BufferObservation::Kind kind);
  LogicalResult collectTask(TaskOp task, unsigned stage);

public:
  ShardRegions regions;
  ShardAccesses accesses;
  explicit ScheduleObservations(ScheduleOp schedule);
  LogicalResult import(ArrayRef<ScheduleStage> stages,
                       const ScalarDeliveryPlan &scalars);
  const TaskOpInfo &taskInfo(TaskOp task) const {
    return tasks.find(task)->second;
  }
  ArrayRef<BufferObservation> all() const { return observations; }
  // Visit the same alias buckets for both backward demand and forward
  // publication checks. Unknown effects are candidates for every base.
  void
  forPotentialUses(Value base,
                   function_ref<void(const BufferObservation &)> visit) const;
  // Compute demand for this producer's version, including loop backedges.
  // Peer tasks in the same stage need a route-specific footprint proof.
  OutputDemand demand(Operation *producer, Value output,
                      const DependencyGraph &graph);
  // Entry storage actually read on a peer, after applying entry promises
  // and checking potential clobbers, including loop backedges.
  // Every write, release or unknown effect within the loop must be
  // separated under a guard that dominates the preheader.
  bool loopInvariant(Value base, Operation *loop, const ScheduleGuards &guards);
  FailureOr<SmallVector<Value>> entryInputs(const TaskOpInfo &info,
                                            const ScheduleGuards &guards);
  LogicalResult planDirect(const DependencyGraph &graph, DirectTransfers &plan);
};

} // namespace mlir::dhir

#pragma once

#include "includes/outputDelivery.h"
#include "analysis/depGraph.h"
#include "mlir/Analysis/AliasAnalysis.h"

namespace mlir::dhir {

struct ScalarDeliveryPlan;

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
  void collectTask(TaskOp task, unsigned stage);

public:
  ScheduleObservations(ScheduleOp schedule, ArrayRef<ScheduleStage> stages,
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
  LogicalResult planDirect(const DependencyGraph &graph, DirectTransfers &plan);
};

} // namespace mlir::dhir

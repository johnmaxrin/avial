#pragma once

#include "includes/outputDelivery.h"
#include "analysis/depGraph.h"
#include "analysis/bufferAvailability.h"
#include "analysis/loopResidency.h"
#include "analysis/shardRegion.h"
#include "mlir/Analysis/AliasAnalysis.h"

namespace mlir::dhir {

struct ScalarDeliveryPlan;
class VerifiedSchedule;

// A private copy may preserve one partition coordinate even when its
// destination has padding on other axes. Check static bounds before slicing.
struct CopyPath {
  // Disjoint copies may assemble a new field before a further staging copy.
  SmallVector<memref::CopyOp, 2> assembly;
  memref::CopyOp forward;
};
bool preservesCopyAxis(memref::CopyOp copy, int64_t axis);
bool sameCopyAxis(Value base, Value view, int64_t axis);

// A serial read whose possible storage cannot be enumerated would prevent
// safe inference of a new peer delivery after direct task formation.
bool hasUnresolvedRead(Operation *op);

// Check the straight-line storage and use boundary of a host staging copy.
// Placement and schedule import supply their own current reader facts.
bool hasPrivateCopyReaders(memref::CopyOp copy, Operation *scope,
                           function_ref<bool(Operation *, Value)> readOnly,
                           CopyPath *projection = nullptr);

// An entry snapshot may feed a chain of host copies through private storage.
// Every terminal use must be a read-only consumer of the staged version.
bool hasEntryCopyReaders(memref::CopyOp copy, Operation *scope,
                         function_ref<bool(Operation *, Value)> readOnly);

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
  OutputDelivery readers = OutputDelivery::Local;
  Operation *witness = nullptr;
  bool unresolvedAlias = false;
  bool afterLoop = false;
  bool serialConflictInLoop = false;
};

class ScheduleObservations {
  ScheduleOp scope;
  AliasAnalysis aliases;
  SmallVector<BufferObservation> observations;

  DenseMap<Operation *, TaskOpInfo> tasks;
  DenseMap<Value, SmallVector<Operation *>> replacements;
  DenseMap<Value, SmallVector<unsigned>> byBase;
  SmallVector<unsigned> external, unknown;

  void add(Operation *op, Value view, BufferObservation::Kind kind);
  LogicalResult collectTask(TaskOp task);

public:
  const DenseSet<Value> &unescapedGlobals;
  std::optional<BufferAvailability> available;
  ShardRegions regions;
  ShardAccesses accesses;
  ScheduleObservations(ScheduleOp schedule,
                       const DenseSet<Value> &unescapedGlobals);
  LogicalResult import(ArrayRef<Operation *> roots,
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
  // Index definite full definitions after group membership is checked.
  void indexReplacements(const DependencyGraph &graph);
  Operation *replacement(Operation *producer, Value base) const;
  // A successor can inherit the same partial intervals, including untouched
  // cells. Its own input observations still see this producer's version.
  Operation *ownerSuccessor(const TaskOpInfo &producer, unsigned slot,
                            const DependencyGraph &graph) const;
  // Compute demand for this producer's version, including loop backedges.
  // During delivery planning and replay, include the root reads needed to
  // seed peer snapshots. Loop analysis can query the source effects alone.
  OutputDemand demand(Operation *producer, Value output,
                      const DependencyGraph &graph,
                      const EntryInputs *entries = nullptr,
                      const VerifiedSchedule *copies = nullptr,
                      bool traceLocal = false);
  // Recheck the entry promise for these views at the reader, including
  // prior overwrites and clobbers that can reach it on a backedge.
  bool replicatedEntry(TaskOp task, Value base, ArrayRef<Value> reads,
                       const ScheduleGuards &guards);
  // Every write, release or unknown effect within the loop must be
  // separated under a guard that dominates the preheader.
  bool loopInvariant(Value base, Operation *loop, const ScheduleGuards &guards);
  // Entry storage actually read on a peer, after applying entry promises
  // and checking potential clobbers, including loop backedges.
  FailureOr<SmallVector<Value>> entryInputs(const TaskOpInfo &info,
                                            const ScheduleGuards &guards);
};

} // namespace mlir::dhir

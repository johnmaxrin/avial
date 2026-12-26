// The dependences between a dhir.schedule's tasks, and the levels they run in.
#pragma once

#include "includes/dhirOps.h"
#include "analysis/scheduleControl.h"
#include "includes/outputDelivery.h"
#include "mlir/Analysis/AliasAnalysis.h"

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <vector>

namespace mlir {
namespace dhir {

class ScheduleObservations;

enum class TargetType { CPU, GPU };

struct TaskOpInfo {
  mlir::Operation *op = nullptr;
  llvm::SmallVector<mlir::Value> reads;
  llvm::SmallVector<mlir::Value> writes;

  // Buffers a task's body uses without taking them as operands (e.g. the
  // tensor.extract of an interpolation, a load of the whole buffer), and those
  // it writes that are not among its outputs, inputs included. They count for
  // the dependences, and dhir-to-mpi stages them for a GPU task; but `writes`
  // is all it communicates, so on several nodes it rejects a task with
  // capturedWrites (linalg-to-dhir makes what a body writes an output).
  llvm::SmallVector<mlir::Value> capturedReads;
  llvm::SmallVector<mlir::Value> capturedWrites;
  // Boundary reads include nested memory effects, even for values defined
  // in the task. Unlike captures, these need no argument or device staging.
  llvm::SmallVector<Value> memoryReads, entryReads, fullyWritten;
  SmallVector<OutputDelivery> floors;
  unsigned node = 0;

  // The tasks this one depends on, as indices into DependencyGraph::tasks.
  llvm::SmallVector<size_t> deps;
  llvm::SmallVector<Value> actualBuffer, reduceTargets;
  std::optional<int64_t> shardGroup;
  size_t emissionGroup = 0;
  size_t group = 0; // Index of the first member, independent of serialized IDs.
  SmallVector<size_t> strictDeps;
  TargetType target = TargetType::CPU;

  int64_t repId = -1; // Which replicate this task came from, or -1

  // Non-task memory op (e.g. memref.copy): runs on every rank, never
  // communicates.
  bool isMemoryOp = false;
  bool touchesUnknownMemory = false; // Conflicts with every other task

  bool isGPU() const { return target == TargetType::GPU; }
};

// Collect memrefs `op` reads/writes outside itself; true if it touches any
// external memref or has unknown effects. Region ops with memref operands are
// conservatively treated as read+write.
bool collectMemoryEffects(mlir::Operation *op,
                          llvm::SmallVectorImpl<mlir::Value> &reads,
                          llvm::SmallVectorImpl<mlir::Value> &writes,
                          bool &touchesUnknown);

// Set by dhir-opt --debug-depgraph (LLVM_DEBUG is compiled out in release LLVM
// builds).
bool &depGraphDebugEnabled();

#define DHIR_DEPGRAPH_LOG(STMT)                                                \
  do {                                                                         \
    if (::mlir::dhir::depGraphDebugEnabled()) {                                \
      STMT;                                                                    \
    }                                                                          \
  } while (0)

// A part of a schedule's body: a task loop, which is an scf.for of the body
// that contains dhir.tasks, or the ops before, between or after the task loops.
// dhir-to-mpi emits the stages in order, so no op moves past a task loop,
// except that an allocation may be emitted later, where it is first used
// (DeferredAllocations).
struct ScheduleStage {
  mlir::scf::ForOp taskLoop; // Null for the other ops
  // The other ops in program order, without the schedule's terminator; empty
  // for a task loop.
  llvm::SmallVector<mlir::Operation *> ops;

  bool advanced = false;
  bool hasTasks() const {
    return taskLoop || llvm::any_of(ops, llvm::IsaPred<TaskOp>);
  }
};

llvm::SmallVector<ScheduleStage>
getScheduleStages(mlir::dhir::ScheduleOp schedule);

struct ScheduleEvent {
  enum Kind { Serial, Control, Level, Guarded } kind;
  Operation *op;
  size_t index = 0;
};

struct EmissionGroupPlan {
  std::vector<size_t> optimisticLevels;
  std::vector<std::vector<size_t>> conservativeLevels;
  SmallVector<std::pair<Value, Value>> guardPairs;
};

// Returns null for unknown or ambiguous storage.
Value uniqueBufferBase(Value value);

// The dependences between the tasks of one stage of a schedule.
struct DependencyGraph {
  std::vector<TaskOpInfo> tasks;
  DenseMap<Block *, SmallVector<ScheduleEvent>> blocks;
  DenseMap<Operation *, size_t> position;
  // Strict order is also the order on the false arm of an alias check.
  LogicalResult indexSchedule(ScheduleOp schedule, ArrayRef<Operation *> roots,
                              const ScheduleObservations &inventory);
  // Advanced CPU groups are contiguous in tasks. A group is scoped to this
  // graph, one block and one emission region. Valid only after indexSchedule.
  ArrayRef<TaskOpInfo> shards(const TaskOpInfo &member) const;
  const TaskOpInfo *owner(const TaskOpInfo &member, Attribute device) const;
  // Exactly one interval per logical node, in order, with no internal gaps.
  // Callers must still check the two outer endpoints for full coverage.
  bool hasContiguousOwners(const TaskOpInfo &member, ArrayAttr devices) const;
  llvm::DenseMap<size_t, EmissionGroupPlan> guardedGroups;
  ScheduleGuards guards;

  // The levels schedule() makes, each the indices into `tasks` of the tasks
  // that run in it, in program order.
  std::vector<std::vector<size_t>> levels;

  // The tasks of a level; the pointers last while `tasks` is unchanged.
  std::vector<TaskOpInfo *> tasksAt(llvm::ArrayRef<size_t> level);

  // Of a task loop: the first op of its body that runs after the tasks (the
  // first with memory effects after the last task, e.g. a dealloc of
  // dhir-bufferize); null if none. dhir-to-mpi emits it and the ops after it
  // after the levels, in program order.
  mlir::Operation *loopEpilogueStart = nullptr;

  // Whether `op`, of a task loop's body, runs after the tasks.
  bool inLoopEpilogue(mlir::Operation *op) const {
    return loopEpilogueStart && !op->isBeforeInBlock(loopEpilogueStart);
  }

  // True if `op` or an op nested in it uses a result of a scheduled op.
  static bool
  usesScheduledResult(mlir::Operation &op,
                      const llvm::DenseSet<mlir::Operation *> &scheduledOps);

  // Collects the tasks of `stage` and their dependences.
  mlir::LogicalResult build(const ScheduleStage &stage,
                            const ScheduleObservations &inventory);

  // Groups the tasks into `levels`. buildDependencies() only adds
  // edges from a task to later ones, so the graph has no cycle; if that ever
  // changes, a cycle is an error at `scheduleOp` rather than tasks silently
  // left out of every level.
  mlir::LogicalResult schedule(dhir::ScheduleOp scheduleOp);

  // With --debug-depgraph, prints the graph to stderr in DOT format.
  void printDiGraph();

private:
  struct ShardGroup {
    size_t first;
    DenseMap<Attribute, size_t> placements;
  };
  DenseMap<size_t, ShardGroup> shardGroups;
  LogicalResult indexGroups(const ScheduleObservations &inventory,
                            AliasAnalysis &aliases);

  // The tasks in the body of a task loop. The other ops of the body are cloned
  // ahead of all tasks, except those after the last task from the first one
  // with memory effects on, which run after the tasks; only shapes where that
  // keeps program order are accepted.
  mlir::LogicalResult collectLoopTasks(mlir::scf::ForOp taskLoop,
                                       const ScheduleObservations &inventory);

  // The tasks among `ops`, consecutive ops of the schedule's body, and those of
  // the other ops that must stay in order with them: the ones with memory
  // effects (including whole scf.for loops) or that use a result of one. The
  // rest are cloned ahead of all of these.
  mlir::LogicalResult collectTasks(llvm::ArrayRef<mlir::Operation *> ops,
                                   const ScheduleObservations &inventory);

  // Makes task j depend on an earlier task i if j uses a result of i, or if
  // they may touch the same memory and one of them writes it.
  void buildDependencies();
};

} // namespace dhir
} // namespace mlir

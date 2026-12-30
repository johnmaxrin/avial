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
  // the dependences, and dhir-to-mpi gives a GPU task device copies of them;
  // but `writes` is all it communicates, so on several nodes it rejects a task
  // with capturedWrites (linalg-to-dhir makes what a body writes an output).
  llvm::SmallVector<mlir::Value> capturedReads;
  llvm::SmallVector<mlir::Value> capturedWrites;
  // All external SSA uses, including scalar and index values. The payload
  // cloner needs these even when they have no associated memory effect.
  SmallVector<Value, 4> captures;
  // Boundary reads include nested memory effects, even for values defined
  // in the task. Unlike captures, these need no argument or device staging.
  llvm::SmallVector<Value> memoryReads, entryReads, fullyWritten;
  // Ordered write/read pairs between distinct entry descriptors. A peer
  // must prove their bindings separated, including across payload backedges.
  struct EntryDependence {
    Value store, read;
    Operation *writer, *reader;
  };
  SmallVector<EntryDependence, 1> entryDependences;
  // A write and a later read of the same storage would be separated by
  // staging distinct external descriptors in independent device buffers.
  Operation *conflictingDeviceRead = nullptr;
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

// Indexed control tree and the task dependencies in each run.
struct DependencyGraph {
  std::vector<TaskOpInfo> tasks;
  DenseMap<Block *, SmallVector<ScheduleEvent>> blocks;
  DenseMap<Operation *, size_t> position;
  // Strict order is also the order on the false arm of an alias check.
  LogicalResult indexSchedule(ScheduleOp schedule, ArrayRef<Operation *> roots,
                              const ScheduleObservations &inventory);
  // Owner groups are contiguous in tasks. A group is scoped to this
  // graph, one block and one emission region. Valid only after indexSchedule.
  ArrayRef<TaskOpInfo> shards(const TaskOpInfo &member) const;
  const TaskOpInfo *owner(const TaskOpInfo &member, Attribute device) const;
  // Exactly one interval per logical node, in order, with no internal gaps.
  // Callers must still check the two outer endpoints for full coverage.
  bool hasContiguousOwners(const TaskOpInfo &member, ArrayAttr devices) const;
  llvm::DenseMap<size_t, EmissionGroupPlan> guardedGroups;
  ScheduleGuards guards;

  // Topological levels, each the indices into `tasks` of the tasks
  // that run in it, in program order.
  std::vector<std::vector<size_t>> levels;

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
};

} // namespace dhir
} // namespace mlir

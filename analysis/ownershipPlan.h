#pragma once

#include "analysis/depGraph.h"
#include "analysis/regionTransfer.h"
#include "analysis/devicePlan.h"
#include "includes/outputDelivery.h"
#include "analysis/loopResidency.h"
#include "analysis/reductionCompletion.h"

namespace mlir::dhir {

class ScheduleObservations;
struct OutputTransfer {
  // Visibility at completion. The execution point is independent of the
  // destination. Local means there is no assembly at either point.
  OutputDelivery delivery = OutputDelivery::EveryNode;
  std::string reason;
  Operation *reader = nullptr;
  // A retained private field can supply this reader through input faces.
  Operation *windowReader = nullptr;
  // A complete transfer of a set of checked operand views, or an assembly
  // from logical-coordinate intervals. Reduction completion is separate.
  bool exactViews = false;
  std::vector<RegionTransfer> transfers, strictTransfers;
  SmallVector<Operation *> rebuild;
  std::optional<ReductionCompletion> reduction;
  StringRef refreshReason;
  unsigned guardDepth = 0;
  // A complete group can implement publication in one row collective.
  bool allgather = false;
  // Optional shared coordinate when only one matrix column can change.
  Value column;
  // The checked alias fallback may require a publication even if the fast
  // schedule does not. Both paths share a single completion per output.
  bool broadcastOnAlias = false;
  // Non-null only for an unconditional owner in this exact loop. The
  // delivery then applies to the nonempty exit.
  Operation *exitLoop = nullptr;
  bool local() const { return delivery == OutputDelivery::Local; }
  bool publishes(bool conservative = false) const {
    return delivery == OutputDelivery::EveryNode ||
           (conservative && broadcastOnAlias);
  }
  OutputDelivery inlineDelivery() const {
    return exitLoop ? OutputDelivery::Local : delivery;
  }
  // A full replacement or the unconditional next owner of the same cells.
  Operation *materializeAt = nullptr;
};

// The group's verified output slabs supply the cuts at the original copy.
struct OwnerCopy {
  size_t group;
  unsigned slot;
  // For a second copy after assembly, take the same cuts on the assembled
  // source descriptor. The component's original source may already be dead.
  Operation *component = nullptr;
  // A private staging chain can take its cuts from a consuming task group.
  // In that case project both copy operands, including any source offset.
  bool readerCuts = false;
};

struct LevelInputs {
  SmallVector<Value> acquire, release;
};

// Half-open byte intervals relative to the aligned descriptor pointers.
// A matching first byte is safe only for equal, forward, unit-stride lanes
// that read before writing. A shifted overlap can carry a dependence.
struct EntrySpan {
  Value view;
  int64_t begin, end;
};
struct EntryCheck {
  EntrySpan store, read;
  bool allowCoincidence;
};

// Rebuild only descriptor expressions affected by this task's private inputs.
// An if result keeps its original predicate. Each arm lists only the local
// definitions needed for that result, in dependency order.
struct InputProjection {
  Value result;
  SmallVector<Operation *, 2> arms[2];
};
struct InputBindings {
  SmallVector<Value, 2> copies;
  SmallVector<InputProjection, 2> projections;
};

// Immutable transfer plan computed before schedule mutation; unknowns preserve
// baseline transfers.
class VerifiedSchedule {
  class Builder;
  LoopResidencyPlan residency;
  // Serial host copies into private storage used only by node zero.
  DenseSet<Operation *> rootCopies;
  DenseMap<Operation *, OwnerCopy> ownerCopies;
  // Packed entry snapshots consumed by a serial copy at its original site.
  DenseSet<Operation *> stagedCopies;
  // Private copies, keyed by the loop preheader or consuming task.
  EntryInputs snapshots;
  DenseMap<Operation *, InputBindings> bindings;
  DenseMap<Operation *, SmallVector<EntryCheck, 1>> entryChecks;
  DenseMap<std::pair<size_t, unsigned>, LevelInputs> lifetimes;
  // One row per validated group, shared by every contributing owner.
  DenseMap<size_t, SmallVector<OutputTransfer, 1>> outputs;
  DenseMap<Operation *, DevicePlan> devices;
  HostPlans host;
  DenseMap<Operation *, SmallVector<std::pair<size_t, unsigned>>> exits;
  VerifiedSchedule() = default;

public:
  static FailureOr<VerifiedSchedule>
  build(const DependencyGraph &graph, Operation *scope,
        ScheduleObservations &observations, const ShardRegions &regions,
        const ShardAccesses &accesses, bool print);

  bool copyOnRoot(Operation *op) const { return rootCopies.contains(op); }
  const OwnerCopy *ownerCopy(Operation *op) const {
    auto it = ownerCopies.find(op);
    return it == ownerCopies.end() ? nullptr : &it->second;
  }
  bool stageCopy(Operation *op) const { return stagedCopies.contains(op); }
  bool hasGpuTasks() const { return !devices.empty(); }
  const HostPlan *hostPlan(Operation *op) const {
    auto it = host.find(op);
    return it == host.end() ? nullptr : &it->second;
  }
  const DevicePlan *device(Operation *op) const {
    auto it = devices.find(op);
    return it == devices.end() ? nullptr : &it->second;
  }
  ArrayRef<std::pair<size_t, unsigned>> exitsAt(Operation *loop) const {
    auto it = exits.find(loop);
    return it == exits.end() ? ArrayRef<std::pair<size_t, unsigned>>()
                             : it->second;
  }
  const LevelInputs &levelInputs(size_t first, bool strict) const {
    return lifetimes.find({first, strict})->second;
  }
  ArrayRef<Value> snapshotsAt(Operation *op) const {
    auto it = snapshots.find(op);
    return it == snapshots.end() ? ArrayRef<Value>() : it->second;
  }
  const InputBindings *inputsFor(Operation *task) const {
    auto it = bindings.find(task);
    return it == bindings.end() ? nullptr : &it->second;
  }
  ArrayRef<EntryCheck> checksFor(Operation *task) const {
    auto it = entryChecks.find(task);
    return it == entryChecks.end() ? ArrayRef<EntryCheck>() : it->second;
  }

  ArrayRef<Value> initialPublications(Operation *loop) const {
    return residency.initialPublications(loop);
  }

  ArrayRef<InputHaloExchange> inputHalos(Operation *task) const {
    return residency.lookup(task);
  }

  const OutputTransfer &lookup(const TaskOpInfo &task, unsigned index) const {
    return outputs.find(task.group)->second[index];
  }
};

} // namespace mlir::dhir

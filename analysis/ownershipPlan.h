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
  // Later writer whose gather materializes an observable version; null for
  // private storage.
  Operation *materializeAt = nullptr;
};

struct LevelInputs {
  SmallVector<Value> acquire, release;
};

// Immutable transfer plan computed before schedule mutation; unknowns preserve
// baseline transfers.
class VerifiedSchedule {
  class Builder;
  LoopResidencyPlan residency;
  // Private copies, keyed by the loop preheader or consuming task.
  EntryInputs snapshots;
  DenseMap<std::pair<size_t, unsigned>, LevelInputs> lifetimes;
  // One row per validated group, shared by every contributing owner.
  DenseMap<size_t, SmallVector<OutputTransfer, 1>> outputs;
  DenseMap<Operation *, DevicePlan> devices;
  DenseMap<Operation *, SmallVector<std::pair<size_t, unsigned>>> exits;
  VerifiedSchedule() = default;

public:
  static FailureOr<VerifiedSchedule>
  build(const DependencyGraph &graph, Operation *scope,
        ScheduleObservations &observations, const ShardRegions &regions,
        const ShardAccesses &accesses, bool print);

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

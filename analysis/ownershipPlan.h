#pragma once

#include "analysis/depGraph.h"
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

// Immutable transfer plan computed before schedule mutation; unknowns preserve
// baseline transfers.
class OwnershipTransferPlan {
  class Builder;
  LoopResidencyPlan residency;
  // Private copies, keyed by the loop preheader or consuming task.
  EntryInputs snapshots;
  // One row per validated group, shared by every contributing owner.
  DenseMap<int64_t, SmallVector<OutputTransfer>> outputs;
  OwnershipTransferPlan() = default;

public:
  static FailureOr<OwnershipTransferPlan>
  build(const DependencyGraph &graph, Operation *scope,
        ScheduleObservations &observations, const ShardRegions &regions,
        const ShardAccesses &accesses, bool print);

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
    return outputs.find(task.repId)->second[index];
  }
};

} // namespace mlir::dhir

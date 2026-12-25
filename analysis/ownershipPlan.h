#pragma once

#include "analysis/ownership.h"
#include "analysis/residentStencilPlan.h"

namespace mlir::dhir {

class ScheduleObservations;
struct OutputTransfer {
  OutputOwnership ownership;
  StringRef refreshReason;
  unsigned guardDepth = 0;
  bool broadcast = false;
  bool terminalBroadcast = false;
  bool canDefer = false;
  bool privateStorage = false;
  bool elide = false;
  // Later writer whose gather materializes an observable version; null for
  // private storage.
  Operation *materializeAt = nullptr;
};

// Immutable transfer plan computed before schedule mutation; unknowns preserve
// baseline transfers.
class OwnershipTransferPlan {
  class Builder;
  ResidentStencilPlan residency;
  DenseMap<Operation *, SmallVector<OutputTransfer>> outputs;
  OwnershipTransferPlan() = default;

public:
  static FailureOr<OwnershipTransferPlan>
  build(const DependencyGraph &graph, Operation *scope,
        ScheduleObservations &observations, const ShardRegions &regions,
        const ShardAccesses &accesses, bool print);

  ArrayRef<InputHaloExchange> inputHalos(Operation *task) const {
    return residency.lookup(task);
  }

  const OutputTransfer &lookup(Operation *task, unsigned index) const {
    return outputs.find(task)->second[index];
  }
};

} // namespace mlir::dhir

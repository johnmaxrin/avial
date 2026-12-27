#pragma once

#include "analysis/kernelDescription.h"
#include "analysis/loopResidency.h"

namespace mlir::dhir {
struct TaskOpInfo;
struct AccessSlice {
  int64_t axis = -1, extra = 0;
};
std::optional<AccessSlice> projectAccess(const KernelDescription &kernel,
                                         const KernelAccess &access,
                                         unsigned dim, bool windows);
bool supportsSlabExchange(Operation *op, MemRefType type);
// Extend a node's required coverage and verify immediate neighbors can supply
// it.
bool requireWindow(InputHaloExchange &exchange, unsigned node, int64_t lo,
                   int64_t hi);
bool neighborsCover(const InputHaloExchange &exchange);
struct WindowUse {
  Operation *consumer;
  InputHaloExchange exchange;
};
std::optional<WindowUse> projectWindow(const DependencyGraph &graph,
                                       const ScheduleObservations &inventory,
                                       Operation *scope,
                                       const TaskOpInfo &writer, unsigned slot);
bool verifyWindow(const DependencyGraph &graph,
                  const ScheduleObservations &inventory,
                  const TaskOpInfo &writer, unsigned slot, Operation *reader,
                  ArrayRef<InputHaloExchange> inputs);
bool completeSlabs(const DependencyGraph &graph, const ShardRegions &regions,
                   const TaskOpInfo &writer, unsigned slot);
} // namespace mlir::dhir

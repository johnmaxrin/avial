// Declares dhir-map-gpu-tasks (see dialect/passes.td) and what it does to one
// loop nest.
#pragma once

#include "includes/dhirOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"

namespace mlir {
namespace dhir {

struct DependencyGraph;

// Keep the schedule's original tasks intact for proof and host bindings.
// Clones share only external operands and captures. Their lifetimes end
// before the enclosing schedule and its SSA values are erased.
class GpuPayloads {
public:
  LogicalResult prepare(const DependencyGraph &graph);
  LogicalResult prepare(ArrayRef<TaskOp> gpuTasks);
  TaskOp lookup(TaskOp task) const;

private:
  DenseMap<Operation *, OwningOpRef<TaskOp>> mapped;
};

#define GEN_PASS_DECL_SELECTIVEGPUCONVERSIONPASS
#include "dialect/Passes.h.inc"

/// Tiles the outermost parallel loop nest `op` of a GPU task and maps it to
/// blocks and threads. Replaces `op`.
LogicalResult tileAndMapForGpu(scf::ParallelOp op, Operation *scope);

} // namespace dhir
} // namespace mlir

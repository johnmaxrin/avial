#pragma once

namespace mlir::dhir {
class TaskOp;

// Increasing visibility of one output. A stronger reader obligation can
// upgrade a saved placement, but cannot weaken an explicit publication.
enum class OutputDelivery { Local, NodeZero, EveryNode };

// Decode the per-output exceptions before the task-wide default.
OutputDelivery requestedDelivery(TaskOp task, unsigned index);
} // namespace mlir::dhir

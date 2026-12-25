// What dhir-to-mpi emits around the body of a GPU task: the copies of its
// buffers to and from the device, and a check that there is work for a kernel.
#pragma once

#include "analysis/depGraph.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"

namespace mlir {
namespace dhir {

// A buffer of a GPU task and its device copy.
struct StagedBuffer {
  Value original; // The schedule's buffer
  Value buffer;   // The same in the generated function
  // What is copied to and from the device: `buffer`, a view of it, or, if
  // `isTemporary`, a host copy.
  Value host;
  Value device;
  bool isTemporary = false;
};

// Gives each buffer the GPU task `task` reads or writes a device copy, which
// `rankMapping`, the mapping of the task's body, then maps it to.
SmallVector<StagedBuffer> stageGpuBuffers(OpBuilder &b, Location loc,
                                          const TaskOpInfo &task,
                                          IRMapping &rankMapping);

// After the kernel: copies the buffers the task wrote back to the host, and
// frees what stageGpuBuffers allocated.
void unstageGpuBuffers(OpBuilder &b, Location loc, const TaskOpInfo &task,
                       ArrayRef<StagedBuffer> staged);

// Whether the GPU task `task` has anything to do when the program runs, or null
// if it surely has: one that writes only buffers without elements has not, and
// its kernel, whose grid would be empty, cannot be launched. A node may get no
// rows of a loop whose bounds are not constant. Null for a CPU task too, which
// can always run.
Value makeHasWork(OpBuilder &b, Location loc, const TaskOpInfo &task,
                  const IRMapping &mapping);

} // namespace dhir
} // namespace mlir

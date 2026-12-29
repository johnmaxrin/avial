// What dhir-to-mpi emits for GPU tasks: calls to the runtime library that keeps
// data on the GPU (libs/dhirGpuMemory.h), around each task and around whatever
// the host does with a buffer, and a check that there is work for a kernel.
#pragma once

#include "analysis/depGraph.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"

namespace mlir {
namespace dhir {

/// Marks the builtin.unrealized_conversion_cast that makes a memref of the
/// device memory the runtime library returned.
inline constexpr llvm::StringLiteral kDeviceMemoryAttrName =
    "dhir.device_memory";

/// On a memref.copy: the rows of which each node uses the copy, two numbers per
/// node, as in LinalgDistribution::PartialCopy.
inline constexpr llvm::StringLiteral kCopyRowsAttrName = "dhir.copy_rows";

/// Emits the calls that keep the buffers of a schedule on the device and in
/// step with the host's. `mapping` maps the schedule's values to those of the
/// generated function.
///
/// Every op that runs on the host must be announced, or it could read a buffer
/// whose newer contents are on the device, or a later task a device copy that
/// the op made stale. For a schedule without GPU tasks (`enabled` is false),
/// nothing is emitted, and the program does not need the library.
class GpuMemory {
public:
  /// `rankNode` is the node that runs the program, an i32.
  GpuMemory(ModuleOp module, bool enabled, Value rankNode)
      : module(module), enabled(enabled), rankNode(rankNode) {}
  // It remembers whether an error was reported.
  GpuMemory(const GpuMemory &) = delete;
  GpuMemory &operator=(const GpuMemory &) = delete;

  /// Emits `op`, which runs on the host outside any task, after telling the
  /// library what it uses. A memref.copy may become a call of the library or a
  /// GPU task instead, a loop nest that fills a buffer a call, and a copy with
  /// kCopyRowsAttrName copies only the rows that the node uses.
  void cloneHostOp(OpBuilder &b, Operation &op, IRMapping &mapping);

  /// Announces that the CPU task `task` is about to run.
  void beforeCpuTask(OpBuilder &b, Location loc, const TaskOpInfo &task,
                     const IRMapping &mapping);

  /// Emits the GPU task `task`: `emitBody` emits its body, with a mapping that
  /// maps each buffer the task reads or writes to its device copy.
  void emitGpuTask(OpBuilder &b, Location loc, const TaskOpInfo &task,
                   const IRMapping &mapping,
                   function_ref<void(IRMapping &taskMapping)> emitBody);

  /// Announces that the nodes are about to exchange `region`, which `owner`
  /// wrote. `node` is the node that runs this, an i32.
  void beforeExchange(OpBuilder &b, Location loc, Value region, int owner,
                      Value node, bool toAllNodes);

  /// Announces that node `from` is about to send `rows` to node `to` alone.
  void beforeSend(OpBuilder &b, Location loc, Value rows, int from, int to,
                  Value node);

  /// At the end of the schedule: gives the host everything that is newer on the
  /// device. Failure if an error was reported since the start.
  LogicalResult finish(OpBuilder &b, Location loc);

private:
  // A buffer whose elements do not lie one after another, or only perhaps: the
  // task uses a temporary copy without gaps.
  struct Temporary {
    Value buffer;
    Value copy;
    bool isWritten;
  };
  // The memory from the first to behind the last element of a buffer.
  struct Span {
    Value ptr;   // !llvm.ptr
    Value bytes; // i64
  };

  void call(OpBuilder &b, Location loc, StringRef name, ValueRange args,
            Type result = {}, Value *resultValue = nullptr);
  Span getSpan(OpBuilder &b, Location loc, Value buffer, int64_t elementBytes);
  void syncHost(OpBuilder &b, Location loc);
  void hostAccess(OpBuilder &b, Location loc, Value buffer, int32_t access);
  bool emitFill(OpBuilder &b, Operation &op, IRMapping &mapping);
  void emitCopy(OpBuilder &b, Location loc, Value source, Value target,
                bool isPart = false);
  void emitHostCopy(OpBuilder &b, Location loc, Value source, Value target);
  bool emitPartialCopy(OpBuilder &b, memref::CopyOp copy,
                       const IRMapping &mapping);
  bool emitBlockCopy(OpBuilder &b, Location loc, Value source, Value target);
  bool emitCopyTask(OpBuilder &b, Location loc, Value source, Value target,
                    bool isPart);
  void beforeHostOp(OpBuilder &b, Operation &op, const IRMapping &mapping);
  void taskUses(OpBuilder &b, Location loc, Value buffer, Value root,
                int32_t access);
  Value acquirePtr(OpBuilder &b, Location loc, int index);
  Value acquirePart(OpBuilder &b, Location loc, Value view, Value used,
                    int index, StridedLayoutAttr layout);
  Value acquire(OpBuilder &b, Location loc, Value buffer, int index);

  ModuleOp module;
  bool enabled;
  Value rankNode;
  bool failed = false;
};

/// Maps the loops of the copies that GpuMemory lets the device make to GPU
/// threads, once dhir-to-mpi is done: that replaces the loops.
LogicalResult mapDeviceCopies(ModuleOp module);

// Whether the GPU task `task` has anything to do when the program runs, or null
// if it surely has: one that writes only buffers without elements has not, and
// its kernel, whose grid would be empty, cannot be launched. A node may get no
// rows of a loop whose bounds are not constant. Null for a CPU task too, which
// can always run.
Value makeHasWork(OpBuilder &b, Location loc, const TaskOpInfo &task,
                  const IRMapping &mapping);

} // namespace dhir
} // namespace mlir

// What dhir-to-mpi emits for GPU tasks: calls to the runtime library that keeps
// data on the GPU (libs/dhirGpuMemory.h), around each task and around whatever
// the host does with a buffer, and a check that there is work for a kernel.
#pragma once

#include "analysis/devicePlan.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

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

class VerifiedSchedule;

// One rank arm. Keep packed storage and the runtime index of each verified
// slot across launches, including when an alias has no acquisition of its own.
struct DeviceScope {
  struct Slot {
    Value buffer, host;
    int32_t index;
  };
  SmallVector<Slot, 4> slots;
};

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
  GpuMemory(ModuleOp module, const VerifiedSchedule &plan,
            SmallVectorImpl<scf::ParallelOp> &copies);
  GpuMemory(const GpuMemory &) = delete;
  GpuMemory &operator=(const GpuMemory &) = delete;

  void cloneHostOp(OpBuilder &b, Operation &op, IRMapping &mapping);
  void beforeHostOp(OpBuilder &b, Operation &op, const IRMapping &mapping);
  void read(OpBuilder &b, Location loc, Value buffer);
  void write(OpBuilder &b, Location loc, Value buffer);
  void discard(OpBuilder &b, Location loc, Value buffer);
  void emitCopy(OpBuilder &b, Location loc, Value source, Value target,
                bool isPart = false);
  LogicalResult emitGpuTask(OpBuilder &b, Location loc,
                            const DevicePlan &device, DeviceScope &scope,
                            IRMapping &mapping, function_ref<void()> emitBody);

  /// Announces that the nodes are about to exchange `region`, which `owner`
  /// wrote. `node` is the node that runs this, an i32.
  void beforeExchange(OpBuilder &b, Location loc, Value region, int owner,
                      Value node, bool toAllNodes);

  /// At the end of the schedule: gives the host everything that is newer on the
  /// device. Failure if an error was reported since the start.
  LogicalResult finish(OpBuilder &b, Location loc);

private:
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
  void emitFill(OpBuilder &b, Operation &op, IRMapping &mapping,
                memref::StoreOp store);
  void emitHostCopy(OpBuilder &b, Location loc, Value source, Value target);
  bool emitBlockCopy(OpBuilder &b, Location loc, Value source, Value target);
  bool emitCopyTask(OpBuilder &b, Location loc, Value source, Value target,
                    bool isPart);
  void taskUses(OpBuilder &b, Location loc, Value buffer, Value root,
                int32_t access);
  Value acquirePtr(OpBuilder &b, Location loc, int index);
  Value acquirePart(OpBuilder &b, Location loc, Value view, Value used,
                    int index, StridedLayoutAttr layout);
  Value acquire(OpBuilder &b, Location loc, Value buffer, int index);

  ModuleOp module;
  bool enabled;
  const VerifiedSchedule &plan;
  SmallVectorImpl<scf::ParallelOp> &copies;
  bool failed = false;
};

/// Maps the loops of the copies that GpuMemory lets the device make to GPU
/// threads, once dhir-to-mpi is done: that replaces the loops.
LogicalResult mapDeviceCopies(ArrayRef<scf::ParallelOp> copies);

// Whether the GPU task `task` has anything to do when the program runs, or null
// if it surely has: one that writes only buffers without elements has not, and
// its kernel, whose grid would be empty, cannot be launched. A node may get no
// rows of a loop whose bounds are not constant. Null for a CPU task too, which
// can always run.
Value makeHasWork(OpBuilder &b, Location loc, const DevicePlan *device,
                  const IRMapping &mapping);

} // namespace dhir
} // namespace mlir

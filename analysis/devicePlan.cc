#include "analysis/devicePlan.h"
#include "analysis/bodyWrites.h"
#include "analysis/depGraph.h"
#include "includes/memrefLayout.h"
#include "includes/mpiExchange.h"

#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::dhir {
namespace {
bool written(const TaskOpInfo &task, Value value) {
  return llvm::is_contained(task.writes, value) ||
         llvm::is_contained(task.capturedWrites, value);
}

// A statically nonempty output is sufficient to run the task. A static
// zero on any axis makes that output empty, even with dynamic other axes.
bool requiresWorkGuard(const TaskOpInfo &task) {
  return task.capturedWrites.empty() && !task.writes.empty() &&
         llvm::all_of(task.writes, [](Value v) {
           auto type = cast<MemRefType>(v.getType());
           return !type.hasStaticShape() ||
                  llvm::is_contained(type.getShape(), 0);
         });
}

bool firstElementCompatible(MemRefType type, int64_t bytes) {
  if (!type.hasStaticShape() || llvm::is_contained(type.getShape(), 0) ||
      getContiguity(type) != Contiguity::Contiguous)
    return false;
  SmallVector<int64_t> strides;
  int64_t offset;
  return succeeded(type.getStridesAndOffset(strides, offset)) && offset >= 0 &&
         offset <= INT64_MAX / bytes - type.getNumElements();
}

// Validate static products before any contiguity or descriptor arithmetic.
FailureOr<int64_t> elementSize(const TaskOpInfo &task, MemRefType type) {
  if (!type || type.getMemorySpace())
    return task.op->emitOpError(
        "expected a ranked host memref for GPU staging");
  auto bytes =
      getElementBytes(task.op, task.op->getLoc(), type.getElementType());
  if (failed(bytes))
    return failure();
  if (*bytes <= 0)
    return task.op->emitOpError("invalid device element size");
  int64_t size = *bytes;
  for (int64_t n : llvm::reverse(type.getShape()))
    if (!ShapedType::isDynamic(n) && llvm::MulOverflow(size, n, size))
      return task.op->emitOpError("GPU staging size overflows int64 for ")
             << type;
  return *bytes;
}
} // namespace

FailureOr<DevicePlan> planDevice(const TaskOpInfo &task) {
  if (!task.isGPU() || task.isMemoryOp)
    return task.op->emitOpError("expected a GPU task for device planning");
  DevicePlan plan;
  plan.node = task.node;
  if (requiresWorkGuard(task))
    plan.work.assign(task.writes.begin(), task.writes.end());

  llvm::SetVector<Value> values;
  for (Value value : llvm::concat<const Value>(
           task.writes, task.reads, task.capturedReads, task.capturedWrites))
    if (isa<BaseMemRefType>(value.getType()))
      values.insert(value);
  for (Value value : values) {
    auto type = dyn_cast<MemRefType>(value.getType());
    auto bytes = elementSize(task, type);
    if (failed(bytes))
      return failure();
    auto host = type.getLayout().isIdentity() ? HostTransfer::Direct
                : firstElementCompatible(type, *bytes)
                    ? HostTransfer::FirstElement
                    : HostTransfer::Pack;
    auto dense = MemRefType::get(type.getShape(), type.getElementType());
    plan.buffers.push_back({value, dense, host, *bytes,
                            needsInitialContents(task, value),
                            written(task, value)});
  }
  return plan;
}

LogicalResult verifyDevice(const TaskOpInfo &task, const DevicePlan &plan) {
  if (!task.isGPU() || task.isMemoryOp || plan.node != task.node)
    return task.op->emitOpError("device plan names the wrong executor");
  if (requiresWorkGuard(task) ? !llvm::equal(task.writes, plan.work)
                              : !plan.work.empty())
    return task.op->emitOpError("incorrect GPU launch predicate");
  // Reconstruct the required bindings independently of the order chosen
  // for allocation. A scalar is passed by value, never staged as a buffer.
  DenseSet<Value> required;
  for (const auto *list :
       {&task.reads, &task.writes, &task.capturedReads, &task.capturedWrites})
    for (Value value : *list)
      if (isa<BaseMemRefType>(value.getType()))
        required.insert(value);
  for (const DeviceBinding &binding : plan.buffers) {
    if (!required.erase(binding.value))
      return task.op->emitOpError("duplicate or unrelated GPU buffer binding");
    auto type = dyn_cast<MemRefType>(binding.value.getType());
    auto bytes = elementSize(task, type);
    if (failed(bytes))
      return failure();
    if (binding.deviceType !=
            MemRefType::get(type.getShape(), type.getElementType()) ||
        binding.elementBytes != *bytes ||
        (binding.host == HostTransfer::Direct &&
         !type.getLayout().isIdentity()) ||
        (binding.host == HostTransfer::FirstElement &&
         !firstElementCompatible(type, *bytes)))
      return task.op->emitOpError("invalid GPU staging layout for ") << type;
    if (!binding.upload && needsInitialContents(task, binding.value))
      return task.op->emitOpError(
          "GPU read or partial write lacks initial contents");
    if (binding.download != written(task, binding.value))
      return task.op->emitOpError("GPU write-back disagrees with task effects");
  }
  if (!required.empty())
    return task.op->emitOpError(
        "missing GPU binding for an operand or capture");
  return success();
}

void printDevice(const DevicePlan &plan, llvm::raw_ostream &os) {
  os << "device node=" << plan.node
     << " guard=" << (plan.work.empty() ? "rank" : "rank-and-nonempty") << '\n';
  for (auto [i, buffer] : llvm::enumerate(plan.buffers)) {
    os << "  binding=" << i << " type=" << buffer.deviceType << " host="
       << (buffer.host == HostTransfer::Direct         ? "direct"
           : buffer.host == HostTransfer::FirstElement ? "offset"
                                                       : "pack")
       << " upload=" << buffer.upload << " download=" << buffer.download
       << '\n';
  }
}
} // namespace mlir::dhir

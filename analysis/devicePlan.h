#pragma once

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::dhir {
struct TaskOpInfo;

// A buffer is either already dense, a contiguous view requiring its first
// element address, or a gapped view requiring a packed host temporary.
enum class HostTransfer { Direct, FirstElement, Pack };

struct DeviceBinding {
  Value value;
  MemRefType deviceType;
  HostTransfer host;
  int64_t elementBytes;
  bool upload, download;
};

// One synchronous launch scope on the named logical node. An empty work
// predicate means unconditional execution. Otherwise at least one listed
// destination must have elements. All copies precede their dependent uses,
// including host writes after the kernel completes.
struct DevicePlan {
  unsigned node = 0;
  SmallVector<Value> work;
  SmallVector<DeviceBinding, 4> buffers;
};

FailureOr<DevicePlan> planDevice(const TaskOpInfo &task);
LogicalResult verifyDevice(const TaskOpInfo &task, const DevicePlan &plan);
void printDevice(const DevicePlan &plan, llvm::raw_ostream &os);
} // namespace mlir::dhir

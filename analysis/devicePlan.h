#pragma once

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>

namespace mlir::dhir {
struct TaskOpInfo;
struct DependencyGraph;
class VerifiedSchedule;
class ScheduleObservations;

// A buffer is either already dense, a contiguous view requiring its first
// element address, or a gapped view requiring a packed host temporary.
enum class HostTransfer { Direct, FirstElement, Pack };

struct DeviceBinding {
  Value value;
  MemRefType deviceType;
  HostTransfer host;
  int64_t elementBytes;
  // Logical task effects survive launch-to-launch transfer elision.
  int32_t access;
  bool upload, download;
  // This slot takes a live allocation from the preceding launch, or allocates
  // its own. Only a matching use by the very next launch permits retention.
  std::optional<unsigned> fromPrevious = {};
  bool retain = false;
  // A repeated read-only operand may reference a preceding slot of this
  // launch. That slot retains exclusive responsibility for the lifetime.
  std::optional<unsigned> readAlias = {};
};

// One launch scope on the named logical node. An empty work
// predicate means unconditional execution. Otherwise at least one listed
// destination must have elements. All copies precede their dependent uses,
// including host writes after the kernel completes.
struct DevicePlan {
  unsigned node = 0;
  SmallVector<Value> work;
  SmallVector<DeviceBinding, 4> buffers;
  std::optional<size_t> previous, next;
  // Pure projections between levels needed in the same rank arm.
  SmallVector<Operation *> setup;
};

// Host actions at original schedule events. Runtime addresses are bound only
// after entry snapshots and control flow have been materialized.
struct HostPlan {
  bool sync = false;
  Value discard;
  Operation *fill = nullptr;
  SmallVector<std::pair<Value, int32_t>, 2> uses;
  bool operator==(const HostPlan &other) const {
    return sync == other.sync && discard == other.discard &&
           fill == other.fill && uses == other.uses;
  }
};
using HostPlans = DenseMap<Operation *, HostPlan>;
void planHostAccess(const DependencyGraph &graph, HostPlans &plans);

// A pure host projection can be duplicated in the launch arm without
// changing the lifetime or current generation of an entry snapshot.
bool isDeviceProjection(Operation *op);
FailureOr<DevicePlan> planDevice(const TaskOpInfo &task);
void planDeviceReuse(const DependencyGraph &graph, const VerifiedSchedule &plan,
                     const ScheduleObservations &inventory, Operation *scope,
                     DenseMap<Operation *, DevicePlan> &devices);
LogicalResult verifyDevices(const DependencyGraph &graph,
                            const VerifiedSchedule &plan,
                            const ScheduleObservations &inventory,
                            Operation *scope);
void printDevice(const TaskOpInfo &task, size_t id, const DevicePlan &plan,
                 llvm::raw_ostream &os);
} // namespace mlir::dhir

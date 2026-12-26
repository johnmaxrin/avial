// Which linalg ops are split over the nodes, and which nodes need what they
// write.
#pragma once

#include "includes/outputDelivery.h"
#include "includes/workSplit.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"

#include <memory>

namespace mlir {
namespace dhir {

// A positional recipe. Even if two operands use the same buffer, each uses
// its own map. The builder consumes exactly the cuts tested in analysis.
struct KernelTiles {
  SmallVector<int64_t> sliceDims;
  SmallVector<DeviceChunk> chunks;
  SmallVector<int64_t> overwrites;
};

// Whether convert-linalg-to-dhir may turn the op into tasks; the others run on
// every rank as non-task ops. LinalgDistribution decides which of these ops do
// become tasks; those in a loop always do.
bool becomesLinalgTasks(linalg::LinalgOp op);

// The op whose body LinalgDistribution searches for the readers of what
// `producer` writes: its function or schedule. Only ops in there can use the
// same values.
Operation *linalgDistributionScope(Operation *producer);

// How the linalg ops of a function are distributed, and which nodes need what
// they write. Decided once, before any of the ops is converted.
class LinalgDistribution {
public:
  // Which nodes need all of what an op wrote. Each includes the one before it:
  // the needs of several readers are combined with std::max.
  using Need = OutputDelivery;

  // `devices`: the cluster's, which decide each node's share of a split op.
  // `callWork`: the work that takes as long as a message without contents; 0
  // for free communication, so that every op is split that can be.
  static FailureOr<std::unique_ptr<LinalgDistribution>>
  get(Operation *scope, ArrayRef<TargetDeviceSpecAttr> devices,
      int64_t callWork);
  ~LinalgDistribution();

  // Whether the op becomes tasks; otherwise every node runs it, or, if it is in
  // the body of another linalg op, whatever runs that one.
  bool becomesTasks(linalg::LinalgOp op) const;

  // The others take only ops that become tasks.

  // The loop dim over which the op is split, or -1.
  int64_t parallelDim(linalg::LinalgOp op) const;
  const KernelTiles &tiles(linalg::LinalgOp op) const;
  // The memrefs that `op` writes, and which nodes need all of what it writes to
  // each.
  ArrayRef<Value> outputs(linalg::LinalgOp op) const;
  ArrayRef<Need> needs(linalg::LinalgOp op) const;

private:
  class Analysis;
  explicit LinalgDistribution(std::unique_ptr<Analysis> analysis);

  std::unique_ptr<Analysis> analysis;
};

} // namespace dhir
} // namespace mlir

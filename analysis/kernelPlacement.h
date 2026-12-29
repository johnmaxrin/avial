#pragma once

#include "analysis/kernelDescription.h"
#include "analysis/shardPartition.h"
#include "includes/workSplit.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

#include "llvm/ADT/MapVector.h"

namespace mlir::dhir {

struct KernelPolicy {
  bool mapped = false;
  bool profitability = false;
  bool print = false;
  int64_t messageWork = 0;
  bool projectLoops = false;
};

// These describe *proved* alternatives. A row builder can also run a whole
// kernel on node zero. Axis-only recipes use host storage and CPU completion.
struct LoopRecipe {
  bool rows = false;
  bool axes = false;
  bool reduction = false;
  bool stencil = false;
};
using LoopRecipes = DenseMap<Operation *, LoopRecipe>;

struct SplitCheck {
  bool canSplit = false;
  bool needsLayoutGuard = false;
  bool carriesDependence = false;
  bool noWork = false;
  std::string reason;
};
SplitCheck checkSplit(affine::AffineForOp loop, bool singleCPU = false);
bool canCheckExtent(affine::AffineForOp loop, Value out);
bool canShardAxis(affine::AffineForOp loop);
bool isIntegerScatter(affine::AffineForOp loop);
bool canExposeIntegerFold(const KernelDescription &kernel);
// The common projected iterator for the outermost non-unit destination
// coordinate, or -1 if the operands do not support a common split. Tensor
// fusion checks this before bufferization. Only the placement search can
// request a preferred output coordinate or a checked input window.
int64_t projectedAxis(const KernelDescription &kernel, int64_t preferred = -1,
                      bool windows = false, std::string *reason = nullptr);
std::optional<KernelDescription> repeatedPointwiseUpdate(Operation *loop);
bool hasHalo(Operation *loop);
std::optional<ScfShardPlan> planScfLoop(scf::ForOp loop, bool allowGuards,
                                        StringRef *reason = nullptr);
bool canBuildRows(scf::ForOp loop, const ScfShardPlan &proof);

struct KernelPlacement {
  enum Execution { Ordered, Split, NodeZero, EveryNode } execution = Ordered;
  KernelDescription kernel;
  // Only a failed distribution proof supplies a reason. A legal split can
  // also lose on cost, and a later placement trial can supersede either.
  std::string fallbackReason;
  Value unavailableInput;
  int64_t dim = -1;
  // One entry per operand position, including duplicates with different maps.
  SmallVector<int64_t> sliceDims, sliceExtra, overwrites;
  // Optional invariant matrix and indexing map for a broadcast RHS.
  Value broadcastRhs;
  AffineMap broadcastMap;
  bool projectedLoop = false;
  SmallVector<DeviceChunk> chunks;
  bool axes = false, stencil = false;
  bool becomesTasks() const {
    return execution == Split || execution == NodeZero;
  }
};
using KernelPlacements = llvm::MapVector<Operation *, KernelPlacement>;

// Which source destinations impose a hard all-node observation at loop exit.
// A false slot still has the ordinary reader and caller obligations.
SmallVector<bool> convergenceObservations(const KernelDescription &loop,
                                          const KernelPlacements &placements);

// Plan one immutable scope before any selected operation is wrapped. Delivery
// estimates are private to the search and are never part of the task contract.
FailureOr<KernelPlacements> placeKernels(Operation *scope,
                                         ArrayRef<TargetDeviceSpecAttr> devices,
                                         const LoopRecipes &loops,
                                         const KernelPolicy &policy);

} // namespace mlir::dhir

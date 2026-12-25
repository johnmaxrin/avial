#include "conversions/mapGpuTasks.h"

#include "conversions/wrapAsserts.h"
#include "includes/clusterConfig.h"
#include "includes/dhirOps.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/GPU/Transforms/ParallelLoopMapper.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/FoldUtils.h"
#include "llvm/Support/MathExtras.h"

#include <functional>
#include <optional>
#include <vector>

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_SELECTIVEGPUCONVERSIONPASS
#include "dialect/Passes.h.inc"

namespace {

// The GPU's hardware dimensions (x, y, z) a parallel loop nest is mapped to.
static constexpr int kNumHardwareIds = 3;

// Threads per block of a GPU task's kernels, and CUDA's limits (compute
// capability 3.0 and later) on the grid and on a block's z dimension.
static constexpr int64_t kGpuBlockThreads = 256;
static constexpr int64_t kMaxGridX = 2147483647;
static constexpr int64_t kMaxGridYZ = 65535;
static constexpr int64_t kMaxBlockZ = 64;

static std::optional<int64_t> getStaticTripCount(mlir::scf::ParallelOp op,
                                                 unsigned dim) {
  std::optional<int64_t> lb =
      mlir::getConstantIntValue(op.getLowerBound()[dim]);
  std::optional<int64_t> ub =
      mlir::getConstantIntValue(op.getUpperBound()[dim]);
  std::optional<int64_t> step = mlir::getConstantIntValue(op.getStep()[dim]);
  if (!lb || !ub || !step || *step <= 0)
    return std::nullopt;
  return std::max<int64_t>(0, llvm::divideCeil(*ub - *lb, *step));
}

static void setMapping(mlir::scf::ParallelOp op,
                       llvm::ArrayRef<mlir::gpu::Processor> processors) {
  mlir::Builder b(op.getContext());
  llvm::SmallVector<mlir::gpu::ParallelLoopDimMappingAttr> attrs;
  for (mlir::gpu::Processor processor : processors)
    attrs.push_back(b.getAttr<mlir::gpu::ParallelLoopDimMappingAttr>(
        processor, b.getDimIdentityMap(), b.getDimIdentityMap()));
  (void)mlir::gpu::setMappingAttr(op, attrs);
}

} // namespace

/// Prepares the outermost parallel loop nest `op` of a GPU task for
/// convert-parallel-loops-to-gpu: collapses it to at most three dimensions
/// (the outer ones fold together) with lower bounds 0 and steps 1, tiles it
/// into blocks of at most kGpuBlockThreads threads, given to the innermost
/// dimensions first, and maps the tiles to blocks and the iterations within a
/// tile to threads. Threads go innermost-first to x, y, z (consecutive threads
/// touch consecutive elements); the dimension with the most tiles (or one
/// whose count is only known at run time) gets the grid's x, the others y and
/// z, innermost first. Parallel loops nested in the body (between reductions)
/// stay sequential in each thread. A nest that is already mapped (by the
/// input, or by an earlier run of this pass) is left as it is.
mlir::LogicalResult tileAndMapForGpu(mlir::scf::ParallelOp op) {
  if (op->hasAttr(mlir::gpu::getMappingAttrName()))
    return mlir::success();
  // scf::tileParallelLoop cannot tile a loop with reductions: it builds the
  // new loops without their init values and leaves the old results in use.
  if (op.getNumReductions() != 0)
    return op.emitError()
           << "the outermost parallel loop of a GPU task has "
           << op.getNumReductions()
           << " reduction(s), which dhir-map-gpu-tasks cannot tile; reduce in "
              "an scf.for inside the parallel loop instead";

  unsigned numLoops = op.getNumLoops();
  // tileParallelLoop's in-bounds check (noMinMaxBounds) multiplies the inner
  // induction variable, which already advances by the step, by the step
  // again: with a step other than 1 and a trip count that is not a multiple
  // of the tile, it drops valid iterations. collapseParallelLoops normalizes
  // every dimension to lower bound 0 and step 1, so it runs for that too.
  bool unitSteps = llvm::all_of(op.getStep(), [](mlir::Value step) {
    return mlir::isConstantIntValue(step, 1);
  });
  if (numLoops > kNumHardwareIds || !unitSteps) {
    std::vector<std::vector<unsigned>> groups;
    if (numLoops > kNumHardwareIds) {
      std::vector<unsigned> outer;
      for (unsigned i = 0; i + 2 < numLoops; ++i)
        outer.push_back(i);
      groups = {outer, {numLoops - 2}, {numLoops - 1}};
    } else {
      for (unsigned i = 0; i < numLoops; ++i)
        groups.push_back({i});
    }
    mlir::Operation *next = op->getNextNode();
    mlir::IRRewriter rewriter(op.getContext());
    rewriter.setInsertionPoint(op);
    mlir::collapseParallelLoops(rewriter, op, groups);
    op = llvm::cast<mlir::scf::ParallelOp>(next->getPrevNode());
    numLoops = op.getNumLoops();
  }
  // Collapsing and tiling compute bounds and steps from constants: fold them,
  // so that trip counts and the kernel's block size are known statically.
  // A bound can be a chain of ops (collapsing multiplies the trip counts of
  // the folded dimensions one by one), so fold each operand's producers first.
  mlir::OperationFolder folder(op.getContext());
  std::function<void(mlir::Value)> foldValue = [&](mlir::Value v) {
    mlir::Operation *def = v.getDefiningOp();
    if (!def)
      return;
    for (mlir::Value operand : def->getOperands())
      foldValue(operand);
    (void)folder.tryToFold(def);
  };
  auto foldOperands = [&](mlir::scf::ParallelOp loop) {
    for (mlir::Value v : loop->getOperands())
      foldValue(v);
  };
  foldOperands(op);

  // Tile sizes: powers of two covering the innermost trip counts first.
  llvm::SmallVector<int64_t> tileSizes(numLoops, 1);
  llvm::SmallVector<std::optional<int64_t>> trips;
  for (unsigned dim = 0; dim < numLoops; ++dim)
    trips.push_back(getStaticTripCount(op, dim));
  int64_t budget = kGpuBlockThreads;
  for (unsigned i = 0; i < numLoops; ++i) {
    unsigned dim = numLoops - 1 - i;
    std::optional<int64_t> trip = trips[dim];
    int64_t want = trip ? static_cast<int64_t>(
                              llvm::PowerOf2Ceil(std::max<int64_t>(*trip, 1)))
                        : budget;
    int64_t cap = i == 2 ? std::min(budget, kMaxBlockZ) : budget;
    tileSizes[dim] = std::min(want, cap);
    budget /= tileSizes[dim];
  }
  auto [tiles, inner] =
      mlir::scf::tileParallelLoop(op, tileSizes, /*noMinMaxBounds=*/true);
  foldOperands(tiles);
  foldOperands(inner);

  // Blocks: the grid's x allows by far the most blocks, so it goes to the
  // innermost dimension whose number of tiles is only known at run time, or
  // else to the one with the most tiles (innermost on a tie); the others get y
  // and z, innermost first. Unknown counts cannot be checked here.
  llvm::SmallVector<std::optional<int64_t>> counts;
  for (unsigned dim = 0; dim < numLoops; ++dim)
    counts.push_back(trips[dim] ? std::optional<int64_t>(llvm::divideCeil(
                                      *trips[dim], tileSizes[dim]))
                                : std::nullopt);
  unsigned xDim = numLoops - 1;
  for (unsigned i = 1; i < numLoops && counts[xDim]; ++i) {
    unsigned dim = numLoops - 1 - i;
    if (!counts[dim] || *counts[dim] > *counts[xDim])
      xDim = dim;
  }
  llvm::SmallVector<mlir::gpu::Processor> blocks(numLoops);
  blocks[xDim] = mlir::gpu::Processor::BlockX;
  mlir::gpu::Processor yz[] = {mlir::gpu::Processor::BlockY,
                               mlir::gpu::Processor::BlockZ};
  unsigned next = 0;
  // The first dimension of the grid that is too large, if one is.
  std::optional<unsigned> tooBig;
  if (counts[xDim] && *counts[xDim] > kMaxGridX)
    tooBig = xDim;
  for (unsigned i = 0; i < numLoops; ++i) {
    unsigned dim = numLoops - 1 - i;
    if (dim == xDim)
      continue;
    blocks[dim] = yz[next++];
    if (!tooBig && counts[dim] && *counts[dim] > kMaxGridYZ)
      tooBig = dim;
  }
  if (tooBig) {
    mlir::InFlightDiagnostic diag = tiles.emitError()
                                    << "the GPU task's loop nest needs ";
    llvm::interleave(
        counts,
        [&](std::optional<int64_t> count) {
          if (count)
            diag << *count;
          else
            diag << "?";
        },
        [&] { diag << " x "; });
    bool isX = *tooBig == xDim;
    diag << " blocks, of which " << *counts[*tooBig] << " in the grid's "
         << (isX                                               ? "x"
             : blocks[*tooBig] == mlir::gpu::Processor::BlockY ? "y"
                                                               : "z")
         << " dimension, where CUDA allows at most "
         << (isX ? kMaxGridX : kMaxGridYZ);
    return diag;
  }
  setMapping(tiles, blocks);

  const mlir::gpu::Processor threadIds[kNumHardwareIds] = {
      mlir::gpu::Processor::ThreadX, mlir::gpu::Processor::ThreadY,
      mlir::gpu::Processor::ThreadZ};
  llvm::SmallVector<mlir::gpu::Processor> threads(numLoops);
  for (unsigned i = 0; i < numLoops; ++i)
    threads[numLoops - 1 - i] = threadIds[i];
  setMapping(inner, threads);

  inner.walk([&](mlir::scf::ParallelOp nested) {
    if (nested != inner && !nested->hasAttr(mlir::gpu::getMappingAttrName()))
      setMapping(nested,
                 llvm::SmallVector<mlir::gpu::Processor>(
                     nested.getNumLoops(), mlir::gpu::Processor::Sequential));
  });
  return mlir::success();
}

namespace {

struct SelectiveGPUConversionPass
    : public impl::SelectiveGPUConversionPassBase<SelectiveGPUConversionPass> {
  void runOnOperation() override {
    SmallVector<TaskOp> gpuTasks;
    getOperation().walk([&](TaskOp taskOp) {
      if (hasGPU(taskOp))
        gpuTasks.push_back(taskOp);
    });
    // Stops at the first task it cannot map.
    for (TaskOp taskOp : gpuTasks) {

      // convert-parallel-loops-to-gpu refuses to move an op that writes
      // memory it cannot name, such as cf.assert (torch-mlir's index bounds
      // checks), into a kernel; an scf.execute_region around it has no
      // effects of its own. The device lowering inlines it again.
      SmallVector<cf::AssertOp> asserts;
      taskOp.walk([&](cf::AssertOp assertOp) {
        if (assertOp->getParentOfType<scf::ParallelOp>() &&
            assertOp->getParentOp()->hasTrait<OpTrait::SingleBlock>())
          asserts.push_back(assertOp);
      });
      for (cf::AssertOp assertOp : asserts)
        wrapAssertInExecuteRegion(assertOp);

      // Tile and map each outermost parallel loop nest of this GPU task.
      SmallVector<scf::ParallelOp> nests;
      taskOp.walk([&](scf::ParallelOp parallelOp) {
        if (!parallelOp->getParentOfType<scf::ParallelOp>())
          nests.push_back(parallelOp);
      });
      for (scf::ParallelOp nest : nests)
        if (failed(tileAndMapForGpu(nest)))
          return signalPassFailure();
    }
  }

private:
  static bool hasGPU(TaskOp taskOp) {
    auto target = taskOp->getAttrOfType<TargetDeviceSpecAttr>("target");
    return target && deviceHasGpus(target);
  }
};

} // namespace
} // namespace dhir
} // namespace mlir

#include "conversions/mapGpuTasks.h"

#include "analysis/depGraph.h"
#include "conversions/wrapAsserts.h"
#include "includes/clusterConfig.h"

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
#include "mlir/Transforms/RegionUtils.h"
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
  if (*ub <= *lb)
    return 0;
  int64_t span;
  if (llvm::SubOverflow(*ub, *lb, span))
    return std::nullopt;
  return llvm::divideCeil(span, *step);
}

static LogicalResult setMapping(scf::ParallelOp op,
                                ArrayRef<gpu::Processor> processors) {
  mlir::Builder b(op.getContext());
  llvm::SmallVector<mlir::gpu::ParallelLoopDimMappingAttr> attrs;
  for (mlir::gpu::Processor processor : processors)
    attrs.push_back(b.getAttr<mlir::gpu::ParallelLoopDimMappingAttr>(
        processor, b.getDimIdentityMap(), b.getDimIdentityMap()));
  return gpu::setMappingAttr(op, attrs);
}

// Validate both imported mappings and those just produced. A mapping on a
// checkpoint is an instruction to the GPU conversion, so a non-identity map
// can change the covered cells even if the scf.parallel itself is unchanged.
static LogicalResult checkGrid(scf::ParallelOp outer) {
  DenseSet<gpu::Processor> processors;
  int64_t threads = 1;
  auto result = outer.walk([&](scf::ParallelOp loop) -> WalkResult {
    auto mappings = loop->getAttrOfType<ArrayAttr>(gpu::getMappingAttrName());
    if (!mappings || mappings.size() != loop.getNumLoops())
      return loop.emitError("expected one GPU mapping per loop dimension");
    for (auto [dim, attr] : llvm::enumerate(mappings)) {
      auto map = dyn_cast<gpu::ParallelLoopDimMappingAttr>(attr);
      if (!map || !map.getMap().isIdentity() || !map.getBound().isIdentity() ||
          map.getMap().getNumDims() != 1 || map.getBound().getNumDims() != 1)
        return loop.emitError("expected identity GPU index and bound mappings");
      auto id = map.getProcessor();
      if (id == gpu::Processor::Sequential)
        continue;
      if (!processors.insert(id).second)
        return loop.emitError("GPU launch uses the same processor twice");
      auto count = getStaticTripCount(loop, dim);
      if (!count)
        continue;
      if (id == gpu::Processor::BlockX || id == gpu::Processor::BlockY ||
          id == gpu::Processor::BlockZ) {
        if (*count > (id == gpu::Processor::BlockX ? kMaxGridX : kMaxGridYZ))
          return loop.emitError("mapped GPU grid exceeds CUDA block limit");
      } else if ((id == gpu::Processor::ThreadZ && *count > kMaxBlockZ) ||
                 *count > 1024 || llvm::MulOverflow(threads, *count, threads) ||
                 threads > 1024)
        return loop.emitError("mapped GPU block exceeds CUDA thread limit");
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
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
LogicalResult tileAndMapForGpu(scf::ParallelOp op, Operation *scope) {
  // scf::tileParallelLoop cannot tile a loop with reductions: it builds the
  // new loops without their init values and leaves the old results in use.
  if (op.getNumReductions() != 0)
    return op.emitError()
           << "the outermost parallel loop of a GPU task has "
           << op.getNumReductions()
           << " reduction(s), which dhir-map-gpu-tasks cannot tile; reduce in "
              "an scf.for inside the parallel loop instead";

  unsigned numLoops = op.getNumLoops();
  if (!numLoops)
    return op.emitError("expected a nonempty GPU parallel band");
  if (op->hasAttr(gpu::getMappingAttrName()))
    return checkGrid(op);
  int64_t product = 1;
  for (unsigned dim = 0; dim < numLoops; ++dim) {
    auto step = getConstantIntValue(op.getStep()[dim]);
    if (step && *step <= 0)
      return op.emitError("expected a positive GPU loop step");
    auto count = getStaticTripCount(op, dim);
    if (!count && step && getConstantIntValue(op.getLowerBound()[dim]) &&
        getConstantIntValue(op.getUpperBound()[dim]))
      return op.emitError("GPU loop span overflows int64");
    if (count && dim + 2 < numLoops &&
        llvm::MulOverflow(product, *count, product))
      return op.emitError("collapsed GPU loop extent overflows int64");
  }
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
    // Captured bounds may depend on arbitrary schedule operations. Folding
    // a producer outside this clone would mutate the verified schedule.
    if (!def || !scope->isProperAncestor(def))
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
    int64_t want = trip ? static_cast<int64_t>(llvm::PowerOf2Ceil(
                              std::clamp<int64_t>(*trip, 1, budget)))
                        : budget;
    int64_t cap = i == 2 ? std::min(budget, kMaxBlockZ) : budget;
    tileSizes[dim] = std::min(want, cap);
    budget /= tileSizes[dim];
  }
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
    mlir::InFlightDiagnostic diag = op.emitError()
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
  auto [tiles, inner] =
      mlir::scf::tileParallelLoop(op, tileSizes, /*noMinMaxBounds=*/true);
  foldOperands(tiles);
  foldOperands(inner);
  if (failed(setMapping(tiles, blocks)))
    return tiles.emitError("invalid GPU block mapping");

  const mlir::gpu::Processor threadIds[kNumHardwareIds] = {
      mlir::gpu::Processor::ThreadX, mlir::gpu::Processor::ThreadY,
      mlir::gpu::Processor::ThreadZ};
  llvm::SmallVector<mlir::gpu::Processor> threads(numLoops);
  for (unsigned i = 0; i < numLoops; ++i)
    threads[numLoops - 1 - i] = threadIds[i];
  if (failed(setMapping(inner, threads)))
    return inner.emitError("invalid GPU thread mapping");

  auto result =
      inner.walk([inner = inner](scf::ParallelOp nested) -> WalkResult {
        if (nested != inner && !nested->hasAttr(gpu::getMappingAttrName()) &&
            failed(setMapping(
                nested, SmallVector<gpu::Processor>(
                            nested.getNumLoops(), gpu::Processor::Sequential))))
          return nested.emitError("invalid nested GPU mapping");
        return WalkResult::advance();
      });
  if (result.wasInterrupted())
    return failure();
  return checkGrid(tiles);
}

namespace {
static LogicalResult mapPayload(TaskOp source, TaskOp payload) {
  // The GPU conversion cannot move cf.assert directly. The device lowering
  // inlines the wrapper and lowers the assertion in the kernel.
  SmallVector<cf::AssertOp> asserts;
  SmallVector<scf::ParallelOp> nests;
  payload.walk([&](Operation *op) {
    if (auto check = dyn_cast<cf::AssertOp>(op)) {
      if (check->getParentOfType<scf::ParallelOp>() &&
          check->getParentOp()->hasTrait<OpTrait::SingleBlock>())
        asserts.push_back(check);
    } else if (auto loop = dyn_cast<scf::ParallelOp>(op)) {
      if (!loop->getParentOfType<scf::ParallelOp>())
        nests.push_back(loop);
    }
  });
  for (auto check : asserts)
    wrapAssertInExecuteRegion(check);
  for (auto nest : nests)
    if (failed(tileAndMapForGpu(nest, payload)))
      return failure();

  // Binding by position must still supply every task argument. A folded
  // bound may drop a scalar capture but mapping cannot create dependencies.
  llvm::SetVector<Value> before;
  getUsedValuesDefinedAbove(source.getBody(), before);
  // Detached clones have no parent region. Enumerate their operands directly
  // instead of asking for values defined by their (absent) ancestors.
  auto bindings = payload.getBody().walk([&](Operation *op) {
    for (Value value : op->getOperands())
      if (!payload.getBody().isAncestor(value.getParentRegion()) &&
          !before.contains(value))
        return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (!llvm::equal(source->getOperands(), payload->getOperands()) ||
      !llvm::equal(source.getBody().front().getArgumentTypes(),
                   payload.getBody().front().getArgumentTypes()) ||
      bindings.wasInterrupted())
    return source.emitOpError("GPU mapping changed task bindings");
  return success();
}

struct SelectiveGPUConversionPass
    : public impl::SelectiveGPUConversionPassBase<SelectiveGPUConversionPass> {
  void runOnOperation() override {
    SmallVector<TaskOp> gpuTasks;
    getOperation().walk([&](TaskOp task) {
      if (deviceHasGpus(cast<TargetDeviceSpecAttr>(task.getTarget())))
        gpuTasks.push_back(task);
    });
    GpuPayloads payloads;
    if (failed(payloads.prepare(gpuTasks)))
      return signalPassFailure();
    // Install all bodies together, preserving task IDs and result uses.
    for (TaskOp task : gpuTasks)
      task.getBody().takeBody(payloads.lookup(task).getBody());
  }
};

} // namespace

LogicalResult GpuPayloads::prepare(const DependencyGraph &graph) {
  SmallVector<TaskOp> tasks;
  for (const auto &info : graph.tasks)
    if (info.isGPU())
      tasks.push_back(cast<TaskOp>(info.op));
  return prepare(tasks);
}

LogicalResult GpuPayloads::prepare(ArrayRef<TaskOp> gpuTasks) {
  decltype(mapped) prepared;
  for (TaskOp task : gpuTasks) {
    OwningOpRef<TaskOp> payload(cast<TaskOp>(task->clone()));
    if (failed(mapPayload(task, *payload)))
      return failure();
    prepared.try_emplace(task, std::move(payload));
  }
  mapped.swap(prepared);
  return success();
}

TaskOp GpuPayloads::lookup(TaskOp task) const {
  auto it = mapped.find(task);
  return it == mapped.end() ? task : *it->second;
}

} // namespace dhir
} // namespace mlir

#pragma once
#include "mlir/Conversion/Passes.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"

#include "includes/dhirDialect.h"
#include "includes/dhirTypes.h"
#include "includes/memrefLayout.h"
#include "includes/utils.h"
#include "conversions/wrapAsserts.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

#include "mlir/Dialect/Index/IR/IndexDialect.h"

#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/FoldUtils.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Transforms/RegionUtils.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/MemRefBuilder.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"

#include "mlir/Conversion/MPIToLLVM/MPIToLLVM.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"

#include "llvm/Support/Casting.h"

#include "mlir/Conversion/SCFToGPU/SCFToGPUPass.h"

#include "analysis/depGraph.h"

#include "mlir/Dialect/DLTI/DLTI.h"

#include "includes/utils.h"

// Dialects
#include "mlir/Dialect/MPI/IR/MPI.h"

#include "llvm/ADT/STLExtras.h" // for llvm::to_vector
#include <functional>

using namespace mlir;
using namespace dhir;

#include "mlir/Dialect/GPU/Transforms/ParallelLoopMapper.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"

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
static mlir::LogicalResult tileAndMapForGpu(mlir::scf::ParallelOp op) {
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

} // namespace

namespace mlir {
namespace dhir {
#define GEN_PASS_DEF_SELECTIVEGPUCONVERSIONPASS
#define GEN_PASS_DEF_LOWERMPIDIALECTTOLLVMPASS
#define GEN_PASS_DECL_CONVERTDHIRTOMPIPASS
#define GEN_PASS_DEF_CONVERTDHIRTOMPIPASS
#include "dialect/Passes.h.inc"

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

struct LowerMPIDialectToLLVMPass
    : public impl::LowerMPIDialectToLLVMPassBase<LowerMPIDialectToLLVMPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();

    // Step 1: Set up conversion target
    MLIRContext *context = &getContext();

    LLVMConversionTarget target(*context);
    target.addLegalDialect<LLVM::LLVMDialect>();
    target.addLegalDialect<gpu::GPUDialect>();
    target.addIllegalDialect<mpi::MPIDialect>();

    // Step 2: Type converter
    LLVMTypeConverter typeConverter(context);

    // Step 3: Populate patterns
    RewritePatternSet patterns(context);
    mpi::populateMPIToLLVMConversionPatterns(typeConverter, patterns);
    populateFinalizeMemRefToLLVMConversionPatterns(typeConverter, patterns);

    // Step 4: Apply conversion
    if (failed(applyPartialConversion(module, target, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace dhir
} // namespace mlir

// Returns the constant string global `name` holding `value`.
static FailureOr<LLVM::GlobalOp>
getOrCreateStringGlobal(ModuleOp module, ConversionPatternRewriter &rewriter,
                        Location loc, StringRef name, StringRef value) {
  auto type = LLVM::LLVMArrayType::get(
      IntegerType::get(rewriter.getContext(), 8), value.size());
  return getOrCreateConstantGlobal(module, rewriter, loc, name, type,
                                   rewriter.getStringAttr(value),
                                   "a constant string of the cluster's "
                                   "topology");
}

static FailureOr<Value>
createRuntimeTopology(ModuleOp module, ConversionPatternRewriter &rewriter,
                      Location loc) {
  auto devicesAttr = module->getAttrOfType<ArrayAttr>(kTargetDevicesAttrName);
  assert(devicesAttr && "ConvertDhirToMPIPass checks for the devices");

  struct NodeInfo {
    std::string nodeIdGlobalName;
    std::string archGlobalName;
    int gpuCount;
    float cost;
  };

  SmallVector<NodeInfo> nodes;

  auto ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext());

  // create LLVM structs to pass on to buildRankNodeMaps - has to mirror
  // RuntimeNode/RuntimeTopology memory layout expected by runtime library
  auto runtimeNodeTy = LLVM::LLVMStructType::getLiteral(
      rewriter.getContext(),
      {ptrTy, ptrTy, rewriter.getI32Type(), rewriter.getF32Type()});
  auto runtimeTopologyTy = LLVM::LLVMStructType::getLiteral(
      rewriter.getContext(), {rewriter.getI32Type(), ptrTy});

  int nodeIdx = 0;

  for (auto deviceAttr : devicesAttr) {
    auto targetSpec = cast<mlir::TargetDeviceSpecAttr>(deviceAttr);
    auto nodeIdAttr = getDeviceAttribute(targetSpec, "node_id");
    auto archAttr = getDeviceAttribute(targetSpec, "arch");
    auto costAttr = getDeviceAttribute(targetSpec, "cost");

    std::string nodeIdTerminated =
        cast<StringAttr>(nodeIdAttr).getValue().str();
    nodeIdTerminated.push_back('\0');

    std::string archTerminated = cast<StringAttr>(archAttr).getValue().str();
    archTerminated.push_back('\0');

    std::string nodeIdGlobalName = "__dhir_node_str_" + std::to_string(nodeIdx);
    std::string archGlobalName = "__dhir_arch_str_" + std::to_string(nodeIdx);
    // Host names and CPU architectures, for the runtime to match ranks to
    // nodes.
    if (failed(getOrCreateStringGlobal(module, rewriter, loc, nodeIdGlobalName,
                                       nodeIdTerminated)) ||
        failed(getOrCreateStringGlobal(module, rewriter, loc, archGlobalName,
                                       archTerminated)))
      return failure();

    NodeInfo info;

    info.nodeIdGlobalName = nodeIdGlobalName;
    info.archGlobalName = archGlobalName;
    // DhirDialect's verifier has checked that it is a signless integer that
    // fits the runtime's i32.
    info.gpuCount = static_cast<int>(
        *getSignlessIntValue(getDeviceAttribute(targetSpec, "gpu_count")));
    info.cost = cast<FloatAttr>(costAttr).getValueAsDouble();

    nodes.push_back(info);
    nodeIdx++;
  }

  // allocate RuntimeNode[] on the stack
  Value numNodes = rewriter.create<LLVM::ConstantOp>(
      loc, rewriter.getI64Type(), rewriter.getI64IntegerAttr(nodes.size()));
  Value nodeArray =
      rewriter.create<LLVM::AllocaOp>(loc, ptrTy, runtimeNodeTy, numNodes);

  Value zeroI64 = rewriter.create<LLVM::ConstantOp>(
      loc, rewriter.getI64Type(), rewriter.getI64IntegerAttr(0));
  Value zeroI32 = rewriter.create<LLVM::ConstantOp>(
      loc, rewriter.getI32Type(), rewriter.getI32IntegerAttr(0));
  Value oneI64 = rewriter.create<LLVM::ConstantOp>(
      loc, rewriter.getI64Type(), rewriter.getI64IntegerAttr(1));
  Value oneI32 = rewriter.create<LLVM::ConstantOp>(
      loc, rewriter.getI32Type(), rewriter.getI32IntegerAttr(1));
  Value twoI32 = rewriter.create<LLVM::ConstantOp>(
      loc, rewriter.getI32Type(), rewriter.getI32IntegerAttr(2));
  Value threeI32 = rewriter.create<LLVM::ConstantOp>(
      loc, rewriter.getI32Type(), rewriter.getI32IntegerAttr(3));

  // populate RuntimeNode entries from collected topology information
  for (size_t i = 0; i < nodes.size(); i++) {
    Value nodeIndex = rewriter.create<LLVM::ConstantOp>(
        loc, rewriter.getI64Type(), rewriter.getI64IntegerAttr(i));
    Value nodePtr = rewriter.create<LLVM::GEPOp>(
        loc, ptrTy, runtimeNodeTy, nodeArray, ValueRange{nodeIndex});
    Value nodeString = rewriter.create<LLVM::AddressOfOp>(
        loc, ptrTy, nodes[i].nodeIdGlobalName);
    Value archString =
        rewriter.create<LLVM::AddressOfOp>(loc, ptrTy, nodes[i].archGlobalName);
    Value nodeIdField = rewriter.create<LLVM::GEPOp>(
        loc, ptrTy, runtimeNodeTy, nodePtr, ValueRange{zeroI64, zeroI32});
    Value archField = rewriter.create<LLVM::GEPOp>(
        loc, ptrTy, runtimeNodeTy, nodePtr, ValueRange{zeroI64, oneI32});
    Value gpuCountField = rewriter.create<LLVM::GEPOp>(
        loc, ptrTy, runtimeNodeTy, nodePtr, ValueRange{zeroI64, twoI32});
    Value costField = rewriter.create<LLVM::GEPOp>(
        loc, ptrTy, runtimeNodeTy, nodePtr, ValueRange{zeroI64, threeI32});

    rewriter.create<LLVM::StoreOp>(loc, nodeString, nodeIdField);
    rewriter.create<LLVM::StoreOp>(loc, archString, archField);
    rewriter.create<LLVM::StoreOp>(
        loc,
        rewriter.create<LLVM::ConstantOp>(
            loc, rewriter.getI32Type(),
            rewriter.getI32IntegerAttr(nodes[i].gpuCount)),
        gpuCountField);
    rewriter.create<LLVM::StoreOp>(loc,
                                   rewriter.create<LLVM::ConstantOp>(
                                       loc, rewriter.getF32Type(),
                                       rewriter.getF32FloatAttr(nodes[i].cost)),
                                   costField);
  }

  // build RuntimeTopology pointing at the node array
  Value topology =
      rewriter.create<LLVM::AllocaOp>(loc, ptrTy, runtimeTopologyTy, oneI64);

  Value numNodesField = rewriter.create<LLVM::GEPOp>(
      loc, ptrTy, runtimeTopologyTy, topology, ValueRange{zeroI64, zeroI32});

  Value nodesField = rewriter.create<LLVM::GEPOp>(
      loc, ptrTy, runtimeTopologyTy, topology, ValueRange{zeroI64, oneI32});

  Value numNodesConst = rewriter.create<LLVM::ConstantOp>(
      loc, rewriter.getI32Type(), rewriter.getI32IntegerAttr(nodes.size()));

  rewriter.create<LLVM::StoreOp>(loc, numNodesConst, numNodesField);
  rewriter.create<LLVM::StoreOp>(loc, nodeArray, nodesField);

  return topology;
}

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

// `buffer` as a memref of identity layout, or null if it has none. gpu.memcpy
// is lowered to one copy that starts at the aligned pointer, without the
// memref's offset, so a contiguous view (such as some rows of a buffer) is
// given a descriptor that points to its first element.
static Value getIdentityLayoutView(OpBuilder &b, Location loc, Value buffer) {
  auto type = cast<MemRefType>(buffer.getType());
  if (type.getLayout().isIdentity())
    return buffer;
  if (!type.hasStaticShape() || type.getMemorySpace() ||
      getContiguity(type) != Contiguity::Contiguous)
    return nullptr;
  FailureOr<int64_t> bytes = getElementBytes(
      b.getInsertionBlock()->getParentOp(), loc, type.getElementType());
  if (failed(bytes))
    return nullptr;
  auto identityType = MemRefType::get(type.getShape(), type.getElementType());
  LLVMTypeConverter converter(b.getContext());
  Value descriptor = MemRefDescriptor::fromStaticShape(
      b, loc, converter, identityType,
      getFirstElementPtr(b, loc, buffer, *bytes));
  return b.create<UnrealizedConversionCastOp>(loc, identityType, descriptor)
      .getResult(0);
}

// Whether `task` writes every element of its output `value` without reading any
// first, so that the device copy need not start with the buffer's contents.
static bool overwritesOutput(const TaskOpInfo &task, Value value) {
  if (llvm::is_contained(task.reads, value) ||
      llvm::is_contained(task.capturedReads, value) ||
      !llvm::is_contained(task.writes, value))
    return false;
  auto attr = task.op->getAttrOfType<DenseI64ArrayAttr>("overwrittenOutputs");
  if (!attr)
    return false;
  for (auto [index, write] : llvm::enumerate(task.writes))
    if (write == value &&
        !llvm::is_contained(attr.asArrayRef(), static_cast<int64_t>(index)))
      return false;
  return true;
}

// Gives each buffer the GPU task `task` reads or writes a device copy, which
// `rankMapping`, the mapping of the task's body, then maps it to.
static SmallVector<StagedBuffer> stageGpuBuffers(OpBuilder &b, Location loc,
                                                 const TaskOpInfo &task,
                                                 IRMapping &rankMapping) {
  // capturedReads: buffers the body uses without taking them as operands, such
  // as a constant table that torch-mlir's embedding lookup loads from. The
  // kernel cannot read them on the host.
  llvm::SetVector<Value> originals;
  originals.insert(task.writes.begin(), task.writes.end());
  originals.insert(task.reads.begin(), task.reads.end());
  originals.insert(task.capturedReads.begin(), task.capturedReads.end());

  SmallVector<StagedBuffer> staged;
  for (Value original : originals) {
    StagedBuffer s;
    s.original = original;
    s.buffer = rankMapping.lookupOrNull(original);
    if (!s.buffer)
      continue;

    auto type = cast<MemRefType>(s.buffer.getType());
    SmallVector<Value> dynamicSizes;
    for (int64_t i = 0; i < type.getRank(); ++i)
      if (type.isDynamicDim(i))
        dynamicSizes.push_back(b.create<memref::DimOp>(loc, s.buffer, i));
    auto identityType =
        MemRefType::get(type.getShape(), type.getElementType(),
                        MemRefLayoutAttrInterface{}, type.getMemorySpace());

    bool copyIn = !overwritesOutput(task, original);
    s.host = getIdentityLayoutView(b, loc, s.buffer);
    if (!s.host) {
      s.isTemporary = true;
      s.host = b.create<memref::AllocOp>(loc, identityType, dynamicSizes);
      if (copyIn)
        b.create<memref::CopyOp>(loc, s.buffer, s.host);
    }
    s.device = b.create<gpu::AllocOp>(loc, TypeRange(identityType),
                                      ValueRange{}, dynamicSizes, ValueRange{})
                   .getMemref();
    if (copyIn)
      b.create<gpu::MemcpyOp>(loc, TypeRange{}, ValueRange{}, s.device, s.host);
    rankMapping.map(original, s.device);
    staged.push_back(s);
  }
  return staged;
}

// After the kernel: copies the buffers the task wrote back to the host, and
// frees what stageGpuBuffers allocated.
static void unstageGpuBuffers(OpBuilder &b, Location loc,
                              const TaskOpInfo &task,
                              ArrayRef<StagedBuffer> staged) {
  for (const StagedBuffer &s : staged) {
    // The body may also write buffers that are not outputs (on one node).
    if (!llvm::is_contained(task.writes, s.original) &&
        !llvm::is_contained(task.capturedWrites, s.original))
      continue;
    b.create<gpu::MemcpyOp>(loc, TypeRange{}, ValueRange{}, s.host, s.device);
    if (s.isTemporary)
      b.create<memref::CopyOp>(loc, s.host, s.buffer);
  }
  for (const StagedBuffer &s : staged) {
    b.create<gpu::DeallocOp>(loc, TypeRange{}, ValueRange{}, s.device);
    if (s.isTemporary)
      b.create<memref::DeallocOp>(loc, s.host);
  }
}

// The memref.alloc ops that a schedule has beside its tasks, outside any task
// loop, and the pure ops that use them (views, sizes). Emitted at the top of
// the function, all of the schedule's intermediate buffers would exist at once;
// each of these is instead emitted just before the first level, task loop or
// other op that uses it. The deallocations are scheduled in levels already.
//
// memref.alloca ops are not deferred: they stay in the function's entry block,
// as the stack is only released when the function returns and elsewhere they
// would become dynamic allocations.
class DeferredAllocations {
public:
  // Takes `op`, one of the schedule's unscheduled ops, visited in program
  // order, if it is to be emitted later.
  bool take(Operation &op) {
    if (!isa<memref::AllocOp>(op) &&
        !DependencyGraph::usesScheduledResult(op, pending))
      return false;
    pending.insert(&op);
    return true;
  }

  // Emits what `user`, or an op nested in it, needs and is not emitted yet.
  void emitFor(Operation *user, ConversionPatternRewriter &rewriter,
               IRMapping &mapping) {
    if (pending.empty())
      return;
    user->walk([&](Operation *nested) {
      for (Value operand : nested->getOperands()) {
        Operation *def = operand.getDefiningOp();
        if (!def || !pending.erase(def))
          continue;
        emitFor(def, rewriter, mapping);
        rewriter.clone(*def, mapping);
      }
    });
  }

private:
  llvm::DenseSet<Operation *> pending;
};

// Whether the GPU task `task` has anything to do when the program runs, or null
// if it surely has: one that writes only buffers without elements has not, and
// its kernel, whose grid would be empty, cannot be launched. A node may get no
// rows of a loop whose bounds are not constant.
static Value makeHasWork(OpBuilder &b, Location loc, const TaskOpInfo &task,
                         const IRMapping &mapping) {
  if (!task.isGPU() || !task.capturedWrites.empty() ||
      llvm::any_of(task.writes, [](Value write) {
        auto type = dyn_cast<MemRefType>(write.getType());
        return !type || type.hasStaticShape();
      }))
    return nullptr;
  Value hasWork;
  for (Value write : task.writes) {
    Value buffer = mapping.lookupOrDefault(write);
    auto type = cast<MemRefType>(write.getType());
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value hasElements;
    for (int64_t i = 0; i < type.getRank(); ++i) {
      if (!type.isDynamicDim(i))
        continue;
      Value isPositive = b.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::sgt,
          b.create<memref::DimOp>(loc, buffer, i), zero);
      hasElements = hasElements
                        ? b.create<arith::AndIOp>(loc, hasElements, isPositive)
                        : isPositive;
    }
    hasWork = hasWork ? b.create<arith::OrIOp>(loc, hasWork, hasElements)
                      : hasElements;
  }
  return hasWork;
}

// Emits the communication after the tasks of `level`: what they wrote goes to
// node 0, or to every node if a later task needs it there.
static LogicalResult emitLevelCommunication(
    ConversionPatternRewriter &rewriter, Location loc,
    const ClusterValues &cluster, ArrayRef<TaskOpInfo *> level,
    const IRMapping &mapping,
    function_ref<FailureOr<int>(dhir::TaskOp)> resolveNodeIndex) {
  SmallVector<TaskOutputRegion> regions;
  for (const TaskOpInfo *task : level) {
    // Memory ops never communicate.
    if (task->isMemoryOp)
      continue;

    auto taskOp = cast<dhir::TaskOp>(task->op);
    FailureOr<int> node = resolveNodeIndex(taskOp);
    if (failed(node))
      return failure();

    auto partAttr = taskOp->getAttrOfType<BoolAttr>("partitioned");
    bool isPartitioned = !partAttr || partAttr.getValue();
    auto broadcastAttr = taskOp->getAttrOfType<BoolAttr>("needBroadcast");
    bool toAllNodes = broadcastAttr && broadcastAttr.getValue();

    // The region the task wrote of each of its outputs, in output order. Every
    // one is communicated, except those of which linalg-to-dhir found that each
    // node has what it needs.
    auto isIn = [](Attribute list, size_t index) {
      return list &&
             llvm::is_contained(cast<DenseI64ArrayAttr>(list).asArrayRef(),
                                static_cast<int64_t>(index));
    };
    for (auto [index, write] : llvm::enumerate(task->writes)) {
      if (isIn(taskOp.getLocalOutputsAttr(), index))
        continue;
      Value buffer = mapping.lookupOrNull(write);
      if (!buffer)
        return taskOp.emitError("task output buffer not found in mapping");
      if (isPartitioned) {
        FailureOr<Value> region =
            getTaskOutputRegion(rewriter, loc, buffer, taskOp.getOutRanges());
        if (failed(region))
          return failure();
        buffer = *region;
      }
      regions.push_back(
          {buffer, *node,
           toAllNodes || isIn(taskOp.getBroadcastOutputsAttr(), index)});
    }
  }
  return emitRegionExchange(rewriter, loc, cluster, regions);
}

struct ConvertScheduleOp : public OpConversionPattern<mlir::dhir::ScheduleOp> {
  bool emitMpiInit;

  ConvertScheduleOp(MLIRContext *ctx, bool emitMpiInit = false)
      : OpConversionPattern(ctx), emitMpiInit(emitMpiInit) {}

  LogicalResult
  matchAndRewrite(mlir::dhir::ScheduleOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    // Do the dependence analysis.
    SmallVector<ScheduleStage> stages = getScheduleStages(op);
    std::vector<DependencyGraph> graphs(stages.size());
    for (auto [stage, graph] : llvm::zip_equal(stages, graphs)) {
      if (failed(graph.build(stage)))
        return failure();
      graph.printDiGraph();
      if (failed(graph.schedule(op)))
        return failure();
    }

    // Now that we have the level vectors. Let's generate code for them!

    auto loc = op.getLoc();
    auto module = op->getParentOfType<mlir::ModuleOp>();

    mlir::IRMapping mapping;

    // The schedule's verifier has checked that `inputs` describes these
    // arguments.
    auto funcType = mlir::FunctionType::get(
        rewriter.getContext(), op.getBody().front().getArgumentTypes(), {});
    auto func = rewriter.create<mlir::func::FuncOp>(loc, op.getScheduleName(),
                                                    funcType);
    // The attributes std-to-dhir kept of the function the schedule came from.
    if (DictionaryAttr funcAttrs = op.getFuncAttrsAttr())
      for (NamedAttribute attr : funcAttrs)
        func->setAttr(attr.getName(), attr.getValue());
    for (auto [index, input] : llvm::enumerate(op.getInputs()))
      if (auto argAttrs = dyn_cast_or_null<DictionaryAttr>(
              cast<DictionaryAttr>(input).get("attrs")))
        func.setArgAttrs(index, argAttrs);

    Block *block = func.addEntryBlock();

    for (const auto &arg :
         llvm::enumerate(op.getRegion().getBlocks().front().getArguments())) {
      mapping.map(arg.value(), block->getArgument(arg.index()));
    }

    rewriter.setInsertionPointToEnd(block);

    // MPI Boilerplate
    auto retVal = mlir::mpi::RetvalType::get(rewriter.getContext());
    if (emitMpiInit)
      rewriter.create<mlir::mpi::InitOp>(loc, retVal);
    auto comm = rewriter.create<mlir::mpi::CommWorldOp>(
        loc, mlir::mpi::CommType::get(rewriter.getContext()));
    auto rank = rewriter.create<mpi::CommRankOp>(loc, rewriter.getI32Type(),
                                                 comm->getResult(0));
    FailureOr<Value> topologyOr = createRuntimeTopology(module, rewriter, loc);
    if (failed(topologyOr))
      return failure();
    Value topology = *topologyOr;

    auto devicesAttr = module->getAttrOfType<ArrayAttr>(kTargetDevicesAttrName);
    int numNodes = devicesAttr.size();

    auto mapType = MemRefType::get({numNodes}, rewriter.getI32Type());

    // rank-node mapping tables, filled in by the runtime; on the stack, so
    // that they are freed when the schedule returns
    Value rankToNodeMap = rewriter.create<memref::AllocaOp>(loc, mapType);
    Value nodeToRankMap = rewriter.create<memref::AllocaOp>(loc, mapType);

    auto ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext());

    // extract aligned pointers so we can pass raw pointers instead of a memref
    // descriptor to the runtime function
    Value rankMapIdxPtr =
        rewriter.create<memref::ExtractAlignedPointerAsIndexOp>(loc,
                                                                rankToNodeMap);
    Value nodeMapIdxPtr =
        rewriter.create<memref::ExtractAlignedPointerAsIndexOp>(loc,
                                                                nodeToRankMap);

    Value rankMapI64 = rewriter.create<arith::IndexCastOp>(
        loc, rewriter.getI64Type(), rankMapIdxPtr);
    Value nodeMapI64 = rewriter.create<arith::IndexCastOp>(
        loc, rewriter.getI64Type(), nodeMapIdxPtr);

    Value rankMapPtr =
        rewriter.create<LLVM::IntToPtrOp>(loc, ptrTy, rankMapI64);
    Value nodeMapPtr =
        rewriter.create<LLVM::IntToPtrOp>(loc, ptrTy, nodeMapI64);

    // libs/runtimeHardwareMapping.cc
    FailureOr<func::FuncOp> runtimeFunc = getOrDeclareRuntimeFunction(
        module, rewriter, loc, "buildRankNodeMaps",
        rewriter.getFunctionType({ptrTy, ptrTy, ptrTy}, {}));
    if (failed(runtimeFunc))
      return failure();

    // emit a call to the runtime function buildRankNodeMaps
    rewriter.create<func::CallOp>(loc, *runtimeFunc,
                                  ValueRange{topology, rankMapPtr, nodeMapPtr});

    Value rankIndex = rewriter.create<arith::IndexCastOp>(
        loc, rewriter.getIndexType(), rank.getResult(0));
    Value rankNode = rewriter.create<memref::LoadOp>(loc, rankToNodeMap,
                                                     ValueRange{rankIndex});

    ClusterValues cluster{module,        comm->getResult(0), rank.getResult(0),
                          nodeToRankMap, nodeMapPtr,         numNodes};

    // we take target device information from the taskOp rather than relying on
    // ordering in the DLTI attributes
    DenseMap<Attribute, int> deviceToIndex;

    for (auto [idx, dev] : llvm::enumerate(devicesAttr))
      deviceToIndex[dev] = idx;

    auto resolveNodeIndex = [&](dhir::TaskOp taskOp) -> FailureOr<int> {
      auto devIt = deviceToIndex.find(taskOp.getTarget());
      if (devIt == deviceToIndex.end())
        return taskOp.emitError(
            "task target device not found in dhir.target_devices");
      return devIt->second;
    };

    DeferredAllocations deferred;
    // Lowers the tasks and memory ops of a stage at the insertion point.
    auto emitLevels = [&](DependencyGraph &graph) -> LogicalResult {
      DHIR_DEPGRAPH_LOG(llvm::errs()
                        << "Size: " << graph.levels.size() << "\n");
      for (const std::vector<size_t> &levelIndices : graph.levels) {
        std::vector<TaskOpInfo *> level = graph.tasksAt(levelIndices);

        // The ops of a level are independent of each other: free buffers before
        // allocating the ones this level is the first to use.
        auto isDealloc = [](TaskOpInfo *task) {
          return isa<memref::DeallocOp>(task->op);
        };
        std::stable_partition(level.begin(), level.end(), isDealloc);
        for (auto task : level) {
          // Outside every rank's scf.if, so that later levels can use it.
          deferred.emitFor(task->op, rewriter, mapping);
          if (isDealloc(task))
            rewriter.clone(*task->op, mapping);
        }

        for (auto task : level) {
          if (isDealloc(task))
            continue;

          // Run non-task memory ops unconditionally on every node in scheduled
          // level order.
          if (task->isMemoryOp) {
            rewriter.clone(*task->op, mapping);
            continue;
          }

          auto taskOp = cast<dhir::TaskOp>(task->op);
          auto nodeIdxOr = resolveNodeIndex(taskOp);
          if (failed(nodeIdxOr))
            return failure();
          int targetNodeIdx = *nodeIdxOr;

          // Only outputs are communicated: the other nodes would silently keep
          // the old contents.
          if (devicesAttr.size() > 1 && !task->capturedWrites.empty())
            return taskOp.emitError("task writes a buffer of type ")
                   << task->capturedWrites.front().getType()
                   << " that is not one of its outputs, so the other nodes "
                      "would not receive it";

          auto targetNode =
              rewriter.create<arith::ConstantIntOp>(loc, targetNodeIdx, 32);
          Value cond = rewriter.create<arith::CmpIOp>(loc, rewriter.getI1Type(),
                                                      arith::CmpIPredicate::eq,
                                                      rankNode, targetNode);
          if (Value hasWork = makeHasWork(rewriter, loc, *task, mapping))
            cond = rewriter.create<arith::AndIOp>(loc, cond, hasWork);

          rewriter.create<mlir::scf::IfOp>(
              loc, cond, [&](OpBuilder &ifbuilder, Location loc) {
                Block &taskBlock = task->op->getRegion(0).front();
                IRMapping rankMapping = mapping;
                SmallVector<StagedBuffer> staged;
                if (task->isGPU())
                  staged = stageGpuBuffers(ifbuilder, loc, *task, rankMapping);

                // The body's arguments, if it has any, stand for the task's
                // inputs and outputs (on a GPU node, for their device copies).
                for (BlockArgument arg : taskBlock.getArguments())
                  rankMapping.map(arg,
                                  rankMapping.lookupOrDefault(
                                      taskOp->getOperand(arg.getArgNumber())));

                for (auto &op : taskBlock) {
                  if (mlir::isa<mlir::dhir::YieldOp>(op))
                    continue;

                  ifbuilder.clone(op, rankMapping);
                }

                unstageGpuBuffers(ifbuilder, loc, *task, staged);

                ifbuilder.create<mlir::scf::YieldOp>(loc);
              });
        }

        if (failed(emitLevelCommunication(rewriter, loc, cluster, level,
                                          mapping, resolveNodeIndex)))
          return failure();
      }
      return success();
    };

    // A stage without a task loop. First its ops without memory effects,
    // memref.alloca ops included; then the levels, which hold the tasks and the
    // ops with memory effects. Allocations and what uses them wait for the
    // first level that needs them. An alloca is in a level only if its size
    // comes from an op that is, and it is outside every rank's scf.if there
    // too.
    auto emitStraightLine = [&](const ScheduleStage &stage,
                                DependencyGraph &graph) -> LogicalResult {
      // A stage without tasks beside task loops: every node runs its ops as
      // they are.
      if (stages.size() > 1 && !stage.hasTasks()) {
        for (Operation *o : stage.ops) {
          deferred.emitFor(o, rewriter, mapping);
          rewriter.clone(*o, mapping);
        }
        return success();
      }
      llvm::DenseSet<Operation *> scheduled;
      for (const TaskOpInfo &info : graph.tasks)
        scheduled.insert(info.op);
      for (Operation *o : stage.ops)
        if (!scheduled.contains(o) && !deferred.take(*o))
          rewriter.clone(*o, mapping);
      return emitLevels(graph);
    };

    // A task loop. In each iteration, the ops of its body (subviews, constants,
    // allocations, ...) come before the tasks, except those from the first one
    // with memory effects after the last task on, which come after the last
    // level.
    auto emitTaskLoop = [&](scf::ForOp loop,
                            DependencyGraph &graph) -> LogicalResult {
      // In the loop, a buffer would be another one in each iteration.
      deferred.emitFor(loop, rewriter, mapping);
      auto newLoop = rewriter.create<scf::ForOp>(
          loc, mapping.lookupOrDefault(loop.getLowerBound()),
          mapping.lookupOrDefault(loop.getUpperBound()),
          mapping.lookupOrDefault(loop.getStep()));
      mapping.map(loop.getInductionVar(), newLoop.getInductionVar());

      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(newLoop.getBody()->getTerminator());
      for (Operation &o : loop.getBody()->without_terminator())
        if (!isa<dhir::TaskOp>(o) && !graph.inLoopEpilogue(&o))
          rewriter.clone(o, mapping);
      if (failed(emitLevels(graph)))
        return failure();
      for (Operation &o : loop.getBody()->without_terminator())
        if (graph.inLoopEpilogue(&o))
          rewriter.clone(o, mapping);
      return success();
    };

    for (auto [stage, graph] : llvm::zip_equal(stages, graphs))
      if (failed(stage.taskLoop ? emitTaskLoop(stage.taskLoop, graph)
                                : emitStraightLine(stage, graph)))
        return failure();

    // The final barrier. The results do not need it, but without it a rank that
    // only sends could run any number of calls ahead of node 0's, which would
    // have to buffer its messages.
    rewriter.create<mpi::Barrier>(loc, retVal, comm->getResult(0));
    rewriter.create<func::ReturnOp>(loc);
    rewriter.eraseOp(op);

    return success();
  }
};

namespace {
struct ConvertDhirToMPIPass
    : public mlir::dhir::impl::ConvertDhirToMPIPassBase<ConvertDhirToMPIPass> {
  using ConvertDhirToMPIPassBase::ConvertDhirToMPIPassBase;

  void runOnOperation() override {
    mlir::MLIRContext *context = &getContext();

    ModuleOp module = getOperation();

    ConversionTarget target(getContext());
    target.addLegalDialect<mlir::scf::SCFDialect>();
    target.addLegalDialect<mlir::memref::MemRefDialect>();
    target.addLegalDialect<mlir::arith::ArithDialect>();
    target.addLegalDialect<mlir::LLVM::LLVMDialect>();
    target.addLegalDialect<mlir::func::FuncDialect>();
    target.addLegalDialect<mlir::mpi::MPIDialect>();
    target.addLegalDialect<mlir::affine::AffineDialect>();
    target.addLegalDialect<mlir::omp::OpenMPDialect>();
    target.addLegalDialect<mlir::gpu::GPUDialect>();
    target.addLegalDialect<mlir::math::MathDialect>();
    target.addLegalDialect<mlir::cf::ControlFlowDialect>();

    // From an LLVM descriptor (getIdentityLayoutView).
    target.addLegalOp<UnrealizedConversionCastOp>();

    target.addIllegalOp<dhir::ScheduleOp>();

    // Only dhir.schedule is lowered, so a DHIR op outside one would be left
    // behind.
    auto reportOutsideSchedule = [](Operation *op) {
      if (isa<dhir::ScheduleOp>(op))
        return WalkResult::skip();
      if (!isa_and_nonnull<dhir::DhirDialect>(op->getDialect()))
        return WalkResult::advance();
      mlir::emitError(op->getLoc())
          << "'" << op->getName()
          << "' is not in a dhir.schedule, which is all convert-dhir-to-mpi "
             "lowers (run convert-std-to-dhir first)";
      return WalkResult::interrupt();
    };
    WalkResult outsideSchedule =
        module.walk<WalkOrder::PreOrder>(reportOutsideSchedule);
    if (outsideSchedule.wasInterrupted())
      return signalPassFailure();

    // ConvertScheduleOp reads the cluster's devices from the module, which
    // dhir-attach-topology puts there; DhirDialect's verifier has checked them.
    WalkResult topology = module.walk([](dhir::ScheduleOp schedule) {
      if (schedule->getParentOfType<ModuleOp>()->hasAttr(
              kTargetDevicesAttrName))
        return WalkResult::advance();
      mlir::emitError(schedule.getLoc())
          << "lowering to MPI needs the cluster's devices in "
          << kTargetDevicesAttrName
          << " on the module (run dhir-attach-topology first)";
      return WalkResult::interrupt();
    });
    if (topology.wasInterrupted())
      return signalPassFailure();

    // A task loop is rebuilt without iter_args, so loop-carried values would be
    // left referring to the erased loop.
    WalkResult carried = module.walk([](dhir::ScheduleOp schedule) {
      for (const ScheduleStage &stage : getScheduleStages(schedule)) {
        scf::ForOp taskLoop = stage.taskLoop;
        if (!taskLoop || taskLoop.getNumRegionIterArgs() == 0)
          continue;
        taskLoop.emitOpError()
            << "is the task loop of a dhir.schedule and carries values "
               "(iter_args), which convert-dhir-to-mpi does not support";
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (carried.wasInterrupted())
      return signalPassFailure();

    // Each schedule becomes a function of its name, which must therefore be
    // the name of no other schedule or symbol.
    llvm::StringMap<dhir::ScheduleOp> scheduleNames;
    WalkResult nameClash = module.walk([&](dhir::ScheduleOp schedule) {
      StringRef name = schedule.getScheduleName();
      auto [it, inserted] = scheduleNames.try_emplace(name, schedule);
      if (!inserted) {
        InFlightDiagnostic diag = mlir::emitError(schedule.getLoc())
                                  << "another dhir.schedule is named '" << name
                                  << "', so they would lower to two functions "
                                     "of one name";
        diag.attachNote(it->second.getLoc()) << "the other schedule";
        return WalkResult::interrupt();
      }
      if (Operation *symbol = SymbolTable::lookupSymbolIn(module, name)) {
        InFlightDiagnostic diag =
            mlir::emitError(schedule.getLoc())
            << "dhir.schedule '" << name
            << "' would lower to a function of the name of an existing '"
            << symbol->getName() << "'";
        diag.attachNote(symbol->getLoc()) << "the existing symbol";
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (nameClash.wasInterrupted())
      return signalPassFailure();

    RewritePatternSet patterns(context);
    patterns.add<ConvertScheduleOp>(context, emitMpiInit);

    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};
} // namespace

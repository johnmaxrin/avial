#pragma once
#include "mlir/Conversion/Passes.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"

#include "includes/dhirDialect.h"
#include "includes/dhirTypes.h"
#include "includes/utils.h"
#include "conversions/topology.h"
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

mlir::Value materializeOpFoldResult(mlir::OpFoldResult ofr,
                                    mlir::ConversionPatternRewriter &rewriter);
static mlir::SmallVector<mlir::Value>
materializeOpFoldResults(mlir::ConversionPatternRewriter &rewriter,
                         mlir::ArrayRef<mlir::OpFoldResult> ofrs);

using namespace mlir;
using namespace dhir;

#include "mlir/Dialect/GPU/Transforms/ParallelLoopMapper.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"

namespace {

// Copy these from the ParallelLoopMapper.cpp since they're in anonymous
// namespace
enum MappingLevel { MapGrid = 0, MapBlock = 1, Sequential = 2 };
enum class MappingPolicy { OutermostFirst, InnermostFirst };

static constexpr int kNumHardwareIds = 3;

static MappingLevel &operator++(MappingLevel &mappingLevel) {
  if (mappingLevel < Sequential) {
    mappingLevel = static_cast<MappingLevel>(mappingLevel + 1);
  }
  return mappingLevel;
}

static mlir::gpu::Processor getHardwareIdForMapping(MappingLevel level,
                                                    int dimension) {
  if (dimension >= kNumHardwareIds || level == Sequential)
    return mlir::gpu::Processor::Sequential;

  switch (level) {
  case MapGrid:
    switch (dimension) {
    case 0:
      return mlir::gpu::Processor::BlockX;
    case 1:
      return mlir::gpu::Processor::BlockY;
    case 2:
      return mlir::gpu::Processor::BlockZ;
    default:
      return mlir::gpu::Processor::Sequential;
    }
  case MapBlock:
    switch (dimension) {
    case 0:
      return mlir::gpu::Processor::ThreadX;
    case 1:
      return mlir::gpu::Processor::ThreadY;
    case 2:
      return mlir::gpu::Processor::ThreadZ;
    default:
      return mlir::gpu::Processor::Sequential;
    }
  default:
    return mlir::gpu::Processor::Sequential;
  }
}

static void
mapParallelOp(mlir::scf::ParallelOp parallelOp,
              MappingLevel mappingLevel = MapGrid,
              MappingPolicy mappingPolicy = MappingPolicy::OutermostFirst) {
  // Do not try to add a mapping to already mapped loops or nested loops.
  if (parallelOp->getAttr(mlir::gpu::getMappingAttrName()) ||
      ((mappingLevel == MapGrid) &&
       parallelOp->getParentOfType<mlir::scf::ParallelOp>()))
    return;

  const int numLoops = static_cast<int>(parallelOp.getNumLoops());
  const int loopsToMap = std::min(numLoops, kNumHardwareIds);

  mlir::MLIRContext *ctx = parallelOp.getContext();
  mlir::Builder b(ctx);
  llvm::SmallVector<mlir::gpu::ParallelLoopDimMappingAttr, 4> attrs;
  attrs.reserve(numLoops);

  for (int i = 0; i < numLoops; ++i) {
    int hwMapping = kNumHardwareIds;
    if (i < loopsToMap) {
      hwMapping = (mappingPolicy == MappingPolicy::OutermostFirst)
                      ? i
                      : (loopsToMap - 1 - i);
    }

    attrs.push_back(b.getAttr<mlir::gpu::ParallelLoopDimMappingAttr>(
        getHardwareIdForMapping(mappingLevel, hwMapping), b.getDimIdentityMap(),
        b.getDimIdentityMap()));
  }

  (void)mlir::gpu::setMappingAttr(parallelOp, attrs);

  ++mappingLevel;
  // Parallel loop operations are immediately nested
  for (mlir::Operation &op : *parallelOp.getBody()) {
    if (auto nested = llvm::dyn_cast<mlir::scf::ParallelOp>(op))
      mapParallelOp(nested, mappingLevel, mappingPolicy);
  }
}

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
  bool tooBig = counts[xDim] && *counts[xDim] > kMaxGridX;
  for (unsigned i = 0; i < numLoops; ++i) {
    unsigned dim = numLoops - 1 - i;
    if (dim == xDim)
      continue;
    blocks[dim] = yz[next++];
    tooBig |= counts[dim] && *counts[dim] > kMaxGridYZ;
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
    diag << " blocks, but CUDA allows at most " << kMaxGridYZ << " in y and z";
    return diag;
  }
  setMapping(tiles, blocks);

  llvm::SmallVector<mlir::gpu::Processor> threads(numLoops);
  for (unsigned i = 0; i < numLoops; ++i)
    threads[numLoops - 1 - i] = getHardwareIdForMapping(MapBlock, i);
  setMapping(inner, threads);

  inner.walk([&](mlir::scf::ParallelOp nested) {
    if (nested != inner)
      mapParallelOp(nested, Sequential);
  });
  return mlir::success();
}

} // namespace

namespace mlir {
namespace dhir {
#define GEN_PASS_DEF_SELECTIVEGPUCONVERSIONPASS
#define GEN_PASS_DEF_LOWERMPIDIALECTTOLLVMPASS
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

    // MPI handle constants differ between implementations; say when we fall
    // back to MPICH. At the module's location: Operation::emitWarning would
    // print the whole module.
    bool hasMpiOps =
        module
            .walk([](Operation *o) {
              return isa_and_nonnull<mpi::MPIDialect>(o->getDialect())
                         ? WalkResult::interrupt()
                         : WalkResult::advance();
            })
            .wasInterrupted();
    if (hasMpiOps &&
        failed(dlti::query(module, {kMpiImplementationKey}, false)))
      mlir::emitWarning(module.getLoc())
          << "no \"" << kMpiImplementationKey
          << "\" in DLTI, defaulting to MPICH (set mpi-impl on "
             "dhir-attach-topology, or pass --mpi-impl with the original "
             "interface)";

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

mlir::Value materializeOpFoldResult(OpFoldResult ofr,
                                    ConversionPatternRewriter &rewriter) {
  if (auto val = ofr.dyn_cast<mlir::Value>())
    return val;
  if (auto attr = mlir::dyn_cast<mlir::Attribute>(ofr)) {
    mlir::IntegerAttr intAttr =
        mlir::dyn_cast<mlir::IntegerAttr>(ofr.get<Attribute>());
    return rewriter.create<arith::ConstantIndexOp>(
        rewriter.getUnknownLoc(), intAttr.getValue().getSExtValue());
  }

  llvm_unreachable("Unsupported OpFoldResult kind");
}

static SmallVector<Value>
materializeOpFoldResults(ConversionPatternRewriter &rewriter,
                         ArrayRef<OpFoldResult> ofrs) {
  SmallVector<Value> values;
  values.reserve(ofrs.size());
  for (OpFoldResult ofr : ofrs)
    values.push_back(materializeOpFoldResult(ofr, rewriter));
  return values;
}

// Returns the constant string global `name` holding `value`, which another
// schedule of the module may have made already. Any other symbol of that name
// is an error: DHIR's names start with __dhir_, so a user's symbol does not
// take its place.
static FailureOr<LLVM::GlobalOp>
getOrCreateStringGlobal(ModuleOp module, ConversionPatternRewriter &rewriter,
                        Location loc, StringRef name, StringRef value) {
  auto type = LLVM::LLVMArrayType::get(
      IntegerType::get(rewriter.getContext(), 8), value.size());
  auto valueAttr = rewriter.getStringAttr(value);
  Operation *existing = SymbolTable::lookupSymbolIn(module, name);
  if (!existing) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(module.getBody());
    return rewriter.create<LLVM::GlobalOp>(loc, type, /*isConstant=*/true,
                                           LLVM::Linkage::Internal, name,
                                           valueAttr);
  }
  auto global = dyn_cast<LLVM::GlobalOp>(existing);
  if (global && global.getConstant() && global.getGlobalType() == type &&
      global.getValueAttr() == valueAttr)
    return global;
  InFlightDiagnostic diag = emitError(loc)
                            << "the module already has a symbol '" << name
                            << "', which dhir-to-mpi needs for a constant "
                               "string of the cluster's topology";
  diag.attachNote(existing->getLoc()) << "the existing symbol";
  return diag;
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
    auto gpuCountAttr = getDeviceAttribute(targetSpec, "gpu_count");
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
    info.gpuCount = cast<IntegerAttr>(gpuCountAttr).getInt();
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

// The runtime's buildRankNodeMaps (libs/runtimeHardwareMapping.cc), declared
// once per module; its name is the runtime library's, so any other symbol of
// that name is an error.
static FailureOr<func::FuncOp> getOrDeclareBuildRankNodeMaps(
    ModuleOp module, ConversionPatternRewriter &rewriter, Location loc) {
  constexpr StringLiteral name = "buildRankNodeMaps";
  auto ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext());
  auto fnType = rewriter.getFunctionType({ptrTy, ptrTy, ptrTy}, {});
  Operation *existing = SymbolTable::lookupSymbolIn(module, name);
  if (!existing) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(module.getBody());
    auto decl = rewriter.create<func::FuncOp>(loc, name, fnType);
    decl.setPrivate();
    return decl;
  }
  auto decl = dyn_cast<func::FuncOp>(existing);
  if (decl && decl.isDeclaration() && decl.getFunctionType() == fnType)
    return decl;
  InFlightDiagnostic diag =
      emitError(loc) << "the module already has a symbol '" << name
                     << "' that is not a func.func declaration of type "
                     << fnType << ", the DHIR runtime function the lowered "
                     << "schedule calls";
  diag.attachNote(existing->getLoc()) << "the existing symbol";
  return diag;
}

struct ConvertScheduleOp : public OpConversionPattern<mlir::dhir::ScheduleOp> {
  bool emitMpiInit;

  ConvertScheduleOp(MLIRContext *ctx, bool emitMpiInit = false)
      : OpConversionPattern(ctx), emitMpiInit(emitMpiInit) {}

  LogicalResult
  matchAndRewrite(mlir::dhir::ScheduleOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    // Do the dependence analysis.
    DependencyGraph dependencyGraph;
    if (failed(dependencyGraph.build(op)))
      return failure();
    dependencyGraph.printDiGraph();
    if (failed(dependencyGraph.schedule(op)))
      return failure();

    // Now that we have the level vector. Let's generate code for it!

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
    auto getNodes = rewriter.create<mpi::CommSizeOp>(
        loc, mpi::RetvalType::get(rewriter.getContext()), rewriter.getI32Type(),
        comm->getResult(0));

    // End of MPI Boilerplate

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

    FailureOr<func::FuncOp> runtimeFunc =
        getOrDeclareBuildRankNodeMaps(module, rewriter, loc);
    if (failed(runtimeFunc))
      return failure();

    // emit a call to the runtime function buildRankNodeMaps
    rewriter.create<func::CallOp>(loc, *runtimeFunc,
                                  ValueRange{topology, rankMapPtr, nodeMapPtr});

    Value rankIndex = rewriter.create<arith::IndexCastOp>(
        loc, rewriter.getIndexType(), rank.getResult(0));
    Value rankNode = rewriter.create<memref::LoadOp>(loc, rankToNodeMap,
                                                     ValueRange{rankIndex});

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

    // Find the top-level scf.for wrapping tasks (ignoring non-task loops).
    mlir::scf::ForOp outerLoop = findTaskLoop(op);
    if (outerLoop)
      DHIR_DEPGRAPH_LOG(llvm::errs() << "Found scf.for loop wrapping tasks\n");

    // In straight-line schedules, non-task memory ops are scheduled in levels
    // rather than cloned into the prologue (a looped schedule has none: build()
    // leaves them in the prologue).
    llvm::DenseSet<Operation *> memoryOps;
    for (auto &info : dependencyGraph.tasks)
      if (info.isMemoryOp)
        memoryOps.insert(info.op);

    // Prologue: everything except tasks, the task loop, scheduled memory ops
    // (emitted per level below) and the epilogue after the task loop. This
    // includes the schedule's memref.alloca ops, cloned once each, at the top
    // of the function, before any rank's scf.if: an alloca has no read or
    // write effects, so the dependence graph schedules one at a level only if
    // its size comes from a scheduled op, and then it is cloned there, also
    // outside every scf.if.
    auto &scheduleOps = op.getBodyRegion().front().getOperations();
    for (auto it = scheduleOps.begin(); it != scheduleOps.end(); ++it) {
      if (mlir::isa<mlir::dhir::TaskOp>(*it) ||
          mlir::isa<mlir::dhir::YieldOp>(*it) ||
          (outerLoop && &*it == outerLoop.getOperation()) ||
          memoryOps.count(&*it) ||
          DependencyGraph::inEpilogue(&*it,
                                      dependencyGraph.scheduleEpilogueStart))
        continue;

      rewriter.clone(*it, mapping);
    }

    // If there's a loop, clone it and set insertion point inside
    mlir::scf::ForOp newForOp = nullptr;
    if (outerLoop) {
      DHIR_DEPGRAPH_LOG(llvm::errs() << "Cloning scf.for loop structure\n");

      // Map loop bounds
      Value lowerBound = mapping.lookupOrDefault(outerLoop.getLowerBound());
      Value upperBound = mapping.lookupOrDefault(outerLoop.getUpperBound());
      Value step = mapping.lookupOrDefault(outerLoop.getStep());

      // Create new loop
      newForOp =
          rewriter.create<mlir::scf::ForOp>(loc, lowerBound, upperBound, step);

      // Map the induction variable
      mapping.map(outerLoop.getInductionVar(), newForOp.getInductionVar());

      // Clone operations inside the loop (subviews, constants, etc.) EXCEPT
      // tasks and the ops that run after them
      Block *loopBody = newForOp.getBody();
      rewriter.setInsertionPointToStart(loopBody);

      for (auto &loopOp : outerLoop.getBody()->getOperations()) {
        if (mlir::isa<mlir::scf::YieldOp>(loopOp) ||
            mlir::isa<mlir::dhir::TaskOp>(loopOp) ||
            DependencyGraph::inEpilogue(&loopOp,
                                        dependencyGraph.loopEpilogueStart))
          continue;

        Operation *clonedOp = rewriter.clone(loopOp, mapping);
      }

      // Set insertion point at the END of loop body, before the yield
      // This is where we'll insert task execution and communication
      rewriter.setInsertionPoint(loopBody->getTerminator());

      DHIR_DEPGRAPH_LOG(llvm::errs()
                        << "Insertion point set inside loop body\n");
    }

    DHIR_DEPGRAPH_LOG(
        llvm::errs() << "Size: " << dependencyGraph.levelVector.size() << "\n");

    // Lower the tasks (they will be inserted at current insertion point)
    for (std::vector<TaskOpInfo *> level : dependencyGraph.levelVector) {
      llvm::DenseMap<Value, Value> gpuBufferMap;
      llvm::SmallVector<Value> toBroadcast;

      for (auto task : level) {
        // Run non-task memory ops unconditionally on every node in scheduled
        // level order.
        if (task->isMemoryOp) {
          rewriter.clone(*task->op, mapping);
          continue;
        }

        auto taskOp = dyn_cast<dhir::TaskOp>(task->op);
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
        auto cond = rewriter.create<arith::CmpIOp>(loc, rewriter.getI1Type(),
                                                   arith::CmpIPredicate::eq,
                                                   rankNode, targetNode);

        rewriter.create<mlir::scf::IfOp>(
            loc, cond, [&](OpBuilder &ifbuilder, Location loc) {
              Block &taskBlock = task->op->getRegion(0).front();
              IRMapping rankMapping = mapping;
              // GPU staging buffers (device, host), freed after the task.
              SmallVector<std::pair<Value, Value>> staging;

              if (task->isGPU()) {
                // Gives `original` (a buffer the task reads or writes) a
                // device copy: a fresh host buffer with an identity layout,
                // then gpu.alloc memory filled from it. The task body uses the
                // device buffer; both are freed after the task.
                auto stage = [&](Value original) {
                  Value buffer = rankMapping.lookupOrNull(original);
                  // An operand both read and written is staged once.
                  if (!buffer || gpuBufferMap.count(buffer))
                    return;

                  auto subviewType = cast<MemRefType>(buffer.getType());
                  SmallVector<Value> dynamicSizes;

                  for (int64_t i = 0; i < subviewType.getRank(); ++i) {
                    if (subviewType.isDynamicDim(i)) {
                      Value dimSize =
                          ifbuilder.create<memref::DimOp>(loc, buffer, i);
                      dynamicSizes.push_back(dimSize);
                    }
                  }

                  auto cleanType = MemRefType::get(
                      subviewType.getShape(), subviewType.getElementType(),
                      MemRefLayoutAttrInterface{},
                      subviewType.getMemorySpace());

                  Value newBuffer = ifbuilder.create<memref::AllocOp>(
                      loc, cleanType, dynamicSizes);
                  ifbuilder.create<memref::CopyOp>(loc, buffer, newBuffer);

                  auto gpuAlloc = ifbuilder.create<gpu::AllocOp>(
                      loc, TypeRange(newBuffer), ValueRange{}, dynamicSizes,
                      ValueRange{});
                  Value gpuBuffer = gpuAlloc.getMemref();
                  ifbuilder.create<gpu::MemcpyOp>(
                      loc, TypeRange{}, ValueRange{}, gpuBuffer, newBuffer);

                  gpuBufferMap[gpuBuffer] = newBuffer;
                  staging.emplace_back(gpuBuffer, newBuffer);
                  rankMapping.map(original, gpuBuffer);
                };

                for (Value write : task->writes)
                  stage(write);
                for (Value read : task->reads)
                  stage(read);
                // Buffers the body uses without taking them as operands, such
                // as a constant table that torch-mlir's embedding lookup
                // loads from: the kernel cannot read them on the host.
                for (Value value : task->capturedReads)
                  stage(value);
              }

              // The body's arguments, if it has any, stand for the task's
              // inputs and outputs (on a GPU node, for their device copies).
              for (BlockArgument arg : taskBlock.getArguments())
                rankMapping.map(arg,
                                rankMapping.lookupOrDefault(
                                    taskOp->getOperand(arg.getArgNumber())));

              for (auto &op : taskBlock) {
                if (mlir::isa<mlir::dhir::YieldOp>(op))
                  continue;

                Operation *clonedOp = ifbuilder.clone(op, rankMapping);
              }

              if (task->isGPU()) {
                // Process all writes - copy back from GPU to host. The body
                // may also write buffers that are not outputs (on one node).
                SmallVector<Value> copyBack(task->writes.begin(),
                                            task->writes.end());
                copyBack.append(task->capturedWrites);
                for (auto writeOp : copyBack) {
                  Value gpuBuffer = rankMapping.lookupOrNull(writeOp);
                  if (!gpuBuffer)
                    continue;

                  ifbuilder.create<gpu::MemcpyOp>(
                      loc, TypeRange{}, ValueRange{}, gpuBufferMap[gpuBuffer],
                      gpuBuffer);

                  ifbuilder.create<memref::CopyOp>(
                      loc, gpuBufferMap[gpuBuffer],
                      mapping.lookupOrNull(writeOp));
                }
              }

              for (auto [gpuBuffer, hostBuffer] : staging) {
                ifbuilder.create<gpu::DeallocOp>(loc, TypeRange{}, ValueRange{},
                                                 gpuBuffer);
                ifbuilder.create<memref::DeallocOp>(loc, hostBuffer);
              }

              ifbuilder.create<mlir::scf::YieldOp>(loc);
            });
      }

      rewriter.create<mpi::Barrier>(loc, retVal, comm->getResult(0));

      // Communication code
      auto tag = rewriter.create<mlir::arith::ConstantOp>(
          loc, rewriter.getI32Type(), rewriter.getI32IntegerAttr(0));

      for (auto task : level) {
        // Memory ops never communicate.
        if (task->isMemoryOp)
          continue;

        auto taskOp = dyn_cast<mlir::dhir::TaskOp>(task->op);
        auto nodeIdxOr = resolveNodeIndex(taskOp);
        if (failed(nodeIdxOr))
          return failure();
        int targetNodeIdx = *nodeIdxOr;

        llvm::ArrayRef outRanges = taskOp.getOutRanges();

        auto partAttr = taskOp->getAttrOfType<BoolAttr>("partitioned");
        bool isPartitioned = !partAttr || partAttr.getValue();

        // The region the task wrote of each of its outputs, in output order.
        // Every one is communicated, in this order on both sides, except
        // those linalg-to-dhir found nothing reads afterwards.
        ArrayRef<int64_t> deadOutputs;
        if (auto attr = taskOp->getAttrOfType<DenseI64ArrayAttr>("deadOutputs"))
          deadOutputs = attr.asArrayRef();
        SmallVector<Value> subBuffers;
        for (auto [index, write] : llvm::enumerate(task->writes)) {
          if (llvm::is_contained(deadOutputs, static_cast<int64_t>(index)))
            continue;
          // Get the base buffer from mapping (now subviews are in mapping!)
          Value buffer = mapping.lookupOrNull(write);

          if (!buffer)
            return taskOp.emitError("task output buffer not found in mapping");

          Value subBuffer;
          if (isPartitioned) {
            auto region = getTaskOutputRegion(rewriter, loc, buffer, outRanges);
            if (failed(region))
              return failure();
            subBuffer = *region;
          } else {
            subBuffer = buffer;
          }
          if (failed(checkContiguousForMPI(rewriter, loc, subBuffer)))
            return failure();
          subBuffers.push_back(subBuffer);
        }

        // gather non-root results onto node 0
        if (targetNodeIdx != 0 && !subBuffers.empty()) {
          Value rootNodeIndex = rewriter.create<arith::ConstantIndexOp>(loc, 0);
          Value rootRank = rewriter.create<memref::LoadOp>(
              loc, nodeToRankMap, ValueRange{rootNodeIndex});

          Value ownerNodeIndex =
              rewriter.create<arith::ConstantIndexOp>(loc, targetNodeIdx);
          Value ownerRank = rewriter.create<memref::LoadOp>(
              loc, nodeToRankMap, ValueRange{ownerNodeIndex});

          auto isRoot = rewriter.create<arith::CmpIOp>(
              loc, rewriter.getI1Type(), arith::CmpIPredicate::eq,
              rank.getResult(0), rootRank);
          auto isOwner = rewriter.create<arith::CmpIOp>(
              loc, rewriter.getI1Type(), arith::CmpIPredicate::eq,
              rank.getResult(0), ownerRank);

          auto ifOp = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{},
                                                       isRoot, true);
          OpBuilder thenBuilder =
              ifOp.getThenBodyBuilder(rewriter.getListener());
          OpBuilder elseBuilder =
              ifOp.getElseBodyBuilder(rewriter.getListener());

          for (Value subBuffer : subBuffers)
            thenBuilder.create<mlir::mpi::RecvOp>(loc, retVal, subBuffer,
                                                  tag.getResult(), ownerRank,
                                                  comm->getResult(0));

          auto sendIf = elseBuilder.create<mlir::scf::IfOp>(
              loc, mlir::TypeRange{}, isOwner, false);
          auto sendBuilder =
              sendIf.getThenBodyBuilder(elseBuilder.getListener());
          for (Value subBuffer : subBuffers)
            sendBuilder.create<mlir::mpi::SendOp>(loc, retVal, subBuffer,
                                                  tag.getResult(), rootRank,
                                                  comm->getResult(0));
        }

        // Broadcast
        auto needBroadcast = taskOp->getAttrOfType<BoolAttr>("needBroadcast");
        if (needBroadcast && needBroadcast.getValue())
          toBroadcast.append(subBuffers.begin(), subBuffers.end());
      }

      Value broadcastRootNodeIndex =
          rewriter.create<arith::ConstantIndexOp>(loc, 0);
      Value broadcastRootRank = rewriter.create<memref::LoadOp>(
          loc, nodeToRankMap, ValueRange{broadcastRootNodeIndex});

      if (failed(generateBroadcastCommunication(
              rewriter, loc, toBroadcast, rank.getResult(0), broadcastRootRank,
              comm->getResult(0), retVal, tag.getResult(),
              getNodes->getResult(1))))
        return failure();

      toBroadcast.clear();
    }

    // The task loop body's ops after its tasks run at the end of each
    // iteration, after the last level.
    auto cloneEpilogue = [&](Operation *start) {
      if (!start)
        return;
      for (Operation *o = start; o; o = o->getNextNode())
        if (!o->hasTrait<OpTrait::IsTerminator>())
          rewriter.clone(*o, mapping);
    };
    cloneEpilogue(dependencyGraph.loopEpilogueStart);

    // The schedule's ops after the task loop, then the final barrier and
    // return, go at the end of the function.
    rewriter.setInsertionPointToEnd(block);
    cloneEpilogue(dependencyGraph.scheduleEpilogueStart);
    rewriter.create<mpi::Barrier>(loc, retVal, comm->getResult(0));
    rewriter.create<func::ReturnOp>(loc);
    rewriter.eraseOp(op);

    return success();
  }
};

namespace mlir {
namespace dhir {
#define GEN_PASS_DECL_CONVERTDHIRTOMPIPASS
#define GEN_PASS_DEF_CONVERTDHIRTOMPIPASS
#include "dialect/Passes.h.inc"

struct ConvertDhirToMPIPass
    : public mlir::dhir::impl::ConvertDhirToMPIPassBase<ConvertDhirToMPIPass> {
  using ConvertDhirToMPIPassBase::ConvertDhirToMPIPassBase;

  void runOnOperation() override {
    mlir::MLIRContext *context = &getContext();

    ModuleOp module = getOperation();

    ConversionTarget target(getContext());
    ConversionTarget targetReplicateOp(getContext());
    ConversionTarget targetTaskOp(getContext());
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

    target.addIllegalOp<dhir::ScheduleOp>();

    targetReplicateOp.addLegalDialect<mlir::arith::ArithDialect>();
    targetReplicateOp.addLegalDialect<mlir::scf::SCFDialect>();

    targetReplicateOp.addLegalOp<mlir::dhir::TaskOp>();
    targetReplicateOp.addIllegalOp<dhir::ReplicateOp>();
    targetReplicateOp.addLegalOp<mlir::dhir::YieldOp>();
    targetReplicateOp.addLegalDialect<mlir::memref::MemRefDialect>();

    targetTaskOp.addLegalDialect<mlir::omp::OpenMPDialect>();
    // targetTaskOp.addIllegalDialect<mlir::scf::SCFDialect>();
    // targetTaskOp.addIllegalOp<mlir::scf::ForOp>();
    targetTaskOp.addLegalOp<mlir::omp::ParallelOp>();
    targetTaskOp.markOpRecursivelyLegal<mlir::omp::ParallelOp>();
    targetTaskOp.addLegalDialect<mlir::dhir::DhirDialect>();
    targetTaskOp.addLegalDialect<mlir::arith::ArithDialect>();

    // RewritePatternSet dhirpatterns(context);
    // dhirpatterns.add<ConvertReplicateOp>(context);

    // if (failed(applyPartialConversion(module, targetReplicateOp,
    // std::move(dhirpatterns))))
    // {
    //     signalPassFailure();
    // }

    // RewritePatternSet taskPattern(context);
    // taskPattern.add<ConvertTaskOp>(context);

    // if (failed(applyPartialConversion(module, targetTaskOp,
    // std::move(taskPattern))))
    // {
    //     signalPassFailure();
    // }

    // llvm::errs() << "After Converting Outermost ForLoop\n";
    // module->dump();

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

    // The task loop is rebuilt without iter_args (the dependence graph already
    // rejects a loop whose results are used), so loop-carried values would
    // be left referring to the erased loop.
    WalkResult carried = module.walk([](dhir::ScheduleOp schedule) {
      scf::ForOp taskLoop = findTaskLoop(schedule);
      if (!taskLoop || taskLoop.getNumRegionIterArgs() == 0)
        return WalkResult::advance();
      taskLoop.emitOpError()
          << "is the task loop of a dhir.schedule and carries values "
             "(iter_args), which convert-dhir-to-mpi does not support";
      return WalkResult::interrupt();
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

} // namespace dhir

} // namespace mlir
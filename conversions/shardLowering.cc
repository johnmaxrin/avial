#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "includes/dhirDialect.h"
#include "includes/dhirTypes.h"
#include "includes/clusterConfig.h"
#include "includes/workSplit.h"
#include "analysis/scheduleAlias.h"
#include "mlir/Dialect/MPI/IR/MPI.h"
#include "analysis/shardPartition.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "analysis/insoutAnalysis.h"
#include "analysis/broadcastAnalysis.h"
#include "analysis/syncHoisting.h"
#include "analysis/ownership.h"
#include "analysis/integerScatterAnalysis.h"
#include "runtimeMemoryGuards.h"
#include "reductionLowering.h"

#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>

namespace mlir {
namespace dhir {
// Number of privatized tiles into which a partialReduce scatter loop is
// partitioned. Set sufficiently high relative to typical core counts so that
// OpenMP work-sharing (scf.parallel -> omp.wsloop) maintains high thread
// utilization. Tile t executes the cyclic iteration class i == t (mod T),
// providing a disjoint, exhaustive, and load-balanced partition even across
// triangular iteration spaces. The auxiliary privatized buffer size is
// [T][bins] i64 and the serial reduction phase incurs O(T * bins) overhead,
// which is negligible relative to the overall accumulation work.
inline int64_t localHistogramTileFactor() { return 256; }
} // namespace dhir
} // namespace mlir

using namespace mlir;

// ============================================================================
// Thread-level histogram privatization (dhir-opt --local-histogram)
//
// PartialReduce operations targeting histograms involve data-dependent scatter
// updates (hist[bin]++). Shard loops remain serial by default to prevent data
// races on shared histogram bins across concurrent threads. When
// --local-histogram is enabled, each eligible scatter loop is partitioned into
// T privatized tiles: tile t executes the cyclic iteration partition { i : i ==
// t (mod T) } and accumulates into row t of an allocated [T][bins] private
// buffer, ensuring disjoint access across tiles.
//
// The tiled computation is emitted as an scf.parallel over the T tiles (lowered
// via standard pipeline passes to omp.parallel / omp.wsloop), followed by a
// serial reduction summing the T rows back into the shard histogram, which then
// feeds the unchanged MPI partialReduce reduction.
//
// Correctness guarantees:
//   * Partition Disjointness: Cyclic partitioning of unit-step loops forms an
//     exact and disjoint partition of the iteration domain; each iteration is
//     executed exactly once.
//   * Commutativity and Associativity: Updates are restricted to integer
//   addition,
//     ensuring the reduction across tiles is order-independent and bit-exact
//     regardless of thread scheduling (floating-point scatter reductions are
//     rejected).
//   * Intra-iteration Evaluation Integrity: Computation within each iteration
//     (e.g., dot product and bin search) remains contiguous and unmodified
//     within its tile, preserving original evaluation order.
// ============================================================================

// Redirects all memref load and store operations referencing `hist` within
// `body` to row `tile` of the privatized buffer `histPriv`, prepending `tile`
// to the index coordinates.
static void redirectHistToPrivateRow(mlir::PatternRewriter &rewriter,
                                     mlir::Block *body, mlir::Value hist,
                                     mlir::Value histPriv, mlir::Value tile) {
  llvm::SmallVector<mlir::memref::LoadOp> loads;
  llvm::SmallVector<mlir::memref::StoreOp> stores;
  body->walk([&](mlir::Operation *nop) {
    if (auto ld = mlir::dyn_cast<mlir::memref::LoadOp>(nop)) {
      if (ld.getMemRef() == hist)
        loads.push_back(ld);
    } else if (auto st = mlir::dyn_cast<mlir::memref::StoreOp>(nop)) {
      if (st.getMemRef() == hist)
        stores.push_back(st);
    }
  });
  for (auto ld : loads) {
    rewriter.setInsertionPoint(ld);
    llvm::SmallVector<mlir::Value> idx;
    idx.push_back(tile);
    idx.append(ld.getIndices().begin(), ld.getIndices().end());
    auto nl = rewriter.create<mlir::memref::LoadOp>(ld.getLoc(), histPriv, idx);
    rewriter.replaceOp(ld, nl.getResult());
  }
  for (auto st : stores) {
    rewriter.setInsertionPoint(st);
    llvm::SmallVector<mlir::Value> idx;
    idx.push_back(tile);
    idx.append(st.getIndices().begin(), st.getIndices().end());
    rewriter.create<mlir::memref::StoreOp>(st.getLoc(), st.getValueToStore(),
                                           histPriv, idx);
    rewriter.eraseOp(st);
  }
}

// Privatizes each independent reduction target with its own identity and
// combiner.
static void tileHistogramScatterLoop(
    mlir::PatternRewriter &rewriter, mlir::scf::ForOp loop,
    llvm::ArrayRef<mlir::dhir::IntegerReductionTarget> reductions) {
  auto loc = loop.getLoc();
  rewriter.setInsertionPoint(loop);
  SmallVector<Value> privateBuffers;
  int64_t tiles = mlir::dhir::localHistogramTileFactor();
  for (const auto &target : reductions) {
    auto type = cast<MemRefType>(target.buffer.getType());
    SmallVector<int64_t> shape{tiles};
    shape.append(type.getShape().begin(), type.getShape().end());
    SmallVector<Value> dynamic;
    for (int64_t dim = 0; dim < type.getRank(); ++dim)
      if (type.isDynamicDim(dim))
        dynamic.push_back(
            rewriter.create<memref::DimOp>(loc, target.buffer, dim));
    Value buffer = rewriter.create<memref::AllocOp>(
        loc, MemRefType::get(shape, type.getElementType()), dynamic);
    buffer.getDefiningOp()->setAttr("dhir.local_histogram_private",
                                    rewriter.getUnitAttr());
    mlir::dhir::fillReductionIdentity(rewriter, loc, buffer, target.kind);
    privateBuffers.push_back(buffer);
  }
  Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
  Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
  Value count = rewriter.create<arith::ConstantIndexOp>(loc, tiles);
  auto parallel = rewriter.create<scf::ParallelOp>(
      loc, ValueRange{zero}, ValueRange{count}, ValueRange{one}, ValueRange{});
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(parallel.getBody());
    Value tile = parallel.getInductionVars()[0];
    Value start =
        rewriter.create<arith::AddIOp>(loc, loop.getLowerBound(), tile);
    auto inner =
        rewriter.create<scf::ForOp>(loc, start, loop.getUpperBound(), count);
    rewriter.setInsertionPointToStart(inner.getBody());
    IRMapping mapping;
    mapping.map(loop.getInductionVar(), inner.getInductionVar());
    for (auto &op : loop.getBody()->without_terminator())
      rewriter.clone(op, mapping);
    for (auto [target, buffer] : llvm::zip(reductions, privateBuffers))
      redirectHistToPrivateRow(rewriter, inner.getBody(), target.buffer, buffer,
                               tile);
  }
  auto merge = rewriter.create<scf::ForOp>(loc, zero, count, one);
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(merge.getBody());
    for (auto [target, buffer] : llvm::zip(reductions, privateBuffers))
      mlir::dhir::combineReductionBuffers(rewriter, loc, target.buffer, buffer,
                                          target.kind,
                                          ValueRange{merge.getInductionVar()});
  }
  for (Value buffer : privateBuffers)
    rewriter.create<memref::DeallocOp>(loc, buffer);
  rewriter.eraseOp(loop);
}

// Tiles immediate scf.for loops with consistent exact integer reductions;
// descends otherwise.
static void parallelizeLocalHistogramScatters(
    mlir::PatternRewriter &rewriter, mlir::Block *block,
    const llvm::SmallPtrSetImpl<mlir::Value> &histBufs) {
  llvm::SmallVector<mlir::scf::ForOp> loops;
  for (auto f : block->getOps<mlir::scf::ForOp>())
    loops.push_back(f);
  for (auto loop : loops) {
    auto plan = mlir::dhir::analyzeIntegerScatter(loop, histBufs);
    if (!plan.proof.isProven()) {
      parallelizeLocalHistogramScatters(rewriter, loop.getBody(), histBufs);
      continue;
    }
    // Guard ordinary outputs for layout injectivity and alias separation.
    llvm::SetVector<mlir::Value> guarded(plan.ordinaryWrites.begin(),
                                         plan.ordinaryWrites.end());
    for (auto [a, b] : plan.runtimeDisjoint) {
      guarded.insert(a);
      guarded.insert(b);
    }
    if (!llvm::all_of(guarded, mlir::dhir::RuntimeMemoryGuards::supports)) {
      parallelizeLocalHistogramScatters(rewriter, loop.getBody(), histBufs);
      continue;
    }
    auto task = loop->getParentOfType<mlir::dhir::TaskOp>();
    auto target =
        task ? mlir::dyn_cast<mlir::TargetDeviceSpecAttr>(task.getTarget())
             : mlir::TargetDeviceSpecAttr();
    auto gpuCount = target ? mlir::dyn_cast_or_null<mlir::IntegerAttr>(
                                 getDeviceAttribute(target, "gpu_count"))
                           : mlir::IntegerAttr();
    if (!gpuCount || gpuCount.getInt() != 0) {
      parallelizeLocalHistogramScatters(rewriter, loop.getBody(), histBufs);
      continue; // Runtime pointer-range guard is CPU-only.
    }
    rewriter.setInsertionPoint(loop);
    mlir::dhir::RuntimeMemoryGuards guard(rewriter, loop.getLoc());
    llvm::DenseMap<mlir::Value, std::pair<mlir::Value, mlir::Value>> spans;
    for (mlir::Value value : guarded)
      spans[value] = guard.span(value);
    for (auto [a, b] : plan.runtimeDisjoint)
      guard.disjoint(spans[a], spans[b]);
    // Guard against wrap when cyclic tiling adds at most T.
    guard.require(guard.cmp(mlir::arith::CmpIPredicate::sge,
                            guard.i64(loop.getLowerBound()), guard.zero));
    auto maximum = rewriter.create<mlir::arith::ConstantIntOp>(
        loop.getLoc(), INT64_MAX - mlir::dhir::localHistogramTileFactor(), 64);
    guard.require(guard.cmp(mlir::arith::CmpIPredicate::sle,
                            guard.i64(loop.getLowerBound()), maximum));
    guard.require(guard.cmp(mlir::arith::CmpIPredicate::sle,
                            guard.i64(loop.getUpperBound()), maximum));
    auto branch =
        rewriter.create<mlir::scf::IfOp>(loop.getLoc(), guard.valid, true);
    branch->setAttr("dhir.local_histogram_guard", rewriter.getUnitAttr());
    rewriter.setInsertionPointToStart(branch.elseBlock());
    rewriter.clone(*loop);
    rewriter.setInsertionPointToStart(branch.thenBlock());
    auto parallel = mlir::cast<mlir::scf::ForOp>(rewriter.clone(*loop));
    tileHistogramScatterLoop(rewriter, parallel, plan.reductions);
    rewriter.eraseOp(loop);
  }
}

namespace {
struct LowerShard : public OpConversionPattern<mlir::dhir::ReplicateOp> {
  const llvm::DenseSet<Operation *> &broadcast;
  bool histogram, profitability, print;
  LowerShard(MLIRContext *ctx, const llvm::DenseSet<Operation *> &broadcast,
             bool h, bool p, bool d)
      : OpConversionPattern(ctx, 2), broadcast(broadcast), histogram(h),
        profitability(p), print(d) {}

  LogicalResult
  matchAndRewrite(mlir::dhir::ReplicateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    if (!op->hasAttr("dhir.cpu_shard"))
      return failure();
    auto devices = getTargetDevices(op);
    if (failed(devices))
      return failure();
    auto &deviceVec = *devices;
    int64_t constupperBound = 0;
    int64_t constlowerBound = 0;
    // Set when the partitioning loop's trip count is only known at run
    // time (e.g. the bound is an index_cast of a kernel argument).  The
    // shard ranges are then materialised as SSA index values and flow
    // through the task op, so distribution still happens across devices -
    // it is simply decided at run time instead of at compile time.
    bool dynamicBounds = false;
    mlir::Value dynLowerVal;
    mlir::Value dynUpperVal;
    mlir::scf::ForOp outerScfFor = nullptr;
    mlir::affine::AffineForOp outerAffineFor = nullptr;
    bool foundOuterLoop = false;

    for (auto &innerOp : op.getBody().front().getOperations()) {
      if (mlir::isa<mlir::scf::ForOp>(innerOp)) {
        if (foundOuterLoop) {
          llvm::errs() << "Error: Replicate body has multiple top-level loops; "
                          "cannot choose a single partitioning loop\n";
          return failure();
        }
        outerScfFor = mlir::dyn_cast<mlir::scf::ForOp>(innerOp);
        foundOuterLoop = true;

        auto constUB = mlir::getConstantIntValue(outerScfFor.getUpperBound());
        auto constLB = mlir::getConstantIntValue(outerScfFor.getLowerBound());

        if (constUB && constLB) {
          constupperBound = *constUB;
          constlowerBound = *constLB;
        } else {
          // Runtime trip count.  Keep both bounds as SSA values and
          // let the partitioning below be computed at run time; a
          // constant side is still a legal SSA operand.
          dynamicBounds = true;
          dynLowerVal = outerScfFor.getLowerBound();
          dynUpperVal = outerScfFor.getUpperBound();
        }

        if (mlir::getConstantIntValue(outerScfFor.getStep()) !=
            std::optional<int64_t>(1)) {
          llvm::errs()
              << "Error: Only unit-step scf.for loops can be partitioned\n";
          return failure();
        }

        if (!outerScfFor.getInitArgs().empty()) {
          llvm::errs()
              << "Error: scf.for loops with iter_args cannot be partitioned\n";
          return failure();
        }
      } else if (mlir::isa<mlir::affine::AffineForOp>(innerOp)) {
        if (foundOuterLoop) {
          llvm::errs() << "Error: Replicate body has multiple top-level loops; "
                          "cannot choose a single partitioning loop\n";
          return failure();
        }
        outerAffineFor = mlir::dyn_cast<mlir::affine::AffineForOp>(innerOp);
        foundOuterLoop = true;

        AffineMap ubMap = outerAffineFor.getUpperBoundMap();
        AffineMap lbMap = outerAffineFor.getLowerBoundMap();

        if (ubMap.getNumResults() == 1 && ubMap.getNumSymbols() == 0 &&
            ubMap.getNumDims() == 0) {
          if (auto constExpr =
                  mlir::dyn_cast<AffineConstantExpr>(ubMap.getResult(0)))
            constupperBound = constExpr.getValue();
          else {
            llvm::errs() << "Error: affine.for upper bound must be constant\n";
            return failure();
          }
        } else {
          llvm::errs() << "Error: affine.for upper bound must be constant\n";
          return failure();
        }

        if (lbMap.getNumResults() == 1 && lbMap.getNumSymbols() == 0 &&
            lbMap.getNumDims() == 0) {
          if (auto constExpr =
                  mlir::dyn_cast<AffineConstantExpr>(lbMap.getResult(0)))
            constlowerBound = constExpr.getValue();
          else {
            llvm::errs() << "Error: affine.for lower bound must be constant\n";
            return failure();
          }
        } else {
          llvm::errs() << "Error: affine.for lower bound must be constant\n";
          return failure();
        }

        if (outerAffineFor.getStepAsInt() != 1) {
          llvm::errs()
              << "Error: Only unit-step affine.for loops can be partitioned\n";
          return failure();
        }

        if (outerAffineFor.getNumRegionIterArgs() != 0) {
          llvm::errs() << "Error: affine.for loops with iter_args cannot be "
                          "partitioned\n";
          return failure();
        }
      }
    }

    if (!foundOuterLoop) {
      llvm::errs() << "Error: Replicate body does not contain a supported "
                      "top-level loop\n";
      return failure();
    }

    int64_t ub = constupperBound;
    int64_t lb = constlowerBound;
    int64_t num_devices = deviceVec.size();
    if (num_devices == 0) {
      llvm::errs() << "Error: No target devices are configured\n";
      return failure();
    }
    if (!dynamicBounds && ub <= lb) {
      rewriter.eraseOp(op);
      return success();
    }
    if (!dynamicBounds && lb < 0)
      return op.emitError("negative CPU shard origin");
    llvm::SmallVector<mlir::dhir::ArrayPartitioningInfo>
        arrayPartitionInfoInVec;
    llvm::SmallVector<mlir::dhir::ArrayPartitioningInfo>
        arrayPartitionInfoOutVec;

    // weight = 1/cost for each node, cost cannot be 0
    std::vector<double> weights;
    double weight_sum = 0.0;

    for (int i = 0; i < num_devices; i++) {
      double cost = 1.0;
      if (auto costAttr = mlir::dyn_cast<mlir::FloatAttr>(
              getDeviceAttribute(deviceVec[i], "cost"))) {
        cost = costAttr.getValue().convertToDouble();
      }

      if (!std::isfinite(cost) || cost <= 0.0) {
        llvm::errs() << "Error: device cost must be finite and > 0\n";
        return failure();
      }

      double weight = 1.0 / cost;
      weights.push_back(weight);
      weight_sum += weight;
    }

    if (!std::isfinite(weight_sum) || weight_sum <= 0.0) {
      llvm::errs()
          << "Error: device costs produce an invalid shard weighting\n";
      return failure();
    }

    std::vector<int64_t> chunk_sizes;
    // Fixed-point cumulative shard boundaries for the runtime-trip-count
    // path.  They are compile-time constants derived from the device costs,
    // so every rank derives the identical partition while the trip count
    // itself remains a runtime value.  Shard i covers
    //   [ lb + (total * num[i]) / S, lb + (total * num[i+1]) / S )
    // with S = kPartitionScale, which is contiguous, monotone and covers
    // the whole iteration space exactly (num[num_devices] == S).
    std::vector<int64_t> fractionNumerators;
    constexpr int64_t kPartitionShift = 20;
    constexpr int64_t kPartitionScale = int64_t(1) << kPartitionShift;

    if (dynamicBounds) {
      fractionNumerators.reserve(num_devices + 1);
      fractionNumerators.push_back(0);
      double cumulative = 0.0;
      for (int i = 0; i < num_devices; i++) {
        cumulative += weights[i] / weight_sum;
        int64_t numerator = static_cast<int64_t>(
            std::llround(cumulative * static_cast<double>(kPartitionScale)));
        numerator = std::max<int64_t>(numerator, fractionNumerators.back());
        numerator = std::min<int64_t>(numerator, kPartitionScale);
        fractionNumerators.push_back(numerator);
      }
      // Land the final boundary exactly on the total so the union of all
      // shards is the entire iteration space.
      fractionNumerators[num_devices] = kPartitionScale;
    } else {

      auto shares = computeCostBasedChunks(op, deviceVec, lb, ub);
      if (failed(shares))
        return failure();
      // Unlike direct rows, runtime collects one count from every node,
      // including zero-work owners skipped by computeCostBasedChunks.
      chunk_sizes.resize(num_devices);
      for (auto &share : *shares)
        chunk_sizes[share.deviceIndex] = share.end - share.start;
    }
    llvm::SmallVector<mlir::Value> insVec(op.getReads().begin(),
                                          op.getReads().end());
    llvm::SmallVector<mlir::Value> outsVec(op.getWrites().begin(),
                                           op.getWrites().end());

    bool isStencil = false;
    if (auto stencilAttr = op->getAttrOfType<StringAttr>("pattern")) {
      if (stencilAttr.getValue() == "stencil")
        isStencil = true;
    }

    // Use whichever loop op we found as the root for array partition analysis
    mlir::Operation *outerForOp = outerScfFor ? outerScfFor.getOperation()
                                  : outerAffineFor
                                      ? outerAffineFor.getOperation()
                                      : nullptr;

    if (outerForOp) {
      for (Value memref : insVec) {
        mlir::dhir::ArrayPartitioningAnalysis analysis(
            outerForOp, (outerScfFor ? outerScfFor.getInductionVar()
                                     : outerAffineFor.getInductionVar()));
        arrayPartitionInfoInVec.push_back(analysis.analyzeArray(memref));
      }

      for (Value memref : outsVec) {
        mlir::dhir::ArrayPartitioningAnalysis analysis(
            outerForOp, (outerScfFor ? outerScfFor.getInductionVar()
                                     : outerAffineFor.getInductionVar()));
        arrayPartitionInfoOutVec.push_back(analysis.analyzeArray(memref));
      }
    } else {
      llvm::errs() << "Warning: No for loop found in schedule body\n";
    }

    int64_t stencilPartitionDim = -1;
    int64_t stencilHaloLeft = 0;
    int64_t stencilHaloRight = 0;
    auto collectHalo = [&](const auto &info) {
      if (info.haloLeft == 0 && info.haloRight == 0)
        return;
      if (stencilPartitionDim < 0)
        stencilPartitionDim = info.partitionDimension;
      else if (stencilPartitionDim != info.partitionDimension)
        stencilPartitionDim = -2;
      stencilHaloLeft = std::max<int64_t>(stencilHaloLeft, info.haloLeft);
      stencilHaloRight = std::max<int64_t>(stencilHaloRight, info.haloRight);
    };
    for (const auto &info : arrayPartitionInfoInVec)
      collectHalo(info);
    for (const auto &info : arrayPartitionInfoOutVec)
      collectHalo(info);
    if (isStencil && stencilPartitionDim == -2) {
      op.emitError("stencil operands require halos on inconsistent dimensions");
      return failure();
    }

    Value partitionedIV = outerScfFor ? outerScfFor.getInductionVar()
                                      : outerAffineFor.getInductionVar();

    // MPIToLLVM can transfer both contiguous slabs and strided views through
    // a derived datatype. Keep the structural checks here: the partitioner
    // supports ranked memrefs up to rank three and cannot form a useful
    // subview through a statically empty dimension.
    auto supportsPartitionTransfer = [](MemRefType type) {
      if (type.getRank() < 1 || type.getRank() > 3)
        return false;
      for (int64_t dim = 0; dim < type.getRank(); ++dim)
        if (type.isDynamicDim(dim))
          continue;
        else if (type.getDimSize(dim) == 0)
          return false;
      return true;
    };

    // Only a unit ramp on one common axis denotes the transferred
    // slab. Non-ramp stores must pass the exact reduction proof.
    llvm::SmallVector<bool> partialReduceOut(outsVec.size(), false);
    llvm::SmallVector<std::optional<mlir::dhir::IntegerReductionKind>>
        reductionKinds(outsVec.size());
    bool hasPartialReduceOutput = false;

    for (size_t outIdx = 0; outIdx < outsVec.size(); ++outIdx) {
      Value out = outsVec[outIdx];
      auto type = dyn_cast<MemRefType>(out.getType());
      if (!type || !supportsPartitionTransfer(type)) {
        op.emitError(
            "output cannot be represented as a supported partition view");
        return failure();
      }

      bool sawStore = false;
      bool unsupportedStore = false;
      std::optional<int> writeAxis;

      auto walkRes = outerForOp->walk([&](Operation *nestedOp) -> WalkResult {
        Value storedMemref;
        if (auto store = dyn_cast<mlir::affine::AffineStoreOp>(nestedOp))
          storedMemref = store.getMemRef();
        else if (auto store = dyn_cast<mlir::memref::StoreOp>(nestedOp))
          storedMemref = store.getMemRef();
        else
          return WalkResult::advance();

        if (storedMemref != out)
          return WalkResult::advance();
        sawStore = true;

        mlir::dhir::ArrayPartitioningAnalysis access(outerForOp, partitionedIV);
        auto addr =
            access.getUnitStrideDimensionAndOffset(nestedOp, partitionedIV);
        if (!addr || addr->second != 0 ||
            (writeAxis && *writeAxis != addr->first))
          unsupportedStore = true;
        else
          writeAxis = addr->first;
        return WalkResult::advance();
      });
      if (walkRes.wasInterrupted())
        return failure();

      if (!sawStore) {
        op.emitError("replicate output is never stored to");
        return failure();
      }
      if (!unsupportedStore && writeAxis)
        arrayPartitionInfoOutVec[outIdx].partitionDimension = *writeAxis;
      // A store that does not advance with the partitioned IV makes the
      // whole output a reduction target.
      if (unsupportedStore) {
        partialReduceOut[outIdx] = true;
        hasPartialReduceOutput = true;
        // Keep legacy SUM for existing outputs; require uniform descriptors for
        // new algebras.
        bool allMatched = true, newKind = false;
        std::optional<mlir::dhir::IntegerReductionKind> kind;
        mlir::AliasAnalysis aliases(op->getParentOp());
        outerForOp->walk([&](memref::StoreOp store) {
          if (store.getMemRef() != out)
            return;
          auto update = mlir::dhir::matchIntegerReduction(store, &aliases);
          if (!update) {
            allMatched = false;
            return;
          }
          newKind |= update->kind != mlir::dhir::IntegerReductionKind::Add;
          if (kind && *kind != update->kind)
            allMatched = false;
          kind = update->kind;
        });
        if (newKind && !allMatched) {
          op.emitError(
              "reduction output mixes unsupported or different combiners");
          return failure();
        }
        if (newKind && !type.getLayout().isIdentity()) {
          op.emitError(
              "new integer reductions require an identity output layout");
          return failure();
        }
        if (!allMatched || !kind || !type.getLayout().isIdentity()) {
          // An unproven scatter or floating fold must keep its original order.
          rewriter.setInsertionPoint(op);
          for (auto &child : op.getRegion().front().without_terminator())
            rewriter.clone(child);
          rewriter.eraseOp(op);
          return success();
        }
        reductionKinds[outIdx] = kind;
      }
    }

    if (hasPartialReduceOutput) {
      llvm::SmallPtrSet<Value, 4> targets;
      for (auto [i, out] : llvm::enumerate(outsVec))
        if (partialReduceOut[i])
          targets.insert(out);
      if (!outerScfFor ||
          !mlir::dhir::analyzeIntegerScatter(outerScfFor, targets)
               .proof.isProven())
        return op.emitError("unverified integer scatter");
    }

    // ============================================================
    // PARTITION SELECTION: Evaluate distribution profitability
    //
    // Evaluates whether the replicate region should be distributed or
    // executed redundantly across all ranks. This evaluation occurs prior
    // to the materialization of sharding artifacts (subviews, private
    // reduction buffers, task operations, or index partitioning).
    // Declining distribution at this stage retains the original replicated
    // loop structure in-place, ensuring full outputs are computed locally
    // on every rank without incurring communication overhead or risking
    // partial-buffer read hazards.
    //
    // The selection logic resides in analysis/ownership.h. It is driven by
    // structural IR properties, preserves dependence legality, and is
    // enabled via --profitability-fallback (disabled by default).
    // ============================================================
    {
      mlir::dhir::DistributionDecision decision =
          mlir::dhir::decideDistribution(op, outsVec, partialReduceOut,
                                         isStencil, profitability);
      mlir::dhir::logDistributionDecision(op, decision, num_devices, print);
      if (!decision.distribute) {
        // Inline the region's body at the ReplicateOp location so that
        // all ranks compute the complete output locally. Since the region
        // has no block arguments and references enclosing values directly,
        // an identity clone preserves correct semantics.
        PatternRewriter::InsertionGuard declineGuard(rewriter);
        rewriter.setInsertionPoint(op);
        IRMapping identity;
        for (auto &innerOp : op.getRegion().front().without_terminator()) {
          Operation *cloned = rewriter.clone(innerOp, identity);

          // Preserve shared-memory parallelism when MPI distribution
          // is declined. Because the outer loop was already verified to
          // have independent iterations during ReplicateOp construction,
          // it can be safely transformed into an scf.parallel over the
          // full iteration domain. Subsequent lowering passes
          // (convert-scf-to-openmp) will convert this into an omp.wsloop,
          // mirroring the thread-level parallelism of the distributed path.
          //
          // Loops updating scatter/reduction outputs with data-dependent
          // indices must remain sequential to avoid race conditions.
          // Although decideDistribution already excludes partialReduce
          // regions, this check is retained for defensive consistency.
          auto clonedFor = mlir::dyn_cast<mlir::scf::ForOp>(cloned);
          if (!clonedFor || hasPartialReduceOutput ||
              !clonedFor.getInitArgs().empty())
            continue;

          IRMapping bodyMap;
          auto parallelOp = rewriter.create<scf::ParallelOp>(
              clonedFor.getLoc(), ValueRange{clonedFor.getLowerBound()},
              ValueRange{clonedFor.getUpperBound()},
              ValueRange{clonedFor.getStep()}, ValueRange{});
          {
            PatternRewriter::InsertionGuard bodyGuard(rewriter);
            rewriter.setInsertionPointToStart(parallelOp.getBody());
            bodyMap.map(clonedFor.getInductionVar(),
                        parallelOp.getInductionVars()[0]);
            for (auto &bodyOp : clonedFor.getBody()->without_terminator())
              rewriter.clone(bodyOp, bodyMap);
          }
          rewriter.eraseOp(clonedFor);
        }
        rewriter.eraseOp(op);
        return success();
      }
    }

    // Decide which whole operands need an explicit shard-start rebase when
    // another operand is represented by a row subview. The old implementation
    // demoted every operand if one access was whole; that was correct only for
    // the narrowest case and unnecessarily removed legal slices.
    llvm::SmallVector<Value> unslicedIVMemrefs;
    bool forceAbsoluteBounds = false;
    // A partial-reduce output is written with global indices into a private
    // buffer, so its shard must iterate the absolute range: slicing any
    // other operand would put the body in shard-local coordinates.
    if (hasPartialReduceOutput)
      forceAbsoluteBounds = true;
    mlir::dhir::ArrayPartitioningAnalysis *partitionAnalysis = nullptr;
    std::optional<mlir::dhir::ArrayPartitioningAnalysis> analysisStorage;

    auto isReplicateOperand = [&](Value memref) {
      return llvm::is_contained(insVec, memref) ||
             llvm::is_contained(outsVec, memref);
    };
    auto isSlicedOperand = [&](Value memref) {
      for (size_t i = 0; i < insVec.size(); ++i)
        if (insVec[i] == memref &&
            arrayPartitionInfoInVec[i].strategy !=
                mlir::dhir::ArrayPartitioningInfo::NO_PARTITION &&
            arrayPartitionInfoInVec[i].haloLeft == 0 &&
            arrayPartitionInfoInVec[i].haloRight == 0)
          return true;
      for (size_t i = 0; i < outsVec.size(); ++i)
        if (outsVec[i] == memref &&
            arrayPartitionInfoOutVec[i].strategy !=
                mlir::dhir::ArrayPartitioningInfo::NO_PARTITION)
          return true;
      return false;
    };

    if (partitionedIV) {
      analysisStorage.emplace(outerForOp, partitionedIV);
      partitionAnalysis = &*analysisStorage;

      std::function<bool(Value, llvm::SmallVectorImpl<Value> &)> supportedIVUse;
      supportedIVUse = [&](Value value,
                           llvm::SmallVectorImpl<Value> &seen) -> bool {
        if (llvm::is_contained(seen, value))
          return true;
        seen.push_back(value);
        for (Operation *user : value.getUsers()) {
          if (user == outerForOp)
            continue;

          if (auto load = dyn_cast<mlir::affine::AffineLoadOp>(user)) {
            if (llvm::is_contained(load.getMapOperands(), value) &&
                partitionAnalysis->getUnitStrideDimensionAndOffset(user, value))
              continue;
            return false;
          }
          if (auto store = dyn_cast<mlir::affine::AffineStoreOp>(user)) {
            if (llvm::is_contained(store.getMapOperands(), value) &&
                partitionAnalysis->getUnitStrideDimensionAndOffset(user, value))
              continue;
            return false;
          }
          if (auto load = dyn_cast<mlir::memref::LoadOp>(user)) {
            if (llvm::is_contained(load.getIndices(), value) &&
                partitionAnalysis->getUnitStrideDimensionAndOffset(user, value))
              continue;
            return false;
          }
          if (auto store = dyn_cast<mlir::memref::StoreOp>(user)) {
            if (llvm::is_contained(store.getIndices(), value) &&
                partitionAnalysis->getUnitStrideDimensionAndOffset(user, value))
              continue;
            return false;
          }

          if (auto add = dyn_cast<mlir::arith::AddIOp>(user)) {
            int64_t offset = 0;
            if (partitionAnalysis->getConstantOffsetFromIV(
                    add.getResult(), partitionedIV, offset)) {
              if (supportedIVUse(add.getResult(), seen))
                continue;
            }
            return false;
          }
          if (auto sub = dyn_cast<mlir::arith::SubIOp>(user)) {
            int64_t offset = 0;
            if (partitionAnalysis->getConstantOffsetFromIV(
                    sub.getResult(), partitionedIV, offset)) {
              if (supportedIVUse(sub.getResult(), seen))
                continue;
            }
            return false;
          }
          return false;
        }
        return true;
      };

      llvm::SmallVector<Value> seen;
      if (!supportedIVUse(partitionedIV, seen)) {
        forceAbsoluteBounds = true;
      }

      auto collectUnsliced = [&](Value memref, bool sliced) {
        if (!isReplicateOperand(memref) || sliced ||
            llvm::is_contained(unslicedIVMemrefs, memref))
          return;
        bool usesIV = false;
        op.getBody().front().walk([&](Operation *nestedOp) {
          if (auto load = dyn_cast<mlir::affine::AffineLoadOp>(nestedOp))
            usesIV |= load.getMemRef() == memref &&
                      partitionAnalysis->getDimensionForIV(nestedOp,
                                                           partitionedIV) >= 0;
          else if (auto store = dyn_cast<mlir::affine::AffineStoreOp>(nestedOp))
            usesIV |= store.getMemRef() == memref &&
                      partitionAnalysis->getDimensionForIV(nestedOp,
                                                           partitionedIV) >= 0;
          else if (auto load = dyn_cast<mlir::memref::LoadOp>(nestedOp))
            usesIV |= load.getMemRef() == memref &&
                      partitionAnalysis->getDimensionForIV(nestedOp,
                                                           partitionedIV) >= 0;
          else if (auto store = dyn_cast<mlir::memref::StoreOp>(nestedOp))
            usesIV |= store.getMemRef() == memref &&
                      partitionAnalysis->getDimensionForIV(nestedOp,
                                                           partitionedIV) >= 0;
        });
        if (usesIV)
          unslicedIVMemrefs.push_back(memref);
      };

      for (size_t i = 0; i < insVec.size(); ++i)
        collectUnsliced(insVec[i], isSlicedOperand(insVec[i]));
      for (size_t i = 0; i < outsVec.size(); ++i)
        collectUnsliced(outsVec[i], isSlicedOperand(outsVec[i]));
    }

    if (forceAbsoluteBounds) {
      for (auto &info : arrayPartitionInfoInVec) {
        info.strategy = mlir::dhir::ArrayPartitioningInfo::NO_PARTITION;
        info.partitionReason =
            "partitioned IV escapes supported memory-index forms";
      }
      for (auto &info : arrayPartitionInfoOutVec) {
        info.strategy = mlir::dhir::ArrayPartitioningInfo::NO_PARTITION;
        info.partitionReason =
            "partitioned IV escapes supported memory-index forms";
      }
      unslicedIVMemrefs.clear();
    }

    llvm::SmallVector<mlir::Value> subViewIns;
    llvm::SmallVector<mlir::Value> subViewOuts;

    // Runtime-trip-count plumbing: total = ub - lb, and a boundary helper
    // that returns lb + (total * numerator) / S as an index value.  All of
    // this is emitted once per replicate and dominates every shard task, so
    // each device still receives its own distinct slice - the partition is
    // simply materialised at run time.
    // Loop bounds are frequently defined *inside* the replicate region
    // (the constant 0, or an affine combination of kernel arguments).  Any
    // value created in the parent scope must not reference region-local
    // values, otherwise the shard would use a value that dies with the
    // region.  Re-materialise such bound expressions in the parent scope.
    std::function<Value(Value)> materializeOutsideRegion =
        [&](Value value) -> Value {
      if (!value)
        return Value();
      Operation *def = value.getDefiningOp();
      if (!def)
        return value; // block argument, already outer
      if (!op->isAncestor(def))
        return value; // already defined outside the region
      if (!mlir::isMemoryEffectFree(def))
        return Value(); // side-effecting/region-local: cannot hoist

      llvm::SmallVector<Value, 4> newOperands;
      for (Value operand : def->getOperands()) {
        Value mapped = materializeOutsideRegion(operand);
        if (!mapped)
          return Value();
        newOperands.push_back(mapped);
      }

      OpBuilder::InsertionGuard hoistGuard(rewriter);
      rewriter.setInsertionPoint(op);
      IRMapping hoistMapping;
      for (auto [original, replacement] :
           llvm::zip(def->getOperands(), newOperands))
        hoistMapping.map(original, replacement);
      Operation *cloned = rewriter.clone(*def, hoistMapping);
      return cloned->getResult(0);
    };

    Value dynTotalVal;
    if (dynamicBounds) {
      OpBuilder::InsertionGuard dynGuard(rewriter);
      rewriter.setInsertionPoint(op);
      Value lowerOutside = materializeOutsideRegion(dynLowerVal);
      Value upperOutside = materializeOutsideRegion(dynUpperVal);
      if (!lowerOutside || !upperOutside) {
        op.emitError("partitioning loop bounds cannot be materialised "
                     "outside the replicate region");
        return failure();
      }
      dynLowerVal = lowerOutside;
      dynUpperVal = upperOutside;
      Value rawTotal =
          rewriter.create<arith::SubIOp>(op.getLoc(), dynUpperVal, dynLowerVal);
      // A runtime upper bound may legitimately be below the lower bound
      // (empty iteration space).  The boundary helper scales by a fixed
      // point fraction and logical-shifts right, so a negative total
      // would wrap into an enormous offset.  Clamp to zero instead: an
      // empty space then yields empty shards rather than wild subviews.
      Value zeroTotal = rewriter.create<arith::ConstantIndexOp>(op.getLoc(), 0);
      dynTotalVal =
          rewriter.create<arith::MaxSIOp>(op.getLoc(), rawTotal, zeroTotal);
    }

    auto emitDynamicBoundary = [&](int64_t numerator) -> Value {
      // The two extreme fractions need no scaling: numerator 0 lands on
      // the lower bound and numerator S lands on the upper bound, so the
      // common case of the first shard and the last shard costs nothing.
      if (numerator == 0)
        return dynLowerVal;
      if (numerator == kPartitionScale)
        // Use lb + clampedTotal rather than raw upper bound. For ub >= lb
        // both values match, but for a valid zero-trip loop (ub < lb),
        // total clamps to 0 across intermediate boundaries while raw ub remains
        // below lb. Returning raw ub would assign a negative extent to the last
        // shard, triggering MPI_ERR_COUNT at runtime even if the body never
        // runs.
        return rewriter.create<arith::AddIOp>(op.getLoc(), dynLowerVal,
                                              dynTotalVal);

      Value numVal =
          rewriter.create<arith::ConstantIndexOp>(op.getLoc(), numerator);
      Value scale = rewriter.create<arith::ConstantIndexOp>(
          op.getLoc(), kPartitionScale - 1);
      Value hi = rewriter.create<arith::ShRUIOp>(
          op.getLoc(), dynTotalVal,
          rewriter.create<arith::ConstantIndexOp>(op.getLoc(),
                                                  kPartitionShift));
      Value lo =
          rewriter.create<arith::AndIOp>(op.getLoc(), dynTotalVal, scale);
      Value scaled = rewriter.create<arith::MulIOp>(op.getLoc(), lo, numVal);
      Value shift =
          rewriter.create<arith::ConstantIndexOp>(op.getLoc(), kPartitionShift);
      Value shifted =
          rewriter.create<arith::ShRUIOp>(op.getLoc(), scaled, shift);
      Value offset = rewriter.create<arith::AddIOp>(
          op.getLoc(), shifted,
          rewriter.create<arith::MulIOp>(op.getLoc(), hi, numVal));
      return rewriter.create<arith::AddIOp>(op.getLoc(), dynLowerVal, offset);
    };

    // Private accumulation buffers for outputs that are not row slabs: one
    // buffer per such output, shared by every shard task.  Each rank runs at
    // most one shard of a replicate, so one buffer per replicate is enough
    // and costs one output-sized allocation instead of num_devices of them.
    llvm::SmallVector<Value> privateOutBuffers(outsVec.size());
    if (hasPartialReduceOutput) {
      OpBuilder::InsertionGuard privGuard(rewriter);
      rewriter.setInsertionPoint(op);
      for (size_t i = 0; i < outsVec.size(); ++i) {
        if (!partialReduceOut[i])
          continue;
        auto ty = cast<MemRefType>(outsVec[i].getType());
        if (!ty.getLayout().isIdentity()) {
          op.emitError("partialReduce output requires an identity layout; "
                       "non-contiguous subview reductions are unsupported");
          return failure();
        }
        SmallVector<Value> dynSizes;
        for (unsigned d = 0; d < (unsigned)ty.getRank(); ++d)
          if (ty.isDynamicDim(d))
            dynSizes.push_back(rewriter.create<memref::DimOp>(
                op.getLoc(), outsVec[i], (int64_t)d));
        privateOutBuffers[i] =
            rewriter.create<memref::AllocOp>(op.getLoc(), ty, dynSizes);
      }
    }

    // Zero every element of a private buffer.  Emitted as nested loops so it
    // works for any rank and any dynamic extent, and stays inside the
    // memref/scf/arith dialects the rest of this pipeline already lowers.
    auto emitZeroFill = [&](OpBuilder &builder, Value memref) {
      auto type = cast<MemRefType>(memref.getType());
      mlir::dhir::forEachBufferElement(
          builder, op.getLoc(), memref, [&](ValueRange indices) {
            Value zero = builder.create<arith::ConstantOp>(
                op.getLoc(), builder.getZeroAttr(type.getElementType()));
            builder.create<memref::StoreOp>(op.getLoc(), zero, memref, indices);
          });
    };

    // Decided once, before any shard is emitted: the legality walk inspects
    // the enclosing loop for accesses to the buffer, and a shard body
    // already lowered into that loop would look like one.
    mlir::Operation *deferSyncLoop = nullptr;
    const bool shardIsSlabLocal =
        mlir::dhir::canDeferSyncOutOfLoop(op, deferSyncLoop);

    int64_t current = constlowerBound;
    for (int i = 0; i < num_devices; ++i) {
      int64_t chunk = 0;
      int64_t start = 0;
      int64_t end = 0;
      Value startVal;
      Value chunkVal;
      Value endVal;
      Value shardZeroVal;

      IRMapping mapping;
      PatternRewriter::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(op);

      if (dynamicBounds) {
        startVal = emitDynamicBoundary(fractionNumerators[i]);
        endVal = emitDynamicBoundary(fractionNumerators[i + 1]);
        chunkVal =
            rewriter.create<arith::SubIOp>(op.getLoc(), endVal, startVal);
        // Materialise the shard-local lower bound here, while the
        // insertion point is still in front of the task op.  A value
        // created afterwards would be referenced from inside the task
        // region without dominating it (the rebased shards begin at 0).
        shardZeroVal = rewriter.create<arith::ConstantIndexOp>(op.getLoc(), 0);
      } else {
        chunk = chunk_sizes[i];
        start = current;
        end = start + chunk;
        current = end;
      }

      bool needBroadcast = false;

      // Tracks whether any operand was replaced by a subview along the
      // partitioned dimension. If so the task body indexes the slice from
      // 0, so the loop must run over [0, chunk). If nothing was
      // subviewed the task still indexes the full array, so the loop must
      // run over the absolute range [start, end).
      bool indicesRebased = false;

      auto createPartitionSubview = [&](Value buffer,
                                        const auto &partitionInfo) -> Value {
        auto memrefType = dyn_cast<MemRefType>(buffer.getType());
        if (!memrefType || partitionInfo.partitionDimension < 0 ||
            partitionInfo.partitionDimension >= memrefType.getRank())
          return Value();

        SmallVector<OpFoldResult> offsets, sizes, strides;
        for (int64_t d = 0; d < memrefType.getRank(); ++d) {
          bool partitioned = d == partitionInfo.partitionDimension;
          // A trailing empty share may start one past the final element.
          // Keep its endpoint as SSA so static subview checks do not require
          // a dereferenceable offset for an empty domain.
          if (partitioned && dynamicBounds)
            offsets.push_back(startVal);
          else if (partitioned && !chunk)
            offsets.push_back(Value(
                rewriter.create<arith::ConstantIndexOp>(op.getLoc(), start)));
          else
            offsets.push_back(rewriter.getIndexAttr(partitioned ? start : 0));

          if (partitioned)
            sizes.push_back(dynamicBounds
                                ? OpFoldResult(chunkVal)
                                : OpFoldResult(rewriter.getIndexAttr(chunk)));
          else if (memrefType.isDynamicDim(d))
            sizes.push_back(OpFoldResult(
                rewriter.create<memref::DimOp>(op.getLoc(), buffer, d)));
          else
            sizes.push_back(
                OpFoldResult(rewriter.getIndexAttr(memrefType.getDimSize(d))));
          strides.push_back(rewriter.getIndexAttr(1));
        }

        return rewriter.create<memref::SubViewOp>(op.getLoc(), buffer, offsets,
                                                  sizes, strides);
      };

      for (int i = 0; i < (int)insVec.size(); ++i) {
        auto in = insVec[i];
        auto partitionInfo = arrayPartitionInfoInVec[i];

        if (partitionInfo.strategy != partitionInfo.NO_PARTITION &&
            partitionInfo.haloLeft == 0 && partitionInfo.haloRight == 0) {
          Value subview = createPartitionSubview(in, partitionInfo);
          if (subview) {
            subViewIns.push_back(subview);
            mapping.map(in, subview);
            indicesRebased = true;
          }
        } else {
          mapping.map(in, in);
          subViewIns.push_back(in);
        }
      }

      needBroadcast = false;
      llvm::SmallVector<int64_t, 4> partialReduceIdx;
      llvm::SmallVector<int64_t, 4> outputPartitionDims;
      for (int i = 0; i < (int)outsVec.size(); ++i) {
        auto out = outsVec[i];
        auto partitionInfo = arrayPartitionInfoOutVec[i];

        if (partialReduceOut[i]) {
          // Accumulate into this shard's private buffer.  The buffer
          // spans the whole output and the body keeps global indices,
          // so no rebasing is needed for it.
          subViewOuts.push_back(privateOutBuffers[i]);
          mapping.map(out, privateOutBuffers[i]);
          partialReduceIdx.push_back(i);
          outputPartitionDims.push_back(-1);
        } else if (partitionInfo.strategy != partitionInfo.NO_PARTITION) {
          Value subview = createPartitionSubview(out, partitionInfo);
          if (!subview) {
            op.emitError("failed to create output partition subview");
            return failure();
          }

          subViewOuts.push_back(subview);
          mapping.map(out, subview);
          indicesRebased = true;
          outputPartitionDims.push_back(partitionInfo.partitionDimension);
        }

        else {
          subViewOuts.push_back(out);
          mapping.map(out, out);
          // No local subview for this output: either replicated, or
          // slicing was disabled (forceAbsoluteBounds) while the
          // iteration is still sharded on the analyzed axis.  Using
          // dim 0 there reassembles the wrong axis — heap corruption
          // when it's larger (leukocyte np=4 crash).  Use the analyzed
          // dim when real (>=0), else 0 for replicated outputs.
          if (partitionInfo.partitionDimension >= 0)
            outputPartitionDims.push_back(partitionInfo.partitionDimension);
          else
            outputPartitionDims.push_back(0);
        }

        if (partitionInfo.partitionDimension > 0 ||
            op->hasAttr("forceBroadcast") || broadcast.contains(op))
          needBroadcast = true;
      }

      // A shard in a serial loop is synced every iteration in case it
      // feeds the next one.  When every access stays in this rank's own
      // slab that is redundant, so mark the task and let dhir-to-mpi
      // emit one sync after the loop instead.
      bool deferSync = needBroadcast && shardIsSlabLocal;
      // Runtime shards carry their [start, end) range as operands so the
      // gather/scatter extent can be sliced dynamically downstream; the
      // compile-time attributes remain authoritative for the static path
      // and its codegen is left untouched.
      mlir::DenseI64ArrayAttr outRanges =
          dynamicBounds ? rewriter.getDenseI64ArrayAttr({0, 0})
                        : rewriter.getDenseI64ArrayAttr({start, end});
      // Own the operands: a ValueRange built from an initializer list
      // only borrows storage that dies at the end of its statement.
      llvm::SmallVector<mlir::Value, 2> shardRangeStorage;
      if (dynamicBounds) {
        shardRangeStorage.push_back(startVal);
        shardRangeStorage.push_back(endVal);
      }
      auto taskOp = rewriter.create<dhir::TaskOp>(
          op.getLoc(), dhir::TaskRefType::get(rewriter.getContext()),
          deviceVec[i], ValueRange(subViewIns), ValueRange(subViewOuts),
          outRanges, ValueRange{outsVec}, ValueRange(shardRangeStorage));
      taskOp->setAttr("name", rewriter.getStringAttr(std::to_string(i)));
      if (needBroadcast)
        taskOp->setAttr("dhir.refreshHint", rewriter.getUnitAttr());
      else
        taskOp->setAttr("needBroadcast", rewriter.getBoolAttr(needBroadcast));

      // dhir-to-mpi still has the last word: it emits the sync inline
      // anyway if the values the gather needs cannot leave the loop.
      if (deferSync)
        taskOp->setAttr("deferSync", rewriter.getUnitAttr());
      mlir::IntegerAttr repIdAttr;
      if (auto attr = op->getAttrOfType<mlir::IntegerAttr>("replicateID"))
        repIdAttr = attr;
      else {
        llvm::errs() << "Error: ReplicateOp is missing replicateID\n";
        return failure();
      }
      taskOp->setAttr("repId", repIdAttr);
      taskOp->setAttr("shardGroup", repIdAttr);

      if (!partialReduceIdx.empty()) {
        taskOp->setAttr("partialReduce",
                        rewriter.getDenseI64ArrayAttr(partialReduceIdx));
        SmallVector<Attribute> kinds;
        for (int64_t output : partialReduceIdx)
          kinds.push_back(rewriter.getStringAttr(
              reductionKinds[output]
                  ? mlir::dhir::reductionName(*reductionKinds[output])
                  : "legacy_sum"));
        taskOp->setAttr("partialReduceKinds", rewriter.getArrayAttr(kinds));
      }
      taskOp->setAttr("outputPartitionDims",
                      rewriter.getDenseI64ArrayAttr(outputPartitionDims));
      if (isStencil && stencilPartitionDim >= 0) {
        taskOp->setAttr("stencil", rewriter.getUnitAttr());
        taskOp->setAttr("stencilPartitionDim",
                        rewriter.getI64IntegerAttr(stencilPartitionDim));
        taskOp->setAttr("haloLeft",
                        rewriter.getI64IntegerAttr(stencilHaloLeft));
        taskOp->setAttr("haloRight",
                        rewriter.getI64IntegerAttr(stencilHaloRight));
      }

      if (taskOp.getRegion().empty())
        rewriter.createBlock(&taskOp.getRegion());

      rewriter.setInsertionPointToStart(&taskOp.getRegion().front());

      // Seed shard 0 with the prior output; other shards start from the
      // combiner identity.
      for (int64_t reduceIdx : partialReduceIdx) {
        Value priv = privateOutBuffers[reduceIdx];
        if (i == 0)
          rewriter.create<memref::CopyOp>(op.getLoc(), outsVec[reduceIdx],
                                          priv);
        else {
          if (reductionKinds[reduceIdx])
            mlir::dhir::fillReductionIdentity(rewriter, op.getLoc(), priv,
                                              *reductionKinds[reduceIdx]);
          else {
            emitZeroFill(rewriter, priv);
          }
        }
      }
      // The zero-fill loops moved the insertion point inside them; put
      // it back at the END of the task body so the cloned body follows
      // the initialisation.  setInsertionPointToStart would insert the
      // body before the init ops, letting the compute run first and the
      // copy/zero-fill clobber every partial (e.g. spmv, histo).
      rewriter.setInsertionPointToEnd(&taskOp.getRegion().front());

      //   rebased  -> [0,chunk)
      //   otherwise -> [start,end), global
      // The second case covers any replicate who uses NO_PARTITION.
      // The runtime path keeps the identical two cases, with the bounds
      // expressed as SSA values so the shard still iterates exactly its
      // own slice of the (runtime sized) iteration space.
      const int64_t loopLb = indicesRebased ? 0 : start;
      const int64_t loopUb = indicesRebased ? chunk : end;
      Value dynamicLoopLb;
      Value dynamicLoopUb;
      if (dynamicBounds) {
        if (indicesRebased) {
          // Both bounds must already dominate the task region; the
          // zero was created above, before the task op.
          dynamicLoopLb = shardZeroVal;
          dynamicLoopUb = chunkVal;
        } else {
          dynamicLoopLb = startVal;
          dynamicLoopUb = endVal;
        }
      }

      auto isUnslicedMemref = [&](Value value) {
        for (Value original : unslicedIVMemrefs) {
          if (mapping.lookupOrDefault(original) == value)
            return true;
        }
        return false;
      };

      // Once a legal operand is represented by a subview, its accesses are
      // expressed in the local [0, chunk) coordinate system. Whole operands
      // must be rebased at the individual access that still uses the outer
      // IV; accesses through another (e.g. inner-loop) IV remain untouched.
      auto rebaseUnslicedAccesses = [&](Operation *container, Value localIV) {
        if (!indicesRebased || unslicedIVMemrefs.empty())
          return;

        container->walk([&](Operation *nestedOp) {
          if (auto load = dyn_cast<mlir::affine::AffineLoadOp>(nestedOp)) {
            if (!isUnslicedMemref(load.getMemRef()))
              return;
            auto access =
                partitionAnalysis
                    ? partitionAnalysis->getUnitStrideDimensionAndOffset(
                          load.getOperation(), localIV)
                    : std::nullopt;
            if (!access)
              return;

            AffineMap map = load.getAffineMap();
            SmallVector<AffineExpr> results(map.getResults().begin(),
                                            map.getResults().end());
            bool changed = false;
            auto operands = load.getMapOperands();
            for (unsigned operandPos = 0; operandPos < operands.size();
                 ++operandPos) {
              int64_t operandOffset = 0;
              if (!partitionAnalysis->getConstantOffsetFromIV(
                      operands[operandPos], localIV, operandOffset))
                continue;
              int64_t mapOffset = 0;
              unsigned dim = static_cast<unsigned>(access->first);
              if (partitionAnalysis->getSimpleAffineIVOffset(
                      results[dim], operandPos, map.getNumDims(), mapOffset)) {
                if (dynamicBounds) {
                  rewriter.setInsertionPoint(load);
                  Value globalOperand = rewriter.create<arith::AddIOp>(
                      load.getLoc(), operands[operandPos], startVal);
                  load->setOperand(1 + operandPos, globalOperand);
                } else {
                  results[dim] = results[dim] + start;
                }
                changed = true;
                break;
              }
            }
            if (changed && !dynamicBounds)
              load.setMap(AffineMap::get(map.getNumDims(), map.getNumSymbols(),
                                         results, load.getContext()));
            return;
          }
          if (auto store = dyn_cast<mlir::affine::AffineStoreOp>(nestedOp)) {
            if (!isUnslicedMemref(store.getMemRef()))
              return;
            auto access =
                partitionAnalysis
                    ? partitionAnalysis->getUnitStrideDimensionAndOffset(
                          store.getOperation(), localIV)
                    : std::nullopt;
            if (!access)
              return;

            AffineMap map = store.getAffineMap();
            SmallVector<AffineExpr> results(map.getResults().begin(),
                                            map.getResults().end());
            bool changed = false;
            auto operands = store.getMapOperands();
            for (unsigned operandPos = 0; operandPos < operands.size();
                 ++operandPos) {
              int64_t operandOffset = 0;
              if (!partitionAnalysis->getConstantOffsetFromIV(
                      operands[operandPos], localIV, operandOffset))
                continue;
              int64_t mapOffset = 0;
              unsigned dim = static_cast<unsigned>(access->first);
              if (partitionAnalysis->getSimpleAffineIVOffset(
                      results[dim], operandPos, map.getNumDims(), mapOffset)) {
                if (dynamicBounds) {
                  rewriter.setInsertionPoint(store);
                  Value globalOperand = rewriter.create<arith::AddIOp>(
                      store.getLoc(), operands[operandPos], startVal);
                  store->setOperand(2 + operandPos, globalOperand);
                } else {
                  results[dim] = results[dim] + start;
                }
                changed = true;
                break;
              }
            }
            if (changed && !dynamicBounds)
              store.setMap(AffineMap::get(map.getNumDims(), map.getNumSymbols(),
                                          results, store.getContext()));
            return;
          }
          if (auto load = dyn_cast<mlir::memref::LoadOp>(nestedOp)) {
            if (!isUnslicedMemref(load.getMemRef()))
              return;
            auto access =
                partitionAnalysis
                    ? partitionAnalysis->getUnitStrideDimensionAndOffset(
                          load.getOperation(), localIV)
                    : std::nullopt;
            if (!access)
              return;
            unsigned dim = static_cast<unsigned>(access->first);
            Value index = load.getIndices()[dim];
            rewriter.setInsertionPoint(load);
            Value offset = dynamicBounds
                               ? startVal
                               : Value(rewriter.create<arith::ConstantIndexOp>(
                                     load.getLoc(), start));
            Value rebased =
                rewriter.create<arith::AddIOp>(load.getLoc(), index, offset);
            load->setOperand(1 + dim, rebased);
            return;
          }
          if (auto store = dyn_cast<mlir::memref::StoreOp>(nestedOp)) {
            if (!isUnslicedMemref(store.getMemRef()))
              return;
            auto access =
                partitionAnalysis
                    ? partitionAnalysis->getUnitStrideDimensionAndOffset(
                          store.getOperation(), localIV)
                    : std::nullopt;
            if (!access)
              return;
            unsigned dim = static_cast<unsigned>(access->first);
            Value index = store.getIndices()[dim];
            rewriter.setInsertionPoint(store);
            Value offset = dynamicBounds
                               ? startVal
                               : Value(rewriter.create<arith::ConstantIndexOp>(
                                     store.getLoc(), start));
            Value rebased =
                rewriter.create<arith::AddIOp>(store.getLoc(), index, offset);
            // memref.store operands are value, memref, then indices;
            // the index list therefore starts at operand two.
            store->setOperand(2 + dim, rebased);
          }
        });
      };

      for (auto &innerOp : op.getRegion().front().without_terminator()) {
        auto cloned = rewriter.clone(innerOp, mapping);

        // -- scf.for --
        if (auto clonedScfFor = mlir::dyn_cast<mlir::scf::ForOp>(cloned)) {
          // A runtime trip count is expected on the dynamic path:
          // the shard's bounds are supplied explicitly below.
          if (!dynamicBounds &&
              (!mlir::getConstantIntValue(clonedScfFor.getUpperBound()) ||
               !mlir::getConstantIntValue(clonedScfFor.getLowerBound()))) {
            llvm::errs() << "Error: Not a constant loop bound!\n";
            return failure();
          }
          // Emit fresh independent constants for loop bounds,
          // otherwise overwriting causes bugs
          // Eg: operand (a [1, N) loop with step 1 shares the value),
          // overwriting it in place would silently rewrite the step also
          // (on the dynamic path the bounds are re-used SSA values).
          //
          // These constants must be emitted *before* the cloned loop.
          // Because clonedScfFor already sits at the insertion point,
          // newly created constants would otherwise be inserted after it.
          // While harmless when replacing the loop with scf.parallel,
          // the partialReduce path retains clonedScfFor and updates its
          // operands, causing an SSA dominance violation where operands
          // do not dominate their use (e.g. constant-trip `A[0] += B[i]`).
          Value lbVal;
          Value ubVal;
          {
            OpBuilder::InsertionGuard boundGuard(rewriter);
            rewriter.setInsertionPoint(clonedScfFor);
            lbVal = dynamicBounds ? dynamicLoopLb
                                  : rewriter.create<arith::ConstantIndexOp>(
                                        clonedScfFor.getLoc(), loopLb);
            ubVal = dynamicBounds ? dynamicLoopUb
                                  : rewriter.create<arith::ConstantIndexOp>(
                                        clonedScfFor.getLoc(), loopUb);
          }

          // A scatter output (partialReduce) is updated through a
          // data-dependent index via plain load/modify/store, so
          // concurrent iterations would lose updates.  The shard is
          // already the unit of MPI parallelism; keep its own loop
          // serial rather than emitting a racy scf.parallel.
          if (hasPartialReduceOutput) {
            clonedScfFor.getLowerBoundMutable().assign(lbVal);
            clonedScfFor.getUpperBoundMutable().assign(ubVal);
            rebaseUnslicedAccesses(clonedScfFor,
                                   clonedScfFor.getInductionVar());
            continue;
          }

          auto parallelOp = rewriter.create<scf::ParallelOp>(
              clonedScfFor.getLoc(), ValueRange{lbVal}, ValueRange{ubVal},
              ValueRange{clonedScfFor.getStep()}, ValueRange{});

          rewriter.setInsertionPointToStart(parallelOp.getBody());
          mapping.map(clonedScfFor.getInductionVar(),
                      parallelOp.getInductionVars()[0]);

          for (auto &bodyOp : clonedScfFor.getBody()->without_terminator())
            rewriter.clone(bodyOp, mapping);

          rebaseUnslicedAccesses(parallelOp, parallelOp.getInductionVars()[0]);

          rewriter.eraseOp(clonedScfFor);
        }
        // ── affine.for ───────────────────────────────────────────────
        else if (auto clonedAffineFor =
                     mlir::dyn_cast<mlir::affine::AffineForOp>(cloned)) {
          // Applied the exact same [loopLb, loopUb) logic to the
          // affine.for lowering path by updating its AffineMaps
          clonedAffineFor.setLowerBoundMap(
              AffineMap::getConstantMap(loopLb, rewriter.getContext()));
          clonedAffineFor.setUpperBoundMap(
              AffineMap::getConstantMap(loopUb, rewriter.getContext()));

          // Build an scf.parallel with the same trip count so downstream
          // lowering can parallelise it the same way as the scf.for path.
          Value lbVal = rewriter.create<arith::ConstantIndexOp>(
              clonedAffineFor.getLoc(), loopLb);
          Value ubVal = rewriter.create<arith::ConstantIndexOp>(
              clonedAffineFor.getLoc(), loopUb);
          Value stepVal = rewriter.create<arith::ConstantIndexOp>(
              clonedAffineFor.getLoc(), clonedAffineFor.getStepAsInt());

          // Same scatter race as the scf.for path above: keep the
          // shard's loop serial when an output is updated through a
          // data-dependent index.
          if (hasPartialReduceOutput) {
            rebaseUnslicedAccesses(clonedAffineFor,
                                   clonedAffineFor.getInductionVar());
            continue;
          }

          auto parallelOp = rewriter.create<scf::ParallelOp>(
              clonedAffineFor.getLoc(), ValueRange{lbVal}, ValueRange{ubVal},
              ValueRange{stepVal}, ValueRange{});

          rewriter.setInsertionPointToStart(parallelOp.getBody());
          mapping.map(clonedAffineFor.getInductionVar(),
                      parallelOp.getInductionVars()[0]);

          for (auto &bodyOp : clonedAffineFor.getBody()->without_terminator())
            rewriter.clone(bodyOp, mapping);

          rebaseUnslicedAccesses(parallelOp, parallelOp.getInductionVars()[0]);

          rewriter.eraseOp(clonedAffineFor);
        }
      }

      // Thread-level histogram privatization (--local-histogram):
      // Partitions rank-local partialReduce scatter loops across OpenMP
      // workers. Rather than executing concurrently against a shared histogram
      // (which introduces data races), each loop is decomposed into T
      // privatized, disjoint iteration tiles followed by a serial integer
      // reduction. Standard scf-to-openmp lowering distributes tile execution
      // across node cores while preserving the downstream MPI reduction
      // interface.
      if (histogram && hasPartialReduceOutput) {
        llvm::SmallPtrSet<mlir::Value, 4> histBufs;
        for (size_t hb = 0; hb < outsVec.size(); ++hb)
          if (partialReduceOut[hb] && privateOutBuffers[hb])
            histBufs.insert(privateOutBuffers[hb]);
        if (!histBufs.empty())
          parallelizeLocalHistogramScatters(
              rewriter, &taskOp.getRegion().front(), histBufs);
      }

      rewriter.setInsertionPointToEnd(&taskOp.getRegion().front());
      rewriter.create<dhir::YieldOp>(rewriter.getUnknownLoc());

      subViewIns.clear();
      subViewOuts.clear();
    }

    rewriter.setInsertionPoint(op);
    for (auto value : privateOutBuffers)
      if (value)
        rewriter.create<memref::DeallocOp>(op.getLoc(), value);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace
void addShardLowering(RewritePatternSet &patterns,
                      const llvm::DenseSet<Operation *> &broadcast,
                      bool histogram, bool profitability, bool print) {
  patterns.add<LowerShard>(patterns.getContext(), broadcast, histogram,
                           profitability, print);
}

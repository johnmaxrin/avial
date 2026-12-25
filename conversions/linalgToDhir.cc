#include "conversions/linalgToDhir.h"

#include "analysis/linalgPartition.h"
#include "conversions/gpuStaging.h"
#include "includes/clusterConfig.h"
#include "includes/dhirDialect.h"
#include "includes/dhirOps.h"
#include "includes/taskBuilder.h"
#include "includes/workSplit.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_CONVERTLINALGTODHIRPASS
#include "dialect/Passes.h.inc"

namespace {

// linalg.index is tile-relative after slicing; shift it back to the global
// index.
static void rebaseLinalgIndex(Operation *tiled, int64_t dim, int64_t offset,
                              RewriterBase &rw) {
  if (offset == 0)
    return;
  SmallVector<linalg::IndexOp> idxOps;
  tiled->walk([&](linalg::IndexOp i) {
    if (i.getDim() == static_cast<uint64_t>(dim))
      idxOps.push_back(i);
  });
  for (auto i : idxOps) {
    OpBuilder::InsertionGuard g(rw);
    rw.setInsertionPointAfter(i);
    Value c = rw.create<arith::ConstantIndexOp>(i.getLoc(), offset);
    Value add = rw.create<arith::AddIOp>(i.getLoc(), i.getResult(), c);
    i.getResult().replaceAllUsesExcept(add, add.getDefiningOp());
  }
}

static LogicalResult
lowerLinalgOpToTasks(linalg::LinalgOp op,
                     ArrayRef<TargetDeviceSpecAttr> devices, int64_t repId,
                     const LinalgDistribution &distribution, RewriterBase &rw) {
  Location loc = op.getLoc();
  Operation *raw = op.getOperation();

  for (Type t : raw->getOperandTypes())
    if (isa<TensorType>(t))
      return op->emitError(
          "linalg-to-dhir requires bufferized (memref) linalg ops");

  ArrayRef<Value> bases = distribution.outputs(op);
  ArrayRef<Value> bodyWrites = bases.drop_front(op.getNumDpsInits());
  for (Value written : bodyWrites)
    if (!isa<MemRefType>(written.getType()))
      return op->emitError("linalg-to-dhir: the body writes an unranked "
                           "memref, which cannot be sent to the other nodes");

  // Which nodes dhir-to-mpi passes each output on to: none, node 0 or all.
  using Need = LinalgDistribution::Need;
  SmallVector<int64_t> localOutputs, broadcastOutputs;
  for (auto [i, need] : llvm::enumerate(distribution.needs(op))) {
    if (need == Need::None)
      localOutputs.push_back(i);
    else if (need == Need::EveryNode)
      broadcastOutputs.push_back(i);
  }
  bool needBroadcast =
      !broadcastOutputs.empty() &&
      broadcastOutputs.size() + localOutputs.size() == bases.size();
  if (needBroadcast)
    broadcastOutputs.clear();
  int64_t dp = distribution.parallelDim(op);
  SmallVector<int64_t> overwrittenOutputs;
  for (auto [i, init] : llvm::enumerate(op.getDpsInitsMutable()))
    if (overwritesInit(op, init, dp))
      overwrittenOutputs.push_back(i);
  auto markOutputs = [&](TaskOp task) {
    if (!localOutputs.empty())
      task->setAttr("localOutputs", rw.getDenseI64ArrayAttr(localOutputs));
    if (!broadcastOutputs.empty())
      task->setAttr("broadcastOutputs",
                    rw.getDenseI64ArrayAttr(broadcastOutputs));
    if (!overwrittenOutputs.empty())
      task->setAttr("overwrittenOutputs",
                    rw.getDenseI64ArrayAttr(overwrittenOutputs));
  };

  IntegerAttr repIdAttr = rw.getI64IntegerAttr(repId);

  if (dp < 0) {
    rw.setInsertionPoint(raw);

    TaskSpec spec;
    spec.device = devices[0];
    for (OpOperand &opd : raw->getOpOperands())
      (op.isDpsInit(&opd) ? spec.writes : spec.reads).push_back(opd.get());
    llvm::append_range(spec.writes, bodyWrites);
    spec.bases = llvm::to_vector(bases);
    spec.outStart = 0;
    spec.outEnd = 0;
    spec.repId = repIdAttr;
    spec.needBroadcast = needBroadcast;
    spec.name = "unpartitioned";
    spec.partitioned = false;

    auto task = createTaskShell(rw, loc, spec);
    markOutputs(task);
    rw.moveOpBefore(raw, task.getRegion().front().getTerminator());
    return success();
  }

  // The shares that LinalgDistribution took the nodes to have, too.
  int64_t extent = op.getStaticLoopRanges()[dp];
  auto chunksOr = computeCostBasedChunks(raw, devices, 0, extent);
  if (failed(chunksOr))
    return failure();

  for (const DeviceChunk &c : *chunksOr) {
    rw.setInsertionPoint(raw);
    int64_t size = c.end - c.start;

    TaskSpec spec;
    spec.device = c.device;
    SmallVector<Value> views;
    for (OpOperand &opd : raw->getOpOperands()) {
      Value view = opd.get();
      int64_t sd = getOperandSliceDim(op, opd, dp);
      if (sd >= 0 && isa<MemRefType>(view.getType())) {
        FailureOr<Value> slice =
            makeSliceAlongDim(rw, loc, view, sd, c.start, size);
        if (failed(slice))
          return failure();
        view = *slice;
      }
      views.push_back(view);
      (op.isDpsInit(&opd) ? spec.writes : spec.reads).push_back(view);
    }
    spec.bases = llvm::to_vector(bases);
    spec.outStart = c.start;
    spec.outEnd = c.end;
    spec.repId = repIdAttr;
    spec.needBroadcast = needBroadcast;
    spec.name = std::to_string(c.deviceIndex);
    spec.partitioned = true;

    auto task = createTaskShell(rw, loc, spec);
    markOutputs(task);
    rw.setInsertionPoint(task.getRegion().front().getTerminator());

    // Rewire by operand position: one buffer may appear twice with different
    // views.
    Operation *tiled = rw.clone(*raw);
    for (auto [i, v] : llvm::enumerate(views))
      tiled->setOperand(i, v);
    rebaseLinalgIndex(tiled, dp, c.start, rw);
  }

  rw.eraseOp(raw);
  return success();
}

struct ConvertLinalgToDhirPass
    : public mlir::dhir::impl::ConvertLinalgToDhirPassBase<
          ConvertLinalgToDhirPass> {
  using ConvertLinalgToDhirPassBase::ConvertLinalgToDhirPassBase;

  void getDependentDialects(DialectRegistry &registry) const override {
    ConvertLinalgToDhirPassBase::getDependentDialects(registry);
    registry.insert<memref::MemRefDialect, arith::ArithDialect>();
  }

  void runOnOperation() override {
    Operation *module = getOperation();
    if (minWork < 0) {
      emitError(module->getLoc())
          << "convert-linalg-to-dhir: min-work (distribute-min-work of the "
             "pipeline) must not be negative, but is "
          << static_cast<int64_t>(minWork);
      return signalPassFailure();
    }

    auto devicesOr = getTargetDevices(module);
    if (failed(devicesOr))
      return signalPassFailure();

    SmallVector<linalg::LinalgOp> ops;
    // Those in the body of another linalg op run as part of its tasks.
    module->walk<WalkOrder::PreOrder>([&](linalg::LinalgOp op) {
      ops.push_back(op);
      return WalkResult::skip();
    });

    // The analyses see each function as it is before any of its ops is
    // converted.
    llvm::DenseMap<Operation *, std::unique_ptr<LinalgDistribution>>
        distributions;
    for (linalg::LinalgOp op : ops) {
      Operation *scope = linalgDistributionScope(op);
      std::unique_ptr<LinalgDistribution> &distribution = distributions[scope];
      if (distribution)
        continue;
      auto distributionOr = LinalgDistribution::get(scope, *devicesOr, minWork);
      if (failed(distributionOr))
        return signalPassFailure();
      distribution = std::move(*distributionOr);
      if (!llvm::any_of(*devicesOr, deviceHasGpus))
        continue;
      for (const LinalgDistribution::PartialCopy &partial :
           distribution->partialCopies())
        partial.copy->setAttr(
            kCopyRowsAttrName,
            DenseI64ArrayAttr::get(&getContext(), partial.rows));
    }

    IRRewriter rewriter(&getContext());
    int64_t repId = nextRepId(module);
    for (linalg::LinalgOp op : ops) {
      const LinalgDistribution &distribution =
          *distributions[linalgDistributionScope(op)];
      if (!distribution.becomesTasks(op))
        continue;

      if (failed(lowerLinalgOpToTasks(op, *devicesOr, repId++, distribution,
                                      rewriter)))
        return signalPassFailure();
    }
  }
};

} // namespace
} // namespace dhir
} // namespace mlir

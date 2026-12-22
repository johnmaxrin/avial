#pragma once

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/RegionUtils.h"

#include "includes/dhirDialect.h"
#include "includes/dhirOps.h"
#include "includes/dhirTypes.h"
#include "includes/utils.h"
#include "analysis/linalgPartition.h"

using namespace mlir;
using namespace dhir;

namespace mlir {
namespace dhir {

#define GEN_PASS_DECL_CONVERTLINALGTODHIRPASS
#define GEN_PASS_DEF_CONVERTLINALGTODHIRPASS
#include "dialect/Passes.h.inc"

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

// Whether `op`, or each of its tiles along `parallelDim` (-1 for none), writes
// every element of its output `init` and reads none of them: the payload does
// not use the output's value, nor the buffer by itself, and the iterations
// cover the output.
static bool overwritesInit(linalg::LinalgOp op, OpOperand &init,
                           int64_t parallelDim) {
  if (!isa<MemRefType>(init.get().getType()) ||
      !op.getMatchingBlockArgument(&init).use_empty())
    return false;
  llvm::SetVector<Value> captured;
  getUsedValuesDefinedAbove(op->getRegion(0), captured);
  if (captured.contains(init.get()))
    return false;
  AffineMap map = op.getMatchingIndexingMap(&init);
  if (!map.isProjectedPermutation())
    return false;
  if (parallelDim >= 0 && getOperandSliceDim(op, init, parallelDim) < 0)
    return false;
  // A dimension the output does not have must have an iteration, or nothing is
  // written.
  for (auto [dim, extent] : llvm::enumerate(op.getStaticLoopRanges()))
    if (!map.isFunctionOfDim(dim) &&
        (ShapedType::isDynamic(extent) || extent == 0))
      return false;
  return true;
}

static LogicalResult lowerLinalgOpToTasks(
    linalg::LinalgOp op, ArrayRef<TargetDeviceSpecAttr> devices, int64_t repId,
    const LinalgBroadcastAnalysis &analysis, RewriterBase &rw) {
  Location loc = op.getLoc();
  Operation *raw = op.getOperation();

  for (Type t : raw->getOperandTypes())
    if (isa<TensorType>(t))
      return op->emitError(
          "linalg-to-dhir requires bufferized (memref) linalg ops");

  // What the op writes: its outs and the buffers its body stores into. Only a
  // task's outputs reach the other nodes, so the latter are outputs too. A
  // body that may write memory it cannot name may write the op's own memref
  // operands as well.
  SmallVector<Value> bases(op.getDpsInits().begin(), op.getDpsInits().end());
  SmallVector<Value> bodyWrites;
  bool writesUnknown = false;
  SmallVector<Value> writtenByBody =
      collectBodyWrites(raw->getRegion(0), &writesUnknown).takeVector();
  if (writesUnknown)
    for (Value in : op.getDpsInputs())
      if (isa<BaseMemRefType>(in.getType()))
        writtenByBody.push_back(in);
  for (Value written : writtenByBody) {
    if (llvm::is_contained(bases, written) ||
        llvm::is_contained(bodyWrites, written))
      continue;
    if (!isa<MemRefType>(written.getType()))
      return op->emitError("linalg-to-dhir: the body writes an unranked "
                           "memref, which cannot be sent to the other nodes");
    bodyWrites.push_back(written);
  }
  bases.append(bodyWrites);

  bool needBroadcast = false;
  for (Value out : bases)
    if (analysis.outputNeedsBroadcast(op, out))
      needBroadcast = true;
  // Outputs nothing reads afterwards (e.g. the indices of a max whose values
  // alone are used): dhir-to-mpi does not communicate them.
  SmallVector<int64_t> deadOutputs;
  for (auto [i, out] : llvm::enumerate(bases))
    if (linalgOutputIsDead(op, out))
      deadOutputs.push_back(i);
  int64_t dp = analysis.parallelDim(op);
  SmallVector<int64_t> overwrittenOutputs;
  for (auto [i, init] : llvm::enumerate(op.getDpsInitsMutable()))
    if (overwritesInit(op, init, dp))
      overwrittenOutputs.push_back(i);
  auto markOutputs = [&](TaskOp task) {
    if (!deadOutputs.empty())
      task->setAttr("deadOutputs", rw.getDenseI64ArrayAttr(deadOutputs));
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
    spec.writes.append(bodyWrites);
    spec.bases = bases;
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
    spec.bases = bases;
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

    auto devicesOr = getTargetDevices(module);
    if (failed(devicesOr))
      return signalPassFailure();

    SmallVector<linalg::LinalgOp> ops;
    module->walk([&](linalg::LinalgOp op) { ops.push_back(op); });

    // The analyses see each function as it is before any of its ops is
    // converted.
    llvm::DenseMap<Operation *, std::unique_ptr<LinalgBroadcastAnalysis>>
        analyses;
    for (linalg::LinalgOp op : ops) {
      std::unique_ptr<LinalgBroadcastAnalysis> &analysis =
          analyses[linalgBroadcastScope(op)];
      if (!analysis)
        analysis =
            std::make_unique<LinalgBroadcastAnalysis>(linalgBroadcastScope(op));
    }

    IRRewriter rewriter(&getContext());
    int64_t repId = nextRepId(module);
    for (linalg::LinalgOp op : ops) {
      if (!becomesLinalgTasks(op))
        continue;

      if (failed(lowerLinalgOpToTasks(op, *devicesOr, repId++,
                                      *analyses[linalgBroadcastScope(op)],
                                      rewriter)))
        return signalPassFailure();
    }
  }
};

} // namespace dhir
} // namespace mlir

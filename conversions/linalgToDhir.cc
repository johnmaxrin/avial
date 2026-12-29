#include "conversions/linalgToDhir.h"

#include "analysis/kernelPlacement.h"
#include "conversions/affineToDhir.h"
#include "includes/clusterConfig.h"
#include "includes/dhirDialect.h"
#include "includes/dhirOps.h"
#include "includes/taskBuilder.h"
#include "includes/workSplit.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/DenseMap.h"

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_CONVERTLINALGTODHIRPASS
#include "dialect/Passes.h.inc"

namespace {

// Linalg-to-loops can fold a memref.cast into a load or store while the
// task still declares the cast result. Bind each operand by position so
// an in-place destination stays distinct from its input occurrences.
static void bindCastViews(TaskOp task, Operation *payload,
                          ArrayRef<KernelAccess> accesses) {
  auto args = task.getBody().front().getArguments();
  llvm::SmallDenseMap<Value, BlockArgument> casts;
  for (BlockArgument arg : args) {
    Value view = task->getOperand(arg.getArgNumber());
    if (view.getDefiningOp<memref::CastOp>())
      casts[view] = arg;
  }
  if (casts.empty())
    return;

  unsigned input = 0, output = task.getInputs().size();
  for (auto [operand, access] :
       llvm::zip_equal(payload->getOpOperands(), accesses)) {
    if (!access.reads && !access.writes)
      continue;
    unsigned slot = access.writes ? output++ : input++;
    if (casts.contains(operand.get()))
      operand.set(args[slot]);
  }

  // Scalar captures have no operand position. Outputs follow inputs in
  // the task signature, so the last binding covers any captured side write.
  visitUsedValuesDefinedAbove(payload->getRegions(), [&](OpOperand *use) {
    if (auto arg = casts.lookup(use->get()))
      use->set(arg);
  });
}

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

} // namespace

LogicalResult materializeMapped(const KernelPlacement &tiles,
                                ArrayRef<TargetDeviceSpecAttr> devices,
                                int64_t repId, RewriterBase &rw) {
  auto op = cast<linalg::LinalgOp>(tiles.kernel.source);
  Location loc = op.getLoc();
  Operation *raw = op.getOperation();

  for (Type t : raw->getOperandTypes())
    if (isa<TensorType>(t))
      return op->emitError(
          "linalg-to-dhir requires bufferized (memref) linalg ops");

  ArrayRef<Value> bases = tiles.kernel.outputs;
  ArrayRef<Value> bodyWrites = bases.drop_front(op.getNumDpsInits());
  for (Value written : bodyWrites)
    if (!isa<MemRefType>(written.getType()))
      return op->emitError("linalg-to-dhir: the body writes an unranked "
                           "memref, which cannot be sent to the other nodes");

  int64_t dp = tiles.dim;
  auto markOutputs = [&](TaskOp task) {
    if (!tiles.overwrites.empty())
      task->setAttr("overwrittenOutputs",
                    rw.getDenseI64ArrayAttr(tiles.overwrites));
  };

  // Keep every operand on the payload for bounds inference. Only declare
  // data bindings here. Any surviving capture is inventoried on import.
  auto bind = [&](TaskSpec &spec, OpOperand &operand, Value view) {
    auto &access = tiles.kernel.operands()[operand.getOperandNumber()];
    if (access.writes)
      spec.writes.push_back(view);
    else if (access.reads)
      spec.reads.push_back(view);
  };
  IntegerAttr repIdAttr = rw.getI64IntegerAttr(repId);

  if (dp < 0) {
    rw.setInsertionPoint(raw);

    TaskSpec spec;
    spec.device = devices[0];
    for (OpOperand &opd : raw->getOpOperands())
      bind(spec, opd, opd.get());
    llvm::append_range(spec.writes, bodyWrites);
    spec.bases = llvm::to_vector(bases);
    spec.outStart = 0;
    spec.outEnd = 0;
    spec.repId = repIdAttr;
    spec.delivery.assign(bases.size(), OutputDelivery::Local);
    spec.name = "unpartitioned";
    spec.partitioned = false;

    auto built = createTaskShell(rw, loc, spec);
    if (failed(built))
      return failure();
    auto task = *built;
    markOutputs(task);
    rw.moveOpBefore(raw, task.getRegion().front().getTerminator());
    bindCastViews(task, raw, tiles.kernel.operands());
    return success();
  }

  for (const DeviceChunk &c : tiles.chunks) {
    rw.setInsertionPoint(raw);
    int64_t size = c.end - c.start;

    TaskSpec spec;
    spec.device = c.device;
    SmallVector<Value> views;
    for (OpOperand &opd : raw->getOpOperands()) {
      Value view = tiles.broadcastRhs && opd.getOperandNumber() == 1
                       ? tiles.broadcastRhs
                       : opd.get();
      int64_t sd = tiles.sliceDims[opd.getOperandNumber()];
      if (sd >= 0 && isa<MemRefType>(view.getType())) {
        FailureOr<Value> slice = makeSliceAlongDim(
            rw, loc, view, sd, c.start,
            size ? size + tiles.sliceExtra[opd.getOperandNumber()] : 0);
        if (failed(slice))
          return failure();
        view = *slice;
      }
      views.push_back(view);
      bind(spec, opd, view);
    }
    spec.bases = llvm::to_vector(bases);
    spec.outStart = c.start;
    spec.outEnd = c.end;
    spec.repId = repIdAttr;
    spec.delivery.assign(bases.size(), OutputDelivery::Local);
    spec.name = std::to_string(c.deviceIndex);
    spec.partitioned = true;

    auto built = createTaskShell(rw, loc, spec);
    if (failed(built))
      return failure();
    auto task = *built;
    markOutputs(task);
    rw.setInsertionPoint(task.getRegion().front().getTerminator());

    // Rewire by operand position: one buffer may appear twice with different
    // views.
    Operation *tiled = rw.clone(*raw);
    for (auto [i, v] : llvm::enumerate(views))
      tiled->setOperand(i, v);
    bindCastViews(task, tiled, tiles.kernel.operands());
    if (tiles.broadcastRhs) {
      auto matmul = cast<linalg::BatchMatmulOp>(tiled);
      auto maps = matmul.getIndexingMapsArray();
      maps[1] = tiles.broadcastMap;
      matmul.setIndexingMapsAttr(rw.getAffineMapArrayAttr(maps));
    }
    rebaseLinalgIndex(tiled, dp, c.start, rw);
  }

  rw.eraseOp(raw);
  return success();
}

namespace {
struct ConvertLinalgToDhirPass
    : public mlir::dhir::impl::ConvertLinalgToDhirPassBase<
          ConvertLinalgToDhirPass> {
  using ConvertLinalgToDhirPassBase::ConvertLinalgToDhirPassBase;

  void getDependentDialects(DialectRegistry &registry) const override {
    ConvertLinalgToDhirPassBase::getDependentDialects(registry);
    registry.insert<memref::MemRefDialect, arith::ArithDialect>();
  }

  void runOnOperation() override {
    KernelPolicy policy{true, profitability, printDistribution, minWork};
    if (failed(selectSourceKernels(getOperation(), policy)))
      signalPassFailure();
  }
};
} // namespace
} // namespace dhir
} // namespace mlir

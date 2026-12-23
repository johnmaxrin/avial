#pragma once
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Conversion/Passes.h"

#include "includes/dhirDialect.h"
#include "includes/dhirTypes.h"
#include "includes/utils.h"
#include "analysis/arrayPartitionAnalysis.h"
#include "analysis/broadcastAnalysis.h"
#include "analysis/insoutAnalysis.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"

#include <set>

using namespace mlir;

static Operation *findOuterLoop(Block &body) {
  for (Operation &inner : body.without_terminator())
    if (isa<scf::ForOp, affine::AffineForOp>(inner))
      return &inner;
  return nullptr;
}

// Whether `memref`, which the loop of `iv` writes, may lack the row `lastRow`
// of the last iteration: its type shows that it does, or every access to the
// row `iv` picks is under a condition, which may be there to keep the loop
// inside the buffer. Loops are taken to run: affine-to-dhir, which must be sure
// (hasRow), evaluates bounds that are harder to evaluate once affine is
// lowered.
static bool mayLackRow(Value iv, int64_t lastRow, Value memref,
                       ArrayRef<mlir::dhir::BufferAccess> accesses) {
  auto type = cast<MemRefType>(memref.getType());
  if (!type.isDynamicDim(0))
    return lastRow >= type.getDimSize(0);
  Operation *loop = mlir::dhir::getLoopOf(iv);
  return llvm::none_of(accesses, [&](const mlir::dhir::BufferAccess &access) {
    if (access.memref != memref || access.row != iv)
      return false;
    Operation *parent = access.op->getParentOp();
    while (parent != loop &&
           isa<scf::ForOp, scf::ParallelOp, affine::AffineForOp,
               affine::AffineParallelOp>(parent))
      parent = parent->getParentOp();
    return parent == loop;
  });
}

// Checks that each node can run its share of `loop`, the one loop of `op`, and
// send what it wrote: that every write goes to one of the op's outputs, in the
// row that the loop's index picks, and that the outputs have these rows up to
// `lastRow`. Of the iterations it only checks that they do not surely depend on
// each other: affine-to-dhir has shown that those of its loops do not, and in
// the input that is up to the user. `accesses` receives what the body accesses.
static LogicalResult
checkReplicatedLoop(mlir::dhir::ReplicateOp op,
                    const mlir::dhir::ReplicatedLoop &loop, int64_t lastRow,
                    SmallVectorImpl<mlir::dhir::BufferAccess> &accesses) {
  Operation *loopOp = mlir::dhir::getLoopOf(loop.iv);
  for (Operation &other : op.getRegion().front())
    if (&other != loopOp && isa<scf::ForOp, affine::AffineForOp>(other))
      return other.emitError("dhir.replicate: the body has more than one loop");
  if (loopOp->getNumResults() != 0)
    return loopOp->emitError(
        "dhir.replicate: loops with iter_args are not supported");

  if (Operation *unknown = mlir::dhir::collectBufferAccesses(op, accesses))
    return unknown->emitOpError(
        "in a dhir.replicate: cannot tell which buffers it reads and writes, "
        "so the other nodes might not receive its results");
  for (const mlir::dhir::BufferAccess &access : accesses) {
    if (!access.isWrite)
      continue;
    if (!llvm::is_contained(op.getWrites(), access.memref))
      return access.op->emitOpError(
          "in a dhir.replicate writes a buffer that is not one of its "
          "'writes', so the other nodes would not receive it");
    if (access.row != loop.iv)
      return access.op->emitOpError(
          "in a dhir.replicate writes a buffer whose first subscript is not "
          "the index of the replicated loop alone, so the rows each node "
          "sends would not be those it wrote");
    if (loop.lb < 0 || mayLackRow(loop.iv, lastRow, access.memref, accesses))
      return access.op->emitOpError(
                 "in a dhir.replicate writes a buffer that may not have a row "
                 "for every iteration of the replicated loop (")
             << loop.lb << " to " << lastRow
             << "), so the nodes would send memory outside it";
    for (const mlir::dhir::BufferAccess &other : accesses)
      if (mlir::dhir::surelyDepends(loop, lastRow, access, other))
        return other.op->emitOpError(
            "in a dhir.replicate accesses an element that another iteration "
            "of the replicated loop writes; its iterations must be "
            "independent");
  }
  return success();
}

struct ConvertReplicateOp
    : public OpConversionPattern<mlir::dhir::ReplicateOp> {
  // `broadcast` holds the replicates whose outputs every node needs.
  ConvertReplicateOp(MLIRContext *context,
                     const llvm::DenseSet<Operation *> &broadcast)
      : OpConversionPattern(context), broadcast(broadcast) {}

  LogicalResult
  matchAndRewrite(mlir::dhir::ReplicateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op->getParentOfType<mlir::dhir::ScheduleOp>())
      return op.emitError(
          "dhir.replicate lowered before being nested in dhir.schedule");

    auto devicesOr = getTargetDevices(op);
    if (failed(devicesOr))
      return failure();

    Block &body = op.getRegion().front();
    Operation *outerLoop = findOuterLoop(body);
    if (!outerLoop)
      return op.emitError("dhir.replicate body has no scf.for/affine.for");

    std::optional<mlir::dhir::ReplicatedLoop> loop =
        mlir::dhir::getReplicatedLoop(op);
    if (!loop)
      return outerLoop->emitError(
          "dhir.replicate: loop bounds and step must be constants");
    auto chunksOr =
        computeCostBasedChunks(op, *devicesOr, loop->lb, loop->ub, loop->step);
    if (failed(chunksOr))
      return failure();
    int64_t lastRow = chunksOr->back().end - 1;
    llvm::SmallVector<mlir::dhir::BufferAccess> accesses;
    if (failed(checkReplicatedLoop(op, *loop, lastRow, accesses)))
      return failure();

    llvm::SmallVector<mlir::Value> insVec(op.getReads().begin(),
                                          op.getReads().end());
    llvm::SmallVector<mlir::Value> outsVec(op.getWrites().begin(),
                                           op.getWrites().end());

    // A task's operand is the node's rows of a buffer if the body uses the
    // buffer only to load and store the row the loop's index picks, and
    // otherwise the whole buffer, as for an input that may not have all of
    // these rows. The body keeps the loop's own indices, except in the first
    // subscript of the former.
    bool hasAffineAccess =
        op.getRegion()
            .walk([](Operation *access) {
              return isa<affine::AffineLoadOp, affine::AffineStoreOp>(access)
                         ? WalkResult::interrupt()
                         : WalkResult::advance();
            })
            .wasInterrupted();
    // Only the subscripts of a memref.load or memref.store are changed below.
    auto usesOnlyOwnRow = [&](Value memref) {
      return !hasAffineAccess && mlir::dhir::usesOnlyRow(op, memref, loop->iv);
    };
    llvm::DenseSet<Value> sliced;
    for (Value memref : insVec)
      if (usesOnlyOwnRow(memref) && loop->lb >= 0 &&
          mlir::dhir::hasRow(loop->iv, lastRow, memref, accesses))
        sliced.insert(memref);
    for (Value memref : outsVec) {
      if (usesOnlyOwnRow(memref))
        sliced.insert(memref);
      else if (memref.getDefiningOp<memref::SubViewOp>())
        // dhir-to-mpi would take the subview for the rows a task wrote.
        return op.emitError("dhir.replicate: cannot split a loop that writes a "
                            "memref.subview and uses other rows of it than "
                            "the ones its index picks");
    }

    bool needBroadcast = broadcast.contains(op);

    // Becomes the tasks' repId, which dhir.task verifies the same way.
    // checkReplicateIds has given every replicate an ID.
    Attribute id = op->getAttr("replicateID");
    if (!id || !getSignlessIntValue(id))
      return op.emitError()
             << "needs a signless integer or index 'replicateID', not " << id;
    auto repIdAttr = cast<IntegerAttr>(id);

    Location loc = op.getLoc();

    for (const DeviceChunk &c : *chunksOr) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(op);
      int64_t chunk = c.end - c.start;

      IRMapping mapping;
      TaskSpec spec;
      spec.device = c.device;
      spec.outStart = c.start;
      spec.outEnd = c.end;
      spec.repId = repIdAttr;
      spec.needBroadcast = needBroadcast;
      spec.name = std::to_string(c.deviceIndex);

      // The slices, as the body names them.
      llvm::DenseSet<Value> slices;
      auto addOperands = [&](ArrayRef<Value> buffers,
                             SmallVectorImpl<Value> &operands) {
        for (Value buffer : buffers) {
          Value operand = buffer;
          if (sliced.contains(buffer)) {
            FailureOr<Value> slice =
                makeSliceAlongDim(rewriter, loc, buffer, 0, c.start, chunk);
            if (failed(slice))
              return failure();
            operand = *slice;
            slices.insert(operand);
          }
          mapping.map(buffer, operand);
          operands.push_back(operand);
        }
        return success();
      };
      if (failed(addOperands(insVec, spec.reads)) ||
          failed(addOperands(outsVec, spec.writes)))
        return failure();
      spec.bases = outsVec;

      auto task = createTaskShell(rewriter, loc, spec);
      rewriter.setInsertionPoint(task.getRegion().front().getTerminator());

      for (Operation &inner : body.without_terminator()) {
        if (!isa<scf::ForOp, affine::AffineForOp>(inner)) {
          rewriter.clone(inner, mapping);
          continue;
        }

        Value stepV;
        Block *loopBody;
        if (auto f = dyn_cast<scf::ForOp>(inner)) {
          stepV = mapping.lookupOrDefault(f.getStep());
          loopBody = f.getBody();
        } else {
          auto a = cast<affine::AffineForOp>(inner);
          stepV =
              rewriter.create<arith::ConstantIndexOp>(loc, a.getStepAsInt());
          loopBody = a.getBody();
        }
        Value lbV = rewriter.create<arith::ConstantIndexOp>(loc, c.start);
        Value ubV = rewriter.create<arith::ConstantIndexOp>(loc, c.end);

        auto par = rewriter.create<scf::ParallelOp>(
            loc, ValueRange{lbV}, ValueRange{ubV}, ValueRange{stepV},
            ValueRange{});
        {
          OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPointToStart(par.getBody());
          Value index = par.getInductionVars()[0];
          mapping.map(loop->iv, index);
          for (Operation &b : loopBody->without_terminator())
            rewriter.clone(b, mapping);

          // A slice starts at the node's first row.
          if (c.start != 0 && !slices.empty()) {
            rewriter.setInsertionPointToStart(par.getBody());
            Value row = rewriter.create<arith::SubIOp>(loc, index, lbV);
            par.getBody()->walk([&](Operation *access) {
              if (auto load = dyn_cast<memref::LoadOp>(access)) {
                if (slices.contains(load.getMemRef()))
                  load.getIndicesMutable()[0].set(row);
              } else if (auto store = dyn_cast<memref::StoreOp>(access)) {
                if (slices.contains(store.getMemRef()))
                  store.getIndicesMutable()[0].set(row);
              }
            });
          }
        }
      }
    }

    rewriter.eraseOp(op);
    return success();
  }

private:
  const llvm::DenseSet<Operation *> &broadcast;
};

// Takes the memref.dims of the buffers outside `op` out of it: its tasks may
// name only a slice of them, whose size is another one.
static void hoistSizes(mlir::dhir::ReplicateOp op) {
  SmallVector<memref::DimOp> dims;
  op.getRegion().walk([&](memref::DimOp dim) {
    if (mlir::dhir::isSizeFromOutside(dim, op))
      dims.push_back(dim);
  });
  for (memref::DimOp dim : dims) {
    if (std::optional<int64_t> index = dim.getConstantIndex()) {
      OpBuilder builder(op);
      dim.getIndexMutable().assign(
          builder.create<arith::ConstantIndexOp>(dim.getLoc(), *index));
    }
    dim->moveBefore(op);
  }
}

// Takes the buffers that the body of `op` does not write off its `writes`: a
// node would send rows of them that it may not even have received.
static void dropUnwrittenOutputs(mlir::dhir::ReplicateOp op) {
  SmallVector<mlir::dhir::BufferAccess> accesses;
  if (mlir::dhir::collectBufferAccesses(op, accesses))
    return; // checkReplicatedLoop reports it.
  SmallVector<Value> reads(op.getReads()), writes;
  for (Value out : op.getWrites()) {
    bool written = false, read = false;
    for (const mlir::dhir::BufferAccess &access : accesses)
      if (access.memref == out)
        (access.isWrite ? written : read) = true;
    if (written)
      writes.push_back(out);
    else if (read && !llvm::is_contained(reads, out))
      reads.push_back(out);
  }
  if (writes.size() == op.getWrites().size())
    return;
  op.getReadsMutable().assign(reads);
  op.getWritesMutable().assign(writes);
}

// Gives each dhir.replicate without a replicateID a new one, and rejects one
// that repeats an ID of its schedule: the tasks of both would be taken for
// those of one replicate, which run in parallel.
static LogicalResult checkReplicateIds(ModuleOp module) {
  int64_t nextId = nextRepId(module);
  module.walk([&](mlir::dhir::ReplicateOp op) {
    if (!op->hasAttr("replicateID"))
      op->setAttr("replicateID",
                  Builder(op.getContext()).getI64IntegerAttr(nextId++));
  });

  WalkResult result = module.walk([&](mlir::dhir::ScheduleOp schedule) {
    std::set<int64_t> used;
    schedule.walk([&](mlir::dhir::TaskOp task) {
      if (auto id = getSignlessIntValue(task->getAttr("repId")))
        used.insert(*id);
    });
    return schedule.walk([&](mlir::dhir::ReplicateOp op) {
      auto id = getSignlessIntValue(op->getAttr("replicateID"));
      if (!id || used.insert(*id).second)
        return WalkResult::advance();
      op.emitError("repeats the replicateID ")
          << *id << " of another dhir.replicate or dhir.task in its schedule";
      return WalkResult::interrupt();
    });
  });
  return failure(result.wasInterrupted());
}

namespace mlir {
namespace dhir {
#define GEN_PASS_DEF_LOWERREPLICATEOPPASS
#include "dialect/Passes.h.inc"
struct LowerReplicateOpPass
    : public mlir::dhir::impl::LowerReplicateOpPassBase<LowerReplicateOpPass> {
  using LowerReplicateOpPassBase::LowerReplicateOpPassBase;

  void runOnOperation() override {
    mlir::MLIRContext *context = &getContext();
    ModuleOp module = getOperation();

    // ConvertReplicateOp splits each dhir.replicate over the cluster's devices.
    // Check for them once here, rather than have each replicate fail to
    // legalize.
    bool hasReplicate =
        module.walk([](dhir::ReplicateOp) { return WalkResult::interrupt(); })
            .wasInterrupted();
    if (hasReplicate && failed(getTargetDevices(module)))
      return signalPassFailure();

    if (failed(checkReplicateIds(module)))
      return signalPassFailure();
    module.walk([](dhir::ReplicateOp op) {
      hoistSizes(op);
      dropUnwrittenOutputs(op);
    });

    // Decide this for all of them before lowering any: it depends on what the
    // other replicates access, including earlier ones in the same loop.
    llvm::DenseSet<Operation *> broadcast;
    module.walk([&](dhir::ReplicateOp op) {
      if (llvm::any_of(op.getWrites(), [&](Value out) {
            return dhir::doesOutputNeedBroadcast(op, out);
          }))
        broadcast.insert(op);
    });

    ConversionTarget target(getContext());

    target.addLegalDialect<mlir::arith::ArithDialect>();
    target.addLegalDialect<mlir::scf::SCFDialect>();
    target.addLegalDialect<mlir::affine::AffineDialect>();
    target.addLegalOp<mlir::dhir::TaskOp>();
    target.addIllegalOp<dhir::ReplicateOp>();
    target.addLegalOp<mlir::dhir::YieldOp>();
    target.addLegalDialect<mlir::memref::MemRefDialect>();

    RewritePatternSet patterns(context);
    patterns.add<ConvertReplicateOp>(context, broadcast);

    if (failed(applyPartialConversion(module, target, std::move(patterns))))
      signalPassFailure();
  }
};
} // namespace dhir
} // namespace mlir

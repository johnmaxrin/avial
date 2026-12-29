#include "conversions/lowerReplicateOp.h"

#include "analysis/arrayPartitionAnalysis.h"
#include "analysis/broadcastAnalysis.h"
#include "includes/clusterConfig.h"
#include "includes/dhirDialect.h"
#include "includes/dhirOps.h"
#include "includes/taskBuilder.h"
#include "includes/workSplit.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"

#include <cmath>
#include <functional>
#include <set>

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_LOWERREPLICATEOPPASS
#include "dialect/Passes.h.inc"

namespace {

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
// row that the loop's index picks, and, if the loop's bounds are constant, that
// the outputs have the rows `rows`, from its first to its last iteration. Of
// the iterations it only checks that they do not surely depend on each other:
// affine-to-dhir has shown that those of its loops do not, and in the input
// that is up to the user. `accesses` receives what the body accesses.
static LogicalResult
checkReplicatedLoop(mlir::dhir::ReplicateOp op,
                    const mlir::dhir::ReplicatedLoop &loop,
                    std::optional<std::pair<int64_t, int64_t>> rows,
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
    if (!rows)
      continue;
    auto [firstRow, lastRow] = *rows;
    if (firstRow < 0 || mayLackRow(loop.iv, lastRow, access.memref, accesses))
      return access.op->emitOpError(
                 "in a dhir.replicate writes a buffer that may not have a row "
                 "for every iteration of the replicated loop (")
             << firstRow << " to " << lastRow
             << "), so the nodes would send memory outside it";
    for (const mlir::dhir::BufferAccess &other : accesses)
      if (mlir::dhir::surelyDepends(loop, firstRow, lastRow, access, other))
        return other.op->emitOpError(
            "in a dhir.replicate accesses an element that another iteration "
            "of the replicated loop writes; its iterations must be "
            "independent");
  }
  return success();
}

// A node's share of a replicated loop: its iterations are those of the loop in
// [start, end), index attributes if the loop's bounds are constant. `end` is
// just after the last iteration then; otherwise it is a multiple of the step
// after `start`, which may be past the loop's upper bound.
struct NodeShare {
  OpFoldResult start, end;
  mlir::TargetDeviceSpecAttr device;
  int deviceIndex;
};

// Computes the nodes' shares of a loop whose bounds are only known when the
// program runs, by the devices' costs. Rounding differs from that of
// computeCostBasedChunks, so the same range may be split in another way there.
// A node may get no iterations; its end is then its start. The shares may
// depend only on the loop's bounds and step and the devices: see
// ReplicatedLoop.
static SmallVector<NodeShare>
computeSharesAtRunTime(OpBuilder &b, Location loc,
                       ArrayRef<mlir::TargetDeviceSpecAttr> devices,
                       const mlir::dhir::ReplicatedLoop &loop) {
  // Devices 0 to i together get `cumulative[i]` / `total` of the iterations,
  // rounded to a multiple of 2^-20 unless all costs are equal.
  SmallVector<double> weights;
  for (mlir::TargetDeviceSpecAttr device : devices) {
    auto cost = dyn_cast_or_null<FloatAttr>(getDeviceAttribute(device, "cost"));
    weights.push_back(cost ? 1.0 / cost.getValueAsDouble() : 1.0);
  }
  int64_t total = devices.size();
  SmallVector<int64_t> cumulative;
  if (llvm::all_equal(weights)) {
    llvm::append_range(cumulative, llvm::seq_inclusive<int64_t>(1, total));
  } else {
    total = int64_t(1) << 20;
    double sum = 0.0;
    for (double weight : weights)
      sum += weight;
    double upToHere = 0.0;
    for (double weight : weights) {
      upToHere += weight;
      cumulative.push_back(std::llround(upToHere / sum * total));
    }
    cumulative.back() = total;
  }

  auto constant = [&](int64_t value) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, value);
  };
  Value lb = getValueOrCreateConstantIndexOp(b, loc, loop.lb);
  Value ub = getValueOrCreateConstantIndexOp(b, loc, loop.ub);
  Value length = b.create<arith::MaxSIOp>(
      loc, b.create<arith::SubIOp>(loc, ub, lb), constant(0));
  Value iterations = length;
  if (loop.step != 1)
    iterations = b.create<arith::CeilDivUIOp>(loc, length, constant(loop.step));

  SmallVector<NodeShare> shares;
  Value start = lb;
  for (auto [index, device] : llvm::enumerate(devices)) {
    // The iterations up to this device's last one, rounded to the nearest.
    Value upToHere = iterations;
    if (cumulative[index] != total) {
      upToHere =
          b.create<arith::MulIOp>(loc, iterations, constant(cumulative[index]));
      upToHere = b.create<arith::AddIOp>(loc, upToHere, constant(total / 2));
      upToHere = b.create<arith::DivUIOp>(loc, upToHere, constant(total));
    }
    if (loop.step != 1)
      upToHere = b.create<arith::MulIOp>(loc, upToHere, constant(loop.step));
    Value end = b.create<arith::AddIOp>(loc, lb, upToHere);
    shares.push_back({start, end, device, static_cast<int>(index)});
    start = end;
  }
  return shares;
}

// The rows of `buffer` that the iterations [start, end) of a loop pick, as far
// as the buffer has them, and the first of them. A loop may run past the end of
// a buffer (or start before it) under a condition that keeps its body off the
// buffer there.
static std::pair<Value, Value> makeRowsAtRunTime(OpBuilder &b, Location loc,
                                                 Value buffer,
                                                 const NodeShare &share) {
  auto type = cast<MemRefType>(buffer.getType());
  Value rows = b.create<memref::DimOp>(loc, buffer, 0);
  auto clamp = [&](OpFoldResult row) -> Value {
    Value v = getValueOrCreateConstantIndexOp(b, loc, row);
    v = b.create<arith::MaxSIOp>(loc, v,
                                 b.create<arith::ConstantIndexOp>(loc, 0));
    return b.create<arith::MinSIOp>(loc, v, rows);
  };
  Value first = clamp(share.start);
  Value count = b.create<arith::SubIOp>(loc, clamp(share.end), first);

  SmallVector<OpFoldResult> offsets(type.getRank(), b.getIndexAttr(0));
  SmallVector<OpFoldResult> strides(type.getRank(), b.getIndexAttr(1));
  SmallVector<OpFoldResult> sizes = memref::getMixedSizes(b, loc, buffer);
  offsets[0] = first;
  sizes[0] = count;
  return {b.create<memref::SubViewOp>(loc, buffer, offsets, sizes, strides),
          first};
}

// The OutputNeeds of each of a replicate's `writes`.
using OutputNeedsMap =
    llvm::DenseMap<Operation *, SmallVector<mlir::dhir::OutputNeeds>>;

// Tells dhir-to-mpi what to send of the outputs of `task`, the share of the
// device `device`.
static void setCommunication(mlir::dhir::TaskOp task, int device,
                             ArrayRef<mlir::dhir::OutputNeeds> needs) {
  SmallVector<int64_t> local, toAllNodes, deferred, messages;
  for (auto [i, output] : llvm::enumerate(needs)) {
    int64_t index = i;
    if (output.everyNode)
      toAllNodes.push_back(index);
    else if (!output.nodeZero)
      local.push_back(index);
    if (output.afterLoop && (output.everyNode || output.nodeZero))
      deferred.push_back(index);
    for (const mlir::dhir::RowMessage &message : output.messages)
      if (message.from == device)
        messages.append({index, message.to, message.start, message.end});
  }
  Builder b(task.getContext());
  auto set = [&](StringRef name, ArrayRef<int64_t> values) {
    if (!values.empty())
      task->setAttr(name, b.getDenseI64ArrayAttr(values));
  };
  // needBroadcast stands for all outputs.
  bool all = !needs.empty() && toAllNodes.size() == needs.size();
  task->setAttr("needBroadcast", b.getBoolAttr(all));
  if (!all)
    set("broadcastOutputs", toAllNodes);
  set("localOutputs", local);
  set("deferredOutputs", deferred);
  set("sendRows", messages);
}

struct ConvertReplicateOp
    : public OpConversionPattern<mlir::dhir::ReplicateOp> {
  // `needs` has, for each replicate, which nodes need its outputs.
  ConvertReplicateOp(MLIRContext *context, const OutputNeedsMap &needs)
      : OpConversionPattern(context), needs(needs) {}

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
          "dhir.replicate: the loop's step must be a constant, and its bounds "
          "constants or the index values of an scf.for");
    for (OpFoldResult bound : {loop->lb, loop->ub})
      if (auto value = dyn_cast<Value>(bound);
          value && !mlir::dhir::isFromOutside(value, op))
        return outerLoop->emitError("dhir.replicate: the loop's bounds must be "
                                    "known before the dhir.replicate");

    // The first and the last row, if the bounds are constant.
    std::optional<std::pair<int64_t, int64_t>> rows;
    llvm::SmallVector<NodeShare> shares;
    Location loc = op.getLoc();
    if (loop->hasConstantBounds()) {
      int64_t lb = *getConstantIntValue(loop->lb);
      auto chunksOr = computeCostBasedChunks(
          op, *devicesOr, lb, *getConstantIntValue(loop->ub), loop->step);
      if (failed(chunksOr))
        return failure();
      rows = {lb, chunksOr->back().end - 1};
      for (const DeviceChunk &c : *chunksOr)
        shares.push_back({rewriter.getIndexAttr(c.start),
                          rewriter.getIndexAttr(c.end), c.device,
                          c.deviceIndex});
    } else if (loop->step <= 0) {
      return op.emitError("cannot partition a loop whose step is not positive");
    }
    llvm::SmallVector<mlir::dhir::BufferAccess> accesses;
    if (failed(checkReplicatedLoop(op, *loop, rows, accesses)))
      return failure();

    llvm::SmallVector<mlir::Value> insVec(op.getReads().begin(),
                                          op.getReads().end());
    llvm::SmallVector<mlir::Value> outsVec(op.getWrites().begin(),
                                           op.getWrites().end());

    // A task's operand is the node's rows of a buffer if the body uses the
    // buffer only to load and store the row the loop's index picks, and
    // otherwise the whole buffer, as for an input that may not have all of
    // these rows. The body keeps the loop's own indices, except in the first
    // subscript of the former. Rows that are only known at run time are limited
    // to those the buffer has.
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
      if (usesOnlyOwnRow(memref) &&
          (!rows ||
           (rows->first >= 0 &&
            mlir::dhir::hasRow(loop->iv, rows->second, memref, accesses))))
        sliced.insert(memref);
    for (Value memref : outsVec) {
      if (usesOnlyOwnRow(memref))
        sliced.insert(memref);
      else if (memref.getDefiningOp<memref::SubViewOp>())
        // dhir-to-mpi would take the subview for the rows a task wrote.
        return op.emitError("dhir.replicate: cannot split a loop that writes a "
                            "memref.subview and uses other rows of it than "
                            "the ones its index picks");
      else if (!rows && hasAffineAccess)
        return op.emitError("dhir.replicate: cannot split a loop whose bounds "
                            "are not constant before its affine loads and "
                            "stores are lowered (lower-affine)");
      else if (!rows)
        // The task's outRanges could not say which rows it wrote.
        return op.emitError("dhir.replicate: cannot split a loop whose bounds "
                            "are not constant and that uses other rows of a "
                            "buffer it writes than the ones its index picks");
    }

    // Becomes the tasks' repId, which dhir.task verifies the same way.
    // checkReplicateIds has given every replicate an ID.
    Attribute id = op->getAttr("replicateID");
    if (!id || !getSignlessIntValue(id))
      return op.emitError()
             << "needs a signless integer or index 'replicateID', not " << id;
    auto repIdAttr = cast<IntegerAttr>(id);

    rewriter.setInsertionPoint(op);
    if (!rows)
      shares = computeSharesAtRunTime(rewriter, loc, *devicesOr, *loop);

    for (const NodeShare &share : shares) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(op);

      IRMapping mapping;
      TaskSpec spec;
      spec.device = share.device;
      if (rows) {
        spec.outStart = *getConstantIntValue(share.start);
        spec.outEnd = *getConstantIntValue(share.end);
      } else {
        // outRanges cannot name the rows. Every output is a slice of just the
        // rows to send.
        spec.partitioned = false;
      }
      spec.repId = repIdAttr;
      spec.name = std::to_string(share.deviceIndex);

      // The slices, as the body names them, and the row each starts at.
      llvm::DenseMap<Value, OpFoldResult> slices;
      auto addOperands = [&](ArrayRef<Value> buffers,
                             SmallVectorImpl<Value> &operands) {
        for (Value buffer : buffers) {
          Value operand = buffer;
          if (sliced.contains(buffer) && rows) {
            FailureOr<Value> slice =
                makeSliceAlongDim(rewriter, loc, buffer, 0, spec.outStart,
                                  spec.outEnd - spec.outStart);
            if (failed(slice))
              return failure();
            operand = *slice;
            slices[operand] = share.start;
          } else if (sliced.contains(buffer)) {
            Value first;
            std::tie(operand, first) =
                makeRowsAtRunTime(rewriter, loc, buffer, share);
            slices[operand] = first;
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
      setCommunication(task, share.deviceIndex, needs.find(op)->second);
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
        Value lbV = getValueOrCreateConstantIndexOp(rewriter, loc, share.start);
        Value ubV = getValueOrCreateConstantIndexOp(rewriter, loc, share.end);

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

          // The slices of a share that starts at row 0 start there as well.
          if (slices.empty() || isConstantIntValue(share.start, 0))
            continue;
          rewriter.setInsertionPointToStart(par.getBody());
          // The row of a slice, by the row the slice starts at.
          llvm::DenseMap<Value, Value> rowFrom;
          auto rowIn = [&](Value slice) {
            OpFoldResult start = slices.lookup(slice);
            Value first = start == share.start ? lbV : cast<Value>(start);
            Value &row = rowFrom[first];
            if (!row)
              row = rewriter.create<arith::SubIOp>(loc, index, first);
            return row;
          };
          par.getBody()->walk([&](Operation *access) {
            if (auto load = dyn_cast<memref::LoadOp>(access)) {
              if (slices.contains(load.getMemRef()))
                load.getIndicesMutable()[0].set(rowIn(load.getMemRef()));
            } else if (auto store = dyn_cast<memref::StoreOp>(access)) {
              if (slices.contains(store.getMemRef()))
                store.getIndicesMutable()[0].set(rowIn(store.getMemRef()));
            }
          });
        }
      }
    }

    rewriter.eraseOp(op);
    return success();
  }

private:
  const OutputNeedsMap &needs;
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

// Takes the computation of the replicated loop's bounds, unless they are
// constant, out of `op`, whose tasks each need their own part of the range. A
// bound of an affine.for is lowered to ops in front of the loop.
static void hoistBounds(mlir::dhir::ReplicateOp op) {
  std::optional<mlir::dhir::ReplicatedLoop> loop =
      mlir::dhir::getReplicatedLoop(op);
  if (!loop)
    return;
  std::function<void(Value)> hoist = [&](Value value) {
    Operation *def = value.getDefiningOp();
    if (!def || mlir::dhir::isFromOutside(value, op) ||
        def->getNumRegions() != 0 || !isMemoryEffectFree(def))
      return;
    for (Value operand : def->getOperands())
      hoist(operand);
    if (llvm::all_of(def->getOperands(), [&](Value operand) {
          return mlir::dhir::isFromOutside(operand, op);
        }))
      def->moveBefore(op);
  };
  for (OpFoldResult bound : {loop->lb, loop->ub})
    if (auto value = dyn_cast<Value>(bound))
      hoist(value);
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
    SmallVector<TargetDeviceSpecAttr> devices;
    if (hasReplicate) {
      auto devicesOr = getTargetDevices(module);
      if (failed(devicesOr))
        return signalPassFailure();
      devices = *devicesOr;
    }

    if (failed(checkReplicateIds(module)))
      return signalPassFailure();
    module.walk([](dhir::ReplicateOp op) {
      hoistSizes(op);
      hoistBounds(op);
      dropUnwrittenOutputs(op);
    });

    // Decide this for all of them before lowering any: it depends on what the
    // other replicates access, including earlier ones in the same loop.
    OutputNeedsMap needs;
    module.walk([&](dhir::ReplicateOp op) {
      needs[op] = llvm::map_to_vector(op.getWrites(), [&](Value out) {
        return dhir::getOutputNeeds(op, out, devices);
      });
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
    patterns.add<ConvertReplicateOp>(context, needs);

    if (failed(applyPartialConversion(module, target, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace dhir
} // namespace mlir

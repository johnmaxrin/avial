#include "includes/taskBuilder.h"
#include "includes/clusterConfig.h"
#include "analysis/reduction.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"

using namespace mlir;

int64_t nextRepId(Operation *root) {
  int64_t maxId = 0, count = 0;
  SmallVector<int64_t> occupied;
  root->walk([&](Operation *op) {
    ++count;
    StringRef key;
    if (isa<dhir::TaskOp>(op))
      key = "repId";
    else if (isa<dhir::ReplicateOp>(op))
      key = "replicateID";
    else
      return;
    if (auto id = getSignlessIntValue(op->getAttr(key)); id && *id > 0) {
      maxId = std::max(maxId, *id);
      occupied.push_back(*id);
    }
  });
  // Each new ID represents at least one original operation. Reserve room
  // for the caller's post-increments even when a checkpoint uses INT64_MAX.
  if (maxId < INT64_MAX - count)
    return maxId + 1;
  llvm::sort(occupied);
  int64_t first = 1;
  for (int64_t id : occupied) {
    if (id - first >= count)
      break;
    first = id + 1;
  }
  return first;
}

FailureOr<Value> makeSliceAlongDim(RewriterBase &rw, Location loc, Value v,
                                   int64_t dim, int64_t start, int64_t size) {
  auto type = dyn_cast<MemRefType>(v.getType());
  if (!type)
    return emitError(loc) << "cannot slice a value of type " << v.getType()
                          << ", which is not a memref";
  if (dim < 0 || dim >= type.getRank())
    return emitError(loc) << "cannot slice dimension " << dim << " of " << type;
  if (start < 0 || size < 0 || start > INT64_MAX - size)
    return emitError(loc) << "invalid slice origin " << start << " or size "
                          << size;
  if (!type.isDynamicDim(dim) && start + size > type.getDimSize(dim))
    return emitError(loc) << "cannot slice [" << start << ", " << start + size
                          << ") of dimension " << dim << " of " << type;

  SmallVector<OpFoldResult> offsets, sizes, strides;
  for (int64_t d = 0; d < type.getRank(); ++d) {
    strides.push_back(rw.getIndexAttr(1));
    if (d == dim) {
      offsets.push_back(rw.getIndexAttr(start));
      sizes.push_back(rw.getIndexAttr(size));
    } else {
      offsets.push_back(rw.getIndexAttr(0));
      if (type.isDynamicDim(d))
        sizes.push_back(
            OpFoldResult(rw.create<memref::DimOp>(loc, v, d).getResult()));
      else
        sizes.push_back(rw.getIndexAttr(type.getDimSize(d)));
    }
  }
  return Value(rw.create<memref::SubViewOp>(loc, v, offsets, sizes, strides));
}

FailureOr<TaskSpec> TaskSpec::forReplicate(dhir::ReplicateOp op,
                                           bool axisGroup) {
  Attribute attr = op->getAttr("replicateID");
  auto id = getSignlessIntValue(attr);
  if (!id)
    return op.emitError()
           << "needs a signless integer or index 'replicateID', not " << attr;
  TaskSpec spec;
  spec.repId = cast<IntegerAttr>(attr);
  if (axisGroup) {
    if (*id < 0)
      return op.emitError("shardGroup requires a nonnegative replicateID");
    if (op.getWrites().empty())
      return op.emitError("an axis group requires an output");
    spec.group = *id;
  }
  llvm::append_range(spec.bases, op.getWrites());
  // Only source-selected placements waive immediate publication. The
  // schedule still has to satisfy all actual reads and caller-visible exits.
  auto floor = op->hasAttr("forceBroadcast") ? dhir::OutputDelivery::EveryNode
               : op->hasAttr("dhir.infer_delivery")
                   ? dhir::OutputDelivery::Local
                   : dhir::OutputDelivery::NodeZero;
  spec.delivery.assign(spec.bases.size(), floor);
  return spec;
}

FailureOr<dhir::TaskOp> createTaskShell(RewriterBase &rw, Location loc,
                                        const TaskSpec &s) {
  if (!s.device || !getSignlessIntValue(s.repId))
    return emitError(loc,
                     "task construction requires a device and replication ID");
  if (s.delivery.size() != s.writes.size() || s.bases.size() != s.writes.size())
    return emitError(loc, "expected a base and delivery for every task output");
  if (!s.rangeOperands.empty() &&
      (s.rangeOperands.size() != 2 || !s.group || s.outStart || s.outEnd))
    return emitError(
        loc,
        "runtime task intervals require two endpoints and zero placeholders");
  if (s.group ? s.outputPartitionDims.size() != s.writes.size()
              : (!s.outputPartitionDims.empty() || !s.partials.empty() ||
                 s.stencil))
    return emitError(loc, "inconsistent task partition descriptors");
  auto task = rw.create<dhir::TaskOp>(
      loc, dhir::TaskRefType::get(rw.getContext()), s.device,
      ValueRange(s.reads), ValueRange(s.writes),
      rw.getDenseI64ArrayAttr({s.outStart, s.outEnd}), ValueRange(s.bases),
      ValueRange(s.rangeOperands));
  if (!s.outputPartitionDims.empty())
    task->setAttr("outputPartitionDims",
                  rw.getDenseI64ArrayAttr(s.outputPartitionDims));

  if (s.group)
    task->setAttr("shardGroup", rw.getI64IntegerAttr(*s.group));
  if (!s.partials.empty()) {
    SmallVector<int64_t> slots;
    SmallVector<Attribute> kinds;
    for (auto partial : s.partials) {
      slots.push_back(partial.slot);
      kinds.push_back(rw.getStringAttr(dhir::reductionName(partial.kind)));
    }
    task->setAttr("partialReduce", rw.getDenseI64ArrayAttr(slots));
    task->setAttr("partialReduceKinds", rw.getArrayAttr(kinds));
  }
  if (s.stencil) {
    task->setAttr("stencil", rw.getUnitAttr());
    task->setAttr("stencilPartitionDim", rw.getI64IntegerAttr(s.stencil->axis));
    task->setAttr("haloLeft", rw.getI64IntegerAttr(s.stencil->left));
    task->setAttr("haloRight", rw.getI64IntegerAttr(s.stencil->right));
  }
  task->setAttr("name", rw.getStringAttr(s.name));
  SmallVector<int64_t> local, broadcast;
  for (auto [i, need] : llvm::enumerate(s.delivery)) {
    if (need == dhir::OutputDelivery::Local)
      local.push_back(i);
    else if (need == dhir::OutputDelivery::EveryNode)
      broadcast.push_back(i);
  }
  bool all =
      !broadcast.empty() && local.size() + broadcast.size() == s.writes.size();
  task->setAttr("needBroadcast", rw.getBoolAttr(all));
  if (!local.empty())
    task->setAttr("localOutputs", rw.getDenseI64ArrayAttr(local));
  if (!all && !broadcast.empty())
    task->setAttr("broadcastOutputs", rw.getDenseI64ArrayAttr(broadcast));
  task->setAttr("repId", s.repId);
  if (s.partitioned)
    task->setAttr("partitioned", rw.getBoolAttr(*s.partitioned));

  OpBuilder::InsertionGuard guard(rw);
  Block *blk = &task.getRegion().front();
  rw.setInsertionPointToEnd(blk);
  if (blk->empty() || !blk->back().hasTrait<OpTrait::IsTerminator>())
    rw.create<dhir::YieldOp>(rw.getUnknownLoc());
  return task;
}

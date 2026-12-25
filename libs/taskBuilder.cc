#include "includes/taskBuilder.h"
#include "includes/clusterConfig.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"

using namespace mlir;

int64_t nextRepId(Operation *root) {
  int64_t maxId = 0;
  root->walk([&](Operation *op) {
    StringRef key;
    if (isa<dhir::TaskOp>(op))
      key = "repId";
    else if (isa<dhir::ReplicateOp>(op))
      key = "replicateID";
    else
      return;
    if (std::optional<int64_t> id = getSignlessIntValue(op->getAttr(key)))
      maxId = std::max<int64_t>(maxId, *id);
  });
  return maxId + 1;
}

FailureOr<Value> makeSliceAlongDim(RewriterBase &rw, Location loc, Value v,
                                   int64_t dim, int64_t start, int64_t size) {
  auto type = dyn_cast<MemRefType>(v.getType());
  if (!type)
    return emitError(loc) << "cannot slice a value of type " << v.getType()
                          << ", which is not a memref";
  if (dim < 0 || dim >= type.getRank())
    return emitError(loc) << "cannot slice dimension " << dim << " of " << type;
  if (start < 0 || size < 0 ||
      (!type.isDynamicDim(dim) && start + size > type.getDimSize(dim)))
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

dhir::TaskOp createTaskShell(RewriterBase &rw, Location loc,
                             const TaskSpec &s) {
  auto task = rw.create<dhir::TaskOp>(
      loc, dhir::TaskRefType::get(rw.getContext()), s.device,
      ValueRange(s.reads), ValueRange(s.writes),
      rw.getDenseI64ArrayAttr({s.outStart, s.outEnd}), ValueRange(s.bases),
      ValueRange(s.rangeOperands));
  if (!s.outputPartitionDims.empty())
    task->setAttr("outputPartitionDims",
                  rw.getDenseI64ArrayAttr(s.outputPartitionDims));

  task->setAttr("name", rw.getStringAttr(s.name));
  assert(s.delivery.size() == s.writes.size());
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
  task->setAttr("repId", s.repId ? s.repId : rw.getI64IntegerAttr(0));
  if (s.partitioned)
    task->setAttr("partitioned", rw.getBoolAttr(*s.partitioned));

  OpBuilder::InsertionGuard guard(rw);
  Block *blk = &task.getRegion().front();
  rw.setInsertionPointToEnd(blk);
  if (blk->empty() || !blk->back().hasTrait<OpTrait::IsTerminator>())
    rw.create<dhir::YieldOp>(rw.getUnknownLoc());
  return task;
}

#include "analysis/reductionCompletion.h"

#include "analysis/depGraph.h"
#include "analysis/reduction.h"
#include "includes/clusterConfig.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"

namespace mlir::dhir {
namespace {
// Only a complete initialization in the task entry block can establish a
// partial, even for an empty work interval. Updates may be conditional, but
// every accumulator load must belong to an exact update after initialization.
LogicalResult checkPartial(TaskOp task, unsigned output, bool seeded,
                           IntegerReductionKind kind,
                           ArrayRef<BufferAccess> accesses,
                           const DependencyGraph &graph, AliasAnalysis &aliases,
                           DenseSet<Operation *> &allowed) {
  Value scratch = task.getOutputs()[output];
  Value destination = task.getActualBuffer()[output];
  auto type = cast<MemRefType>(scratch.getType());
  auto identity =
      reductionIdentity(kind, cast<IntegerType>(type.getElementType()));
  Block &body = task.getBody().front();
  Operation *initialization = nullptr;
  DenseSet<Operation *> accumulators;
  SmallVector<Operation *> reads;
  for (const auto &access : accesses) {
    Operation *op = access.op;
    Value buffer = resolveTaskOperand(task, access.memref);
    if (buffer != scratch) {
      if (auto copy = dyn_cast<memref::CopyOp>(op);
          seeded && copy && buffer == destination &&
          resolveTaskOperand(task, copy.getTarget()) == scratch)
        continue;
      if (!disjointStorage(aliases, uniqueBufferBase(destination),
                           uniqueBufferBase(buffer))
               .isProven() &&
          !graph.provesDisjoint(task, destination, buffer))
        return op->emitOpError(
            "unproved separation from reduction destination");
      continue;
    }
    allowed.insert(op);
    if (!access.isWrite) {
      if (!initialization ||
          !initialization->isBeforeInBlock(body.findAncestorOpInBlock(*op)))
        return op->emitOpError("reduction partial read before initialization");
      reads.push_back(op);
      continue;
    }
    if (!initialization) {
      if (seeded) {
        if (auto copy = dyn_cast<memref::CopyOp>(op);
            copy && resolveTaskOperand(task, copy.getSource()) == destination)
          initialization = op;
      } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
        Attribute value;
        if (matchPattern(store.getValue(), m_Constant(&value)) &&
            value == identity)
          initialization = fullStoreDomain(store);
      }
      if (!initialization || initialization->getBlock() != &body)
        return task.emitOpError()
               << "output " << output
               << (seeded ? " requires a complete reduction seed copy"
                          : " requires a complete reduction identity fill");
      continue;
    }
    auto store = dyn_cast<memref::StoreOp>(op);
    auto update = store ? matchIntegerReduction(store, &aliases) : std::nullopt;
    if (!update || update->kind != kind ||
        !initialization->isBeforeInBlock(body.findAncestorOpInBlock(*op)))
      return op->emitOpError("cannot prove the declared reduction update");
    // The per-node partial is shared by local workers. Only serial updates
    // reach it. A parallel tile must instead accumulate on its own storage.
    for (auto *p = op->getParentOp(); p != task; p = p->getParentOp())
      if (!isa<scf::ForOp, scf::IfOp>(p))
        return op->emitOpError("unproved parallel reduction update");
    accumulators.insert(update->accumulator);
  }
  if (!initialization)
    return task.emitOpError("missing reduction initialization");
  for (Operation *read : reads)
    if (!accumulators.contains(read))
      return read->emitOpError("unmatched read of a reduction partial");
  return success();
}
} // namespace

FailureOr<ReductionCompletion>
planReductionCompletion(const DependencyGraph &graph, const TaskOpInfo &leader,
                        unsigned output, const ShardAccesses &accesses,
                        AliasAnalysis &aliases) {
  auto members = graph.shards(leader);
  auto devices = getTargetDevices(leader.op);
  if (failed(devices))
    return failure();
  auto task = cast<TaskOp>(leader.op);
  auto indices =
      task->getAttrOfType<DenseI64ArrayAttr>("partialReduce").asArrayRef();
  auto names = task->getAttrOfType<ArrayAttr>("partialReduceKinds");
  auto slot = llvm::find(indices, output);
  if (slot == indices.end())
    return task.emitOpError("missing reduction descriptor for output");
  auto name = cast<StringAttr>(names[slot - indices.begin()]).getValue();
  auto kind = name == "legacy_sum" ? std::optional(IntegerReductionKind::Add)
                                   : parseReductionKind(name);
  auto type = cast<MemRefType>(leader.writes[output].getType());
  if (!kind || !type.getElementType().isSignlessInteger())
    return task.emitOpError(
        "reduction completion requires an exact integer combiner");
  if (members.size() != devices->size())
    return task.emitOpError("missing reduction owner");

  Value destination = leader.actualBuffer[output];
  if (!uniqueBufferBase(destination) ||
      destination.getDefiningOp<memref::SubViewOp>())
    return task.emitOpError("unproved reduction destination storage");
  for (auto [i, other] : llvm::enumerate(leader.actualBuffer))
    if (i != output &&
        !disjointStorage(aliases, uniqueBufferBase(destination),
                         uniqueBufferBase(other))
             .isProven() &&
        !graph.provesDisjoint(task, destination, other))
      return task.emitOpError("unproved separation of reduction outputs");
  ReductionCompletion result{*kind, {}};
  DenseSet<Operation *> allowed;
  for (auto [node, device] : llvm::enumerate(*devices)) {
    const auto *member = graph.owner(leader, device);
    if (!member)
      return task.emitOpError("missing reduction owner");
    auto shard = cast<TaskOp>(member->op);
    Value scratch = member->writes[output];
    if (llvm::count(shard->getOperands(), scratch) != 1)
      return shard.emitOpError(
          "reduction storage must be private to one output");
    if (failed(checkPartial(shard, output, node == 0, *kind,
                            accesses.find(shard)->second, graph, aliases,
                            allowed)))
      return failure();
    result.partials.push_back(scratch);
    allowed.insert(shard);
  }
  // Generated owners may share a single allocation SSA value because each
  // executes on a different node. No handle may escape to another consumer.
  DenseSet<Value> checked;
  auto isolated = [&](Value value) {
    if (!checked.insert(value).second)
      return true;
    for (Operation *user : value.getUsers()) {
      if (allowed.contains(user) || isa<memref::DimOp>(user))
        continue;
      if (isa<memref::DeallocOp>(user) &&
          user->getBlock() == members.back().op->getBlock() &&
          members.back().op->isBeforeInBlock(user))
        continue;
      return false;
    }
    return true;
  };
  for (auto &member : members) {
    auto shard = cast<TaskOp>(member.op);
    Block &body = shard.getBody().front();
    if (!isolated(member.writes[output]) ||
        (body.getNumArguments() &&
         !isolated(body.getArgument(shard.getInputs().size() + output))))
      return shard.emitOpError(
          "escaping or prematurely released reduction partial");
  }
  return result;
}
} // namespace mlir::dhir

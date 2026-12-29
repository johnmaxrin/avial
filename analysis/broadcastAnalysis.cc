#include "analysis/broadcastAnalysis.h"

#include "analysis/bodyWrites.h"
#include "includes/memrefLayout.h"
#include "includes/workSplit.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

#include <algorithm>
#include <map>

namespace mlir {
namespace dhir {

std::optional<ReplicatedLoop> getReplicatedLoop(ReplicateOp op) {
  for (Operation &inner : op.getRegion().front().without_terminator()) {
    if (auto loop = dyn_cast<affine::AffineForOp>(inner)) {
      if (!loop.hasConstantBounds())
        return std::nullopt;
      Builder b(loop.getContext());
      return ReplicatedLoop{
          loop.getInductionVar(), b.getIndexAttr(loop.getConstantLowerBound()),
          b.getIndexAttr(loop.getConstantUpperBound()), loop.getStepAsInt()};
    }
    if (auto loop = dyn_cast<scf::ForOp>(inner)) {
      auto step = getConstantIntValue(loop.getStep());
      if (!step)
        return std::nullopt;
      auto getBound = [&](Value bound) -> OpFoldResult {
        if (auto constant = getConstantIntValue(bound))
          return Builder(loop.getContext()).getIndexAttr(*constant);
        return bound.getType().isIndex() ? bound : Value();
      };
      OpFoldResult lb = getBound(loop.getLowerBound());
      OpFoldResult ub = getBound(loop.getUpperBound());
      if (!lb || !ub)
        return std::nullopt;
      return ReplicatedLoop{loop.getInductionVar(), lb, ub, *step};
    }
  }
  return std::nullopt;
}

Value getRowIndex(Operation *op, Value memref) {
  auto fromMap = [](AffineMap map, OperandRange operands) -> Value {
    if (map.getNumResults() == 0)
      return nullptr;
    if (auto d = dyn_cast<AffineDimExpr>(map.getResult(0)))
      return operands[d.getPosition()];
    if (auto s = dyn_cast<AffineSymbolExpr>(map.getResult(0)))
      return operands[map.getNumDims() + s.getPosition()];
    return nullptr;
  };
  auto first = [](OperandRange indices) -> Value {
    return indices.empty() ? Value() : indices.front();
  };
  if (auto load = dyn_cast<affine::AffineLoadOp>(op))
    if (load.getMemRef() == memref)
      return fromMap(load.getAffineMap(), load.getMapOperands());
  if (auto store = dyn_cast<affine::AffineStoreOp>(op))
    if (store.getMemRef() == memref)
      return fromMap(store.getAffineMap(), store.getMapOperands());
  if (auto load = dyn_cast<memref::LoadOp>(op))
    if (load.getMemRef() == memref)
      return first(load.getIndices());
  if (auto store = dyn_cast<memref::StoreOp>(op))
    if (store.getMemRef() == memref)
      return first(store.getIndices());
  return nullptr;
}

bool mayAlias(Value v, ArrayRef<Value> bases) {
  SmallVector<Value> vBases;
  if (!collectUnderlyingMemRefs(v, vBases))
    return true;
  return llvm::any_of(vBases,
                      [&](Value b) { return llvm::is_contained(bases, b); });
}

static bool usesBuffer(Operation *op, ArrayRef<Value> bases) {
  return llvm::any_of(op->getOperands(), [&](Value v) {
    return isa<BaseMemRefType>(v.getType()) && mayAlias(v, bases);
  });
}

// Whether two loops surely have the same bound. A value computed inside a loop
// is another one in each iteration, and the two may run in different ones.
static bool isSameBound(OpFoldResult a, OpFoldResult b) {
  if (a != b)
    return false;
  auto value = dyn_cast<Value>(a);
  if (!value)
    return true;
  for (Operation *p = value.getParentRegion()->getParentOp(); p;
       p = p->getParentOp())
    if (isa<LoopLikeOpInterface>(p))
      return false;
  return true;
}

// Whether each node surely gets the same iterations of both loops, so that it
// needs no rows of the other nodes to use in one what it wrote in the other.
// Relies on what ReplicatedLoop says about the shares.
static bool haveSameShares(const ReplicatedLoop &a, const ReplicatedLoop &b) {
  return isSameBound(a.lb, b.lb) && isSameBound(a.ub, b.ub) && a.step == b.step;
}

// The distance from `iv` to the row of `memref` that `op`, a load or store of
// it, accesses: c if the first subscript is iv + c. Nothing if it is anything
// else.
static std::optional<int64_t> getRowOffset(Operation *op, Value memref,
                                           Value iv) {
  int64_t offset = 0;
  Value row = getRowIndex(op, memref);
  if (!row) {
    // An affine subscript d0 + c.
    AffineMap map;
    ValueRange operands;
    if (auto load = dyn_cast<affine::AffineLoadOp>(op)) {
      if (load.getMemRef() != memref)
        return std::nullopt;
      map = load.getAffineMap();
      operands = load.getMapOperands();
    } else if (auto store = dyn_cast<affine::AffineStoreOp>(op)) {
      if (store.getMemRef() != memref)
        return std::nullopt;
      map = store.getAffineMap();
      operands = store.getMapOperands();
    }
    if (!map || map.getNumResults() == 0)
      return std::nullopt;
    // Affine expressions have their constant on the right.
    auto sum = dyn_cast<AffineBinaryOpExpr>(map.getResult(0));
    if (!sum || sum.getKind() != AffineExprKind::Add)
      return std::nullopt;
    auto constant = dyn_cast<AffineConstantExpr>(sum.getRHS());
    if (!constant)
      return std::nullopt;
    offset = constant.getValue();
    if (auto d = dyn_cast<AffineDimExpr>(sum.getLHS()))
      row = operands[d.getPosition()];
    else if (auto s = dyn_cast<AffineSymbolExpr>(sum.getLHS()))
      row = operands[map.getNumDims() + s.getPosition()];
    else
      return std::nullopt;
  }
  while (row != iv) {
    if (auto add = row.getDefiningOp<arith::AddIOp>()) {
      auto lhs = getConstantIntValue(add.getLhs());
      auto rhs = getConstantIntValue(add.getRhs());
      if (!lhs && !rhs)
        return std::nullopt;
      offset += rhs ? *rhs : *lhs;
      row = rhs ? add.getLhs() : add.getRhs();
    } else if (auto sub = row.getDefiningOp<arith::SubIOp>()) {
      auto rhs = getConstantIntValue(sub.getRhs());
      if (!rhs)
        return std::nullopt;
      offset -= *rhs;
      row = sub.getLhs();
    } else {
      return std::nullopt;
    }
  }
  return offset;
}

// The rows `user` accesses of a buffer it names `out`, as distances from the
// index of its loop: from the first to the last of them. Nothing if it accesses
// others, or reaches the buffer by another name.
static std::optional<std::pair<int64_t, int64_t>>
getRowOffsets(ReplicateOp user, Value iv, Value out, ArrayRef<Value> bases) {
  std::optional<std::pair<int64_t, int64_t>> offsets;
  WalkResult result = user.getRegion().walk([&](Operation *op) {
    if (!usesBuffer(op, bases))
      return WalkResult::advance();
    std::optional<int64_t> offset = getRowOffset(op, out, iv);
    if (!offset)
      return WalkResult::interrupt();
    if (!offsets)
      offsets = {*offset, *offset};
    offsets->first = std::min(offsets->first, *offset);
    offsets->second = std::max(offsets->second, *offset);
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return std::nullopt;
  // It does not use the buffer: no rows but its own.
  return offsets.value_or(std::make_pair<int64_t, int64_t>(0, 0));
}

// The rows of each device's share of `loop`, empty for one that gets none.
// Nothing if they are not known before the program runs.
static std::optional<SmallVector<std::pair<int64_t, int64_t>>>
getStaticShares(ReplicateOp op, const ReplicatedLoop &loop,
                ArrayRef<TargetDeviceSpecAttr> devices) {
  if (!loop.hasConstantBounds() || loop.step <= 0)
    return std::nullopt;
  int64_t lb = *getConstantIntValue(loop.lb);
  int64_t ub = *getConstantIntValue(loop.ub);
  if (lb >= ub)
    return std::nullopt;
  auto chunks = computeCostBasedChunks(op, devices, lb, ub, loop.step);
  if (failed(chunks))
    return std::nullopt;
  SmallVector<std::pair<int64_t, int64_t>> shares(devices.size(), {0, 0});
  for (const DeviceChunk &chunk : *chunks)
    shares[chunk.deviceIndex] = {chunk.start, chunk.end};
  return shares;
}

namespace {

// What a part of the program needs of the rows that a replicate wrote.
class RowNeeds {
public:
  // Every node needs all rows.
  bool all = false;

  // Node `to` needs the rows [start, end) of those that node `from` wrote. The
  // needs of several readers are sent as one range.
  void add(int from, int to, int64_t start, int64_t end) {
    auto [it, inserted] = rows.try_emplace({from, to}, start, end);
    if (inserted)
      return;
    it->second.first = std::min(it->second.first, start);
    it->second.second = std::max(it->second.second, end);
  }
  bool isNone() const { return !all && rows.empty(); }

  SmallVector<RowMessage> messages() const {
    SmallVector<RowMessage> result;
    for (const auto &[nodes, range] : rows)
      result.push_back({nodes.first, nodes.second, range.first, range.second});
    return result;
  }

private:
  // By sender and receiver, in this order.
  std::map<std::pair<int, int>, std::pair<int64_t, int64_t>> rows;
};

// Finds what is needed of one output of a replicate.
class OutputReaders {
public:
  OutputReaders(ReplicateOp producer, Value out,
                ArrayRef<TargetDeviceSpecAttr> devices)
      : producer(producer), out(out), devices(devices) {}

  OutputNeeds get();

private:
  void addReplicate(ReplicateOp user, RowNeeds &needs);
  bool isPrivate();
  bool canWaitForLoopEnd();

  ReplicateOp producer;
  Value out;
  ArrayRef<TargetDeviceSpecAttr> devices;
  Operation *scope = nullptr;
  Operation *loop = nullptr; // The outermost one around the producer
  SmallVector<Value> bases;  // What `out` may be
  std::optional<ReplicatedLoop> producerLoop;
  std::optional<SmallVector<std::pair<int64_t, int64_t>>> written;
};

} // namespace

// Adds the rows of the output that the nodes' shares of `user` use and other
// nodes wrote. Stores count as well as loads: a node sends whole rows
// afterwards, including the elements the loop did not write.
void OutputReaders::addReplicate(ReplicateOp user, RowNeeds &needs) {
  if (llvm::none_of(user->getOperands(),
                    [&](Value v) {
                      return isa<BaseMemRefType>(v.getType()) &&
                             mayAlias(v, bases);
                    }) &&
      !user.getRegion()
           .walk([&](Operation *op) {
             return usesBuffer(op, bases) ? WalkResult::interrupt()
                                          : WalkResult::advance();
           })
           .wasInterrupted())
    return;

  auto userLoop = getReplicatedLoop(user);
  auto offsets =
      userLoop ? getRowOffsets(user, userLoop->iv, out, bases) : std::nullopt;
  if (!offsets || !producerLoop) {
    needs.all = true;
    return;
  }
  bool ownRows = offsets->first == 0 && offsets->second == 0;
  if (ownRows && haveSameShares(*userLoop, *producerLoop))
    return;

  // Rows are sent by their position in the buffer, so they may have no gaps.
  auto type = dyn_cast<MemRefType>(out.getType());
  auto used =
      written ? getStaticShares(user, *userLoop, devices) : std::nullopt;
  if (!used || !type || type.getRank() == 0 ||
      getContiguity(type) != Contiguity::Contiguous) {
    needs.all = true;
    return;
  }
  for (auto [to, share] : llvm::enumerate(*used)) {
    if (share.first == share.second)
      continue;
    // With a step, this includes rows between those the node uses: if it writes
    // to the buffer, it sends these as well.
    int64_t first = share.first + offsets->first;
    int64_t end = share.second + offsets->second;
    for (auto [from, rows] : llvm::enumerate(*written)) {
      int64_t start = std::max(first, rows.first);
      int64_t stop = std::min(end, rows.second);
      if (from != to && start < stop)
        needs.add(from, to, start, stop);
    }
  }
}

// Whether the output is a buffer that the function allocates and that nothing
// outside it, and no op but a replicate, can see or write: then no node needs
// more of it than the replicates use.
bool OutputReaders::isPrivate() {
  for (Value base : bases)
    if (!isa_and_nonnull<memref::AllocOp, memref::AllocaOp>(
            base.getDefiningOp()))
      return false;
  SmallVector<Value> names(bases);
  for (size_t i = 0; i < names.size(); ++i) {
    for (OpOperand &use : names[i].getUses()) {
      Operation *user = use.getOwner();
      if (user->getParentOfType<ReplicateOp>() ||
          isa<ReplicateOp, ConvergeOp, memref::DimOp, memref::DeallocOp,
              memref::LoadOp, affine::AffineLoadOp>(user))
        continue;
      if (auto copy = dyn_cast<memref::CopyOp>(user);
          copy && use.get() == copy.getSource() &&
          copy.getSource() != copy.getTarget())
        continue;
      if (!isa<ViewLikeOpInterface>(user) ||
          !llvm::all_of(user->getResultTypes(), llvm::IsaPred<BaseMemRefType>))
        return false;
      llvm::append_range(names, user->getResults());
    }
  }
  return true;
}

// Whether node 0, or every node, can be given the output once after the loop
// instead of in each iteration, as far as the loop's readers allow it. At the
// loop's end, each node must have the last contents of the rows that it wrote
// in the producer. This holds if only replicates write the buffer in the loop,
// and each node writes the same rows in all of them.
bool OutputReaders::canWaitForLoopEnd() {
  // dhir-to-mpi sends such an output after a task loop, a loop of the
  // schedule's body with tasks in its own.
  auto parentOf = [](Operation *op) {
    Operation *parent = op->getParentOp();
    while (isa<ConvergeOp>(parent))
      parent = parent->getParentOp();
    return parent;
  };
  if (!isa_and_nonnull<scf::ForOp>(loop) || !isa<ScheduleOp>(scope) ||
      parentOf(producer) != loop || parentOf(loop) != scope)
    return false;
  // Its rows are named by their numbers then, in a buffer that is the same one
  // in each iteration.
  if (!written || loop->isAncestor(out.getParentRegion()->getParentOp()))
    return false;

  WalkResult result = loop->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (auto replicate = dyn_cast<ReplicateOp>(op)) {
      for (Value other : replicate.getWrites()) {
        if (!isa<BaseMemRefType>(other.getType()) || !mayAlias(other, bases))
          continue;
        auto otherLoop = getReplicatedLoop(replicate);
        if (other != out || !otherLoop ||
            !haveSameShares(*otherLoop, *producerLoop))
          return WalkResult::interrupt();
      }
      return WalkResult::skip();
    }
    // The ops in these decide.
    if (op->hasTrait<OpTrait::HasRecursiveMemoryEffects>() ||
        isa<ConvergeOp>(op) || (isa<TaskOp>(op) && !usesBuffer(op, bases)))
      return WalkResult::advance();
    auto effects = getEffectsRecursively(op);
    if (!effects)
      return WalkResult::interrupt();
    for (const MemoryEffects::EffectInstance &effect : *effects) {
      Value value = effect.getValue();
      if (isa<MemoryEffects::Write, MemoryEffects::Free>(effect.getEffect()) &&
          (!value || !isa<BaseMemRefType>(value.getType()) ||
           mayAlias(value, bases)))
        return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return !result.wasInterrupted();
}

OutputNeeds OutputReaders::get() {
  OutputNeeds everything;
  everything.everyNode = true;

  scope = producer->getParentOfType<ScheduleOp>();
  if (!scope)
    scope = producer->getParentOfType<func::FuncOp>();
  if (!scope || !collectUnderlyingMemRefs(out, bases))
    return everything;

  // In a loop, ops before the producer use its output on the next iteration,
  // and so does the producer itself.
  for (Operation *p = producer->getParentOp(); p != scope; p = p->getParentOp())
    if (isa<LoopLikeOpInterface>(p))
      loop = p;

  producerLoop = getReplicatedLoop(producer);
  if (producerLoop)
    written = getStaticShares(producer, *producerLoop, devices);

  RowNeeds inLoop, later;
  bool seen = false;
  scope->walk<WalkOrder::PreOrder>([&](Operation *op) -> WalkResult {
    bool isInLoop = loop && loop->isAncestor(op);
    bool runsLater = seen || isInLoop;
    RowNeeds &needs = isInLoop ? inLoop : later;
    if (op == producer)
      seen = true;
    if (auto replicate = dyn_cast<ReplicateOp>(op)) {
      if (runsLater)
        addReplicate(replicate, needs);
      return WalkResult::skip();
    }
    // A dhir.converge lists the buffers its body uses; look at the body.
    if (!runsLater || isa<ConvergeOp>(op) || isa<ViewLikeOpInterface>(op))
      return WalkResult::advance();
    // So does a loop or a dhir.task: unless it takes the output itself, the
    // ops in it decide.
    if (!usesBuffer(op, bases) &&
        (isa<TaskOp>(op) || op->hasTrait<OpTrait::HasRecursiveMemoryEffects>()))
      return WalkResult::advance();

    // Every node runs the remaining ops in full, so one that may read the
    // output needs all of it. It need not take the output as an operand: a
    // called function may read a global, and an llvm.load goes through a
    // pointer that may have been made from any buffer.
    auto effects = getEffectsRecursively(op);
    if (!effects) {
      needs.all = true;
      return WalkResult::advance();
    }
    for (const MemoryEffects::EffectInstance &effect : *effects) {
      Value value = effect.getValue();
      if (isa<MemoryEffects::Read>(effect.getEffect()) &&
          (!value || !isa<BaseMemRefType>(value.getType()) ||
           mayAlias(value, bases)))
        needs.all = true;
    }
    return WalkResult::advance();
  });

  OutputNeeds result;
  result.nodeZero = !isPrivate();
  if (!inLoop.all && canWaitForLoopEnd()) {
    // Each iteration would send the rows that only a later loop needs.
    result.afterLoop = true;
    result.everyNode = !later.isNone();
    result.messages = inLoop.messages();
  } else if (inLoop.all || later.all) {
    result.everyNode = true;
  } else {
    for (const RowMessage &message : later.messages())
      inLoop.add(message.from, message.to, message.start, message.end);
    result.messages = inLoop.messages();
  }
  return result;
}

OutputNeeds getOutputNeeds(ReplicateOp producer, Value out,
                           ArrayRef<TargetDeviceSpecAttr> devices) {
  return OutputReaders(producer, out, devices).get();
}

} // namespace dhir
} // namespace mlir

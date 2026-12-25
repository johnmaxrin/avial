#include "analysis/ownershipPlan.h"
#include "analysis/scheduleObservations.h"
#include "analysis/bufferDemand.h"
#include "analysis/scheduleAlias.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::dhir {
namespace {
inline bool sameGroup(const TaskOpInfo &a, const TaskOpInfo &b) {
  return a.shardGroup && b.shardGroup && a.shardGroup == b.shardGroup &&
         a.repId == b.repId && a.emissionGroup == b.emissionGroup &&
         a.op->getBlock() == b.op->getBlock();
}

// Indexed on one verified schedule revision. The conservative ownership
// decision and the backward demand analysis consume the same observations.
class ShardOwnership {
  const ShardRegions &regions;
  DenseMap<std::pair<int64_t, Attribute>, const TaskOpInfo *> owners;
  DenseMap<Operation *, const TaskOpInfo *> tasks;
  DenseMap<Value, SmallVector<std::pair<const TaskOpInfo *, Value>>> readers;

public:
  ShardOwnership(const DependencyGraph &graph, const ShardRegions &regions,
                 const ScheduleObservations &inventory);
  const TaskOpInfo *taskFor(Operation *op) const { return tasks.lookup(op); }
  bool covers(const TaskOpInfo &producer, unsigned index,
              const TaskOpInfo &consumer, Value view) const;
  OutputOwnership decide(const TaskOpInfo &producer, unsigned index,
                         int64_t axis, bool undistributed) const;
};

// Task identities are unique per verified group and logical placement.
// Writes count as reads until a full overwrite has been proved. Otherwise
// conditional updates and RMWs can transport stale cells from a new owner.
ShardOwnership::ShardOwnership(const DependencyGraph &graph,
                               const ShardRegions &regions,
                               const ScheduleObservations &inventory)
    : regions(regions) {
  for (const auto &task : graph.tasks) {
    owners.try_emplace(std::make_pair(task.repId, taskPlacement(task.op)),
                       &task);
    tasks[task.op] = &task;
  }
  for (const auto &use : inventory.all())
    if (auto *task = taskFor(use.op))
      readers[use.base].push_back({task, use.view});
}

// A whole logical operand may itself be a subview. Only the owner's interval
// within it can establish containment. For a physical output slice we can also
// prove a consumer's narrower region directly.
bool ShardOwnership::covers(const TaskOpInfo &producer, unsigned index,
                            const TaskOpInfo &consumer, Value view) const {
  auto *owner = owners.lookup({producer.repId, taskPlacement(consumer.op)});
  if (!owner || !sameGroup(*owner, producer))
    return false;
  const auto &outputs = regions.find(owner->op)->second;
  if (index >= outputs.size() || outputs[index].axis < 0)
    return false;
  const auto &region = outputs[index];
  if (region.sliced())
    return shardRegionContains(region.written, view).isProven();
  return matchesShardSlice(region, view);
}

OutputOwnership ShardOwnership::decide(const TaskOpInfo &producer,
                                       unsigned writeIndex,
                                       int64_t partitionDim,
                                       bool undistributed) const {
  OutputOwnership decision;
  decision.partitionDim = partitionDim;
  auto *producerOp = producer.op;
  Value base = uniqueBufferBase(producer.actualBuffer[writeIndex]);
  if (!base || partitionDim < 0) {
    decision.reason = "unknown output storage or axis";
    return decision;
  }

  // A member of the producing group can observe the previous iteration.
  // Without a stationary ownership certificate, even identical SSA slices
  // need not designate the same cells on a backedge.
  if (nearestEnclosingSerialLoop(producerOp)) {
    decision.reason = "loop-carried version requires checked residency";
    return decision;
  }
  bool anySameOwner = false, anyCrossOwner = false;
  // Alias hazards between distinct bases are accounted for in planShards
  // (strict schedule refreshes or a checked guard). Unknown bases still count.
  for (Value key : {base, Value()}) {
    auto uses = readers.find(key);
    if (uses == readers.end())
      continue;
    for (auto [consumer, view] : uses->second) {
      if (sameGroup(producer, *consumer) ||
          precedesVersion(producerOp, consumer->op))
        continue;
      if (!key || !covers(producer, writeIndex, *consumer, view)) {
        anyCrossOwner = true;
        break;
      }
      anySameOwner = true;
    }
  }
  if (anyCrossOwner || undistributed) {
    decision.kind = OwnershipKind::MaterializeOnAllRanks;
    decision.needsRootGather = true;
    decision.needsAllRanksBroadcast = true;
    decision.reason =
        undistributed ? "read by undistributed code; materialize on all ranks"
                      : "read whole / cross-owner by a later task; materialize "
                        "on all ranks";
    return decision;
  }

  decision.kind = OwnershipKind::MaterializeOnRoot;
  decision.needsRootGather = true;
  decision.needsAllRanksBroadcast = false;
  decision.reason =
      anySameOwner
          ? "same-owner shard read outside a serial loop; assemble on root"
          : "no later reader (terminal/observable output); assemble on root";
  return decision;
}

} // namespace

class OwnershipTransferPlan::Builder {
  const DependencyGraph &graph;
  Operation *scope;
  OwnershipTransferPlan plan;
  bool print;
  static Value baseOf(Value value) {
    return value ? uniqueBufferBase(value) : Value();
  }
  static int64_t partitionDim(const TaskOpInfo &task, unsigned index) {
    auto dims =
        task.op->getAttrOfType<DenseI64ArrayAttr>("outputPartitionDims");
    return dims && index < dims.size() ? dims[index] : -1;
  }
  static bool ordinary(const TaskOpInfo &task) {
    return task.shardGroup && !task.op->hasAttr("stencil") &&
           !task.op->hasAttr("partialReduce");
  }
  static bool outsideLoops(Operation *op, Operation *scope) {
    for (Operation *p = op->getParentOp(); p && p != scope;
         p = p->getParentOp())
      if (!isa<scf::IfOp, DisjointOp>(p))
        return false;
    return scope->isAncestor(op);
  }
  static bool isLoopLocalPrivate(Operation *taskOp, Value base,
                                 Operation *scope) {
    Operation *def = base ? base.getDefiningOp() : nullptr;
    if (!def || !isa<memref::AllocOp, memref::AllocaOp>(def))
      return false;
    Operation *allocParent = def->getParentOp();
    if (!allocParent || allocParent == scope || !scope->isAncestor(allocParent))
      return false;
    for (Operation *p = taskOp->getParentOp(); p && p != allocParent;
         p = p->getParentOp())
      if (!isa<scf::IfOp, DisjointOp>(p))
        return false;
    return allocParent->isAncestor(taskOp);
  }
  // True if base is allocated inside bound and never escapes via views,
  // handles, returns, or opaque ops.
  bool isPrivate(Value base, Operation *escapeScope = nullptr) const {
    Operation *bound = escapeScope ? escapeScope : scope;
    Operation *def = base ? base.getDefiningOp() : nullptr;
    if (!def || !isa<memref::AllocOp, memref::AllocaOp>(def) ||
        !bound->isAncestor(def))
      return false;
    SmallVector<Value> work{base};
    llvm::SmallPtrSet<Value, 16> seen;
    while (!work.empty()) {
      Value value = work.pop_back_val();
      if (!seen.insert(value).second)
        continue;
      for (Operation *user : value.getUsers()) {
        if (!bound->isAncestor(user))
          return false;
        if (auto view = dyn_cast<ViewLikeOpInterface>(user)) {
          if (view.getViewSource() != value)
            return false;
          for (Value result : user->getResults())
            if (isa<MemRefType>(result.getType()))
              work.push_back(result);
          continue;
        }
        if (isa<TaskOp, AllDisjointOp, memref::DimOp, memref::RankOp,
                memref::DeallocOp>(user))
          continue;
        if (isa<CallOpInterface>(user) || user->getNumRegions() ||
            user->hasTrait<OpTrait::ReturnLike>())
          return false;
        if (isMemoryEffectFree(user)) {
          // Pure ops with results derived from the buffer may escape storage
          // identity.
          if (user->getNumResults() > 0)
            return false;
          continue;
        }
        auto mem = dyn_cast<MemoryEffectOpInterface>(user);
        if (!mem)
          return false;
        SmallVector<MemoryEffects::EffectInstance> effects;
        mem.getEffects(effects);
        for (const auto &effect : effects) {
          if (isa<MemoryEffects::Write>(effect.getEffect())) {
            // Storing the memref handle itself escapes it.
            if (auto st = dyn_cast<memref::StoreOp>(user)) {
              if (st.getValue() == value)
                return false;
            } else if (auto ast = dyn_cast<affine::AffineStoreOp>(user)) {
              if (ast.getValue() == value)
                return false;
            } else if (effect.getValue() != value &&
                       llvm::is_contained(user->getOperands(), value)) {
              bool isStoredVal = true;
              if (auto cp = dyn_cast<memref::CopyOp>(user))
                isStoredVal = cp.getTarget() != value;
              if (isStoredVal)
                return false;
            }
          }
          if (!isa<MemoryEffects::Read, MemoryEffects::Write,
                   MemoryEffects::Free>(effect.getEffect()))
            return false;
        }
      }
    }
    return true;
  }

  Operation *groupEnd(const TaskOpInfo &producer) const {
    Operation *first = producer.op, *last = producer.op;
    llvm::SmallPtrSet<Attribute, 8> placements;
    for (const auto &task : graph.tasks) {
      if (!sameGroup(producer, task))
        continue;
      if (!ordinary(task) || !taskPlacement(task.op) ||
          !placements.insert(taskPlacement(task.op)).second)
        return nullptr;
      if (task.op->isBeforeInBlock(first))
        first = task.op;
      if (last->isBeforeInBlock(task.op))
        last = task.op;
    }
    // Reject groups interleaved with non-member tasks or effectful ops.
    for (Operation *op = first; op != last; op = op->getNextNode()) {
      if (isa<TaskOp>(op)) {
        bool member = llvm::any_of(graph.tasks, [&](const TaskOpInfo &task) {
          return task.op == op && sameGroup(producer, task);
        });
        if (!member)
          return nullptr;
      } else if (!isMemoryEffectFree(op) &&
                 !isa<memref::AllocOp, memref::AllocaOp>(op))
        return nullptr;
    }
    return last;
  }

  // Require matching placements and covering regions across the entire producer
  // group.
  bool matchingWriter(const ShardOwnership &ownership,
                      const TaskOpInfo &producer, unsigned index,
                      const TaskOpInfo &later, unsigned write) const {
    unsigned oldCount = 0, newCount = 0;
    Value base = baseOf(producer.actualBuffer[index]);
    for (const auto &owner : graph.tasks)
      if (sameGroup(producer, owner))
        ++oldCount;
    for (const auto &owner : graph.tasks) {
      if (!sameGroup(later, owner))
        continue;
      ++newCount;
      if (write >= owner.actualBuffer.size() || write >= owner.writes.size() ||
          baseOf(owner.actualBuffer[write]) != base ||
          partitionDim(owner, write) != partitionDim(producer, index) ||
          !plan.outputs.find(owner.op)->second[write].ownership.needsRootGather)
        return false;
    }
    if (oldCount != newCount)
      return false;
    for (const auto &owner : graph.tasks)
      if (sameGroup(producer, owner) &&
          (index >= owner.writes.size() ||
           !ownership.covers(later, write, owner, owner.writes[index])))
        return false;
    return true;
  }

public:
  Builder(const DependencyGraph &graph, Operation *scope, bool print)
      : graph(graph), scope(scope), print(print) {}

  LogicalResult build(ScheduleObservations &inventory,
                      const ShardRegions &regions,
                      const ShardAccesses &accesses) {
    ShardOwnership ownership(graph, regions, inventory);
    if (failed(plan.residency.build(scope, graph, regions, accesses, print)))
      return failure();
    // An immediate whole-field broadcast would overwrite another owner's
    // still-dirty slab. Decide once per field, across all writers and groups,
    // while allowing independent fields in the same level to differ.
    struct FieldDemand {
      bool immediate = false, afterLoop = false;
      SmallVector<std::pair<Operation *, unsigned>> outputs;
    };
    DenseMap<std::pair<Operation *, Value>, FieldDemand> fields;
    for (const auto &task : graph.tasks) {
      auto &list = plan.outputs[task.op];
      for (unsigned i = 0; i < task.writes.size(); ++i) {
        auto &entry = list.emplace_back();
        for (auto *parent = task.op->getParentOp(); parent && parent != scope;
             parent = parent->getParentOp())
          if (graph.guards.contains(parent) &&
              parent->getRegion(0).isAncestor(task.op->getParentRegion()))
            ++entry.guardDepth;
        auto partial =
            task.op->getAttrOfType<DenseI64ArrayAttr>("partialReduce");
        bool reduction = partial && llvm::is_contained(partial.asArrayRef(), i);
        // A private partial has no partition axis. Classify reads of its
        // logical combine destination, which is a whole-buffer result.
        auto demand = inventory.demand(task.op, task.actualBuffer[i], graph);
        entry.ownership =
            ownership.decide(task, i, reduction ? 0 : partitionDim(task, i),
                             demand.serialReader || demand.laterStage);
        Value base = baseOf(i < task.actualBuffer.size() ? task.actualBuffer[i]
                                                         : task.writes[i]);
        entry.refreshReason = task.refresh.lookup(base);
        if (demand.serialReader)
          entry.ownership.reason =
              demand.serialReader->getName().getStringRef().str();
        if (demand.laterStage)
          entry.refreshReason = "stage-boundary";
        auto request = task.op->getAttrOfType<BoolAttr>("needBroadcast");
        auto explicitOutputs =
            task.op->getAttrOfType<DenseI64ArrayAttr>("broadcastOutputs");
        if ((request && request.getValue()) ||
            (explicitOutputs &&
             llvm::is_contained(explicitOutputs.asArrayRef(), i)))
          entry.refreshReason = "explicit-broadcast";
        entry.broadcast = task.op->hasAttr("dhir.refreshHint") ||
                          entry.ownership.needsAllRanksBroadcast ||
                          !entry.refreshReason.empty();
        auto *loop = nearestEnclosingSerialLoop(task.op);
        if (!loop)
          continue;
        if (demand.unresolvedAlias)
          return task.op->emitOpError()
                 << "cannot establish loop-carried visibility of output " << i
                 << " across possibly aliased descriptors";
        if (!plan.residency.contains(loop))
          continue;
        auto &field = fields[{loop, base}];
        field.outputs.emplace_back(task.op, i);
        field.immediate |=
            demand.serialConflictInLoop || !entry.refreshReason.empty();
        field.afterLoop |= demand.afterLoop;
      }
    }
    for (auto &[key, field] : fields) {
      if (field.immediate)
        continue;
      auto [loop, base] = key;
      bool elide = !field.afterLoop && isPrivate(base);
      for (auto [task, index] : field.outputs) {
        auto &entry = plan.outputs.find(task)->second[index];
        entry.exitLoop = loop;
        entry.broadcast = field.afterLoop;
        entry.elide = elide;
        entry.ownership.kind = OwnershipKind::RetainOwnedShard;
        entry.ownership.needsRootGather = !elide;
        entry.ownership.needsAllRanksBroadcast = entry.broadcast;
        entry.ownership.reason = "fixed owners until loop exit";
      }
    }
    auto observations = inventory.all();
    if (observations.size() > 4096)
      return verify();
    DemandEvents events;
    for (auto [id, use] : llvm::enumerate(observations))
      events[use.op].push_back(id);
    DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
    SymbolTableCollection symbols;
    solver.load<dataflow::DeadCodeAnalysis>();
    solver.load<dataflow::SparseConstantPropagation>();
    solver.load<BufferDemandAnalysis>(symbols, events, scope);
    if (failed(solver.initializeAndRun(scope)))
      return failure();

    AliasAnalysis aliases(scope);
    aliases.addAnalysisImplementation(ScheduleAllocationAliasAnalysis(scope));
    DominanceInfo dominance(scope);
    for (const auto &task : graph.tasks) {
      if (!ordinary(task))
        continue;
      bool topLevel = outsideLoops(task.op, scope);
      if (!topLevel) {
        // Also allow loop-local private temporaries allocated in the same loop
        // body.
        bool anyLoopLocal = false;
        for (unsigned index = 0;
             index < task.writes.size() && index < task.actualBuffer.size();
             ++index)
          if (Value base = baseOf(task.actualBuffer[index]))
            anyLoopLocal |= isLoopLocalPrivate(task.op, base, scope);
        if (!anyLoopLocal)
          continue;
      }
      Operation *end = groupEnd(task);
      if (!end)
        continue;
      auto *state = solver.lookupState<BufferDemandState>(
          solver.getProgramPointAfter(end));
      if (!state || !state->ready)
        continue;
      for (unsigned index = 0; index < task.writes.size(); ++index) {
        if (index >= task.actualBuffer.size() || partitionDim(task, index) < 0)
          continue;
        Value base = baseOf(task.actualBuffer[index]);
        if (!base || baseOf(task.writes[index]) != base)
          continue;
        bool loopLocal = !topLevel && isLoopLocalPrivate(task.op, base, scope);
        if (!topLevel && !loopLocal)
          continue;
        Operation *escapeScope =
            loopLocal ? base.getDefiningOp()->getParentOp() : nullptr;
        bool privateBuffer = isPrivate(base, escapeScope), ordered = true;
        // Skip if any task observation has an unresolved alias to another
        // buffer.
        for (const auto &use : observations)
          if (use.kind == BufferObservation::Task && use.base != base &&
              !disjointStorage(aliases, base, use.base).isProven())
            ordered = false;
        if (!ordered)
          continue;

        auto localUntil = [&](Operation *anchor) {
          for (unsigned id : state->uses) {
            const auto &use = observations[id];
            // Anchor's gather restores the contract; still check the anchor's
            // own body.
            if (anchor && anchor != use.op &&
                dominance.properlyDominates(anchor, use.op))
              continue;
            if (disjointStorage(aliases, base, use.base).isProven())
              continue;
            auto *reader = ownership.taskFor(use.op);
            if (use.base != base ||
                (use.kind == BufferObservation::Release
                     ? !privateBuffer
                     : (!reader || !ordinary(*reader) ||
                        !ownership.covers(task, index, *reader, use.view))))
              return false;
          }
          return true;
        };

        Operation *anchor = nullptr;
        // Coalesce observable versions into the latest matching unconditional
        // writer.
        if (!privateBuffer && task.op->getParentOp() == scope) {
          for (const auto &later : graph.tasks) {
            if (!ordinary(later) || later.op->getParentOp() != scope ||
                !end->isBeforeInBlock(later.op))
              continue;
            for (unsigned j = 0;
                 j < later.actualBuffer.size() && j < later.writes.size();
                 ++j) {
              if (baseOf(later.actualBuffer[j]) != base ||
                  !matchingWriter(ownership, task, index, later, j))
                continue;
              auto *candidate = groupEnd(later);
              if (candidate && localUntil(candidate) &&
                  (!anchor || anchor->isBeforeInBlock(candidate)))
                anchor = candidate;
            }
          }
        }
        if (privateBuffer ? !localUntil(nullptr) : !anchor)
          continue;
        auto &entry = plan.outputs[task.op][index];
        if (!entry.refreshReason.empty())
          continue;
        entry.elide = true;
        entry.materializeAt = anchor;
        entry.ownership.kind = OwnershipKind::RetainOwnedShard;
        entry.ownership.needsRootGather = false;
        entry.ownership.needsAllRanksBroadcast = false;
        entry.ownership.reason =
            privateBuffer ? "dataflow: private version used only by its owners"
                          : "dataflow: retain version until a later matching "
                            "writer materializes it";
      }
    }
    return verify();
  }

  LogicalResult verify() const {
    DenseMap<std::pair<Operation *, Value>, Operation *> placements;
    for (const auto &task : graph.tasks)
      for (unsigned i = 0; i < task.writes.size(); ++i) {
        const auto &entry = plan.lookup(task.op, i);
        auto *loop = task.op->getParentOp();
        if (plan.residency.contains(loop)) {
          auto key = std::make_pair(loop, task.actualBuffer[i]);
          auto [it, inserted] = placements.try_emplace(key, entry.exitLoop);
          if (!inserted && it->second != entry.exitLoop)
            return task.op->emitError("inconsistent field transfer placement");
        }
        if (entry.exitLoop &&
            (task.op->getParentOp() != entry.exitLoop ||
             !plan.residency.contains(entry.exitLoop) ||
             !entry.refreshReason.empty() ||
             graph.guardedGroups.contains(task.emissionGroup)))
          return task.op->emitError("unverified loop exit transfer");
        if (!entry.elide)
          continue;
        if (!entry.materializeAt) {
          Value base = baseOf(task.actualBuffer[i]);
          if (isPrivate(base, isLoopLocalPrivate(task.op, base, scope)
                                  ? base.getDefiningOp()->getParentOp()
                                  : nullptr))
            continue;
          return task.op->emitError(
              "retained output has no materialization obligation");
        }
        // Chains must move forward in the same block and terminate in a gather.
        bool found = false;
        for (const auto &later : graph.tasks) {
          if (later.op != entry.materializeAt ||
              later.op->getBlock() != task.op->getBlock() ||
              !task.op->isBeforeInBlock(later.op))
            continue;
          for (unsigned j = 0;
               j < later.actualBuffer.size() && j < later.writes.size(); ++j)
            if (baseOf(later.actualBuffer[j]) == baseOf(task.actualBuffer[i])) {
              const auto &next = plan.lookup(later.op, j);
              found |= next.elide ? next.materializeAt != nullptr
                                  : next.ownership.needsRootGather;
            }
        }
        if (!found)
          return task.op->emitError(
              "retained output has no later materialization");
      }
    return success();
  }

  OwnershipTransferPlan finish() { return std::move(plan); }
};

FailureOr<OwnershipTransferPlan>
OwnershipTransferPlan::build(const DependencyGraph &graph, Operation *scope,
                             ScheduleObservations &inventory,
                             const ShardRegions &regions,
                             const ShardAccesses &accesses, bool print) {
  Builder builder(graph, scope, print);
  if (failed(builder.build(inventory, regions, accesses)))
    return failure();
  return builder.finish();
}
} // namespace mlir::dhir

#ifndef DHIR_OWNERSHIP_PLAN_H
#define DHIR_OWNERSHIP_PLAN_H

#include "bufferDemand.h"
#include "ownership.h"
#include "scheduleAlias.h"
#include "residentStencilPlan.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace mlir::dhir {

struct OutputTransfer {
  OutputOwnership ownership;
  StringRef refreshReason;
  unsigned guardDepth = 0;
  bool broadcast = false;
  bool terminalBroadcast = false;
  bool canDefer = false;
  bool elide = false;
  // Later writer whose gather materializes an observable version; null for
  // private storage.
  Operation *materializeAt = nullptr;
};

// Immutable transfer plan computed before schedule mutation; unknowns preserve
// baseline transfers.
class OwnershipTransferPlan {
  struct Observation {
    Value buffer;
    const TaskOpInfo *task = nullptr;
    bool release = false;
    Operation *op = nullptr;
  };
  const DependencyGraph &graph;
  Operation *scope;
  ResidentStencilPlan residency;
  DenseMap<Operation *, SmallVector<OutputTransfer>> outputs;
  DemandEvents events;
  SmallVector<Observation> observations;

  static Value baseOf(Value value) {
    return value ? uniqueBufferBase(value) : Value();
  }
  static int64_t partitionDim(const TaskOpInfo &task, unsigned index) {
    auto dims =
        task.op->getAttrOfType<DenseI64ArrayAttr>("outputPartitionDims");
    return dims && index < dims.size() ? dims[index] : -1;
  }
  static bool sameGroup(const TaskOpInfo &a, const TaskOpInfo &b) {
    return a.shardGroup && b.shardGroup && a.shardGroup == b.shardGroup &&
           a.repId == b.repId && a.emissionGroup == b.emissionGroup &&
           a.op->getBlock() == b.op->getBlock();
  }
  static bool ordinary(const TaskOpInfo &task) {
    return task.shardGroup && !task.op->hasAttr("stencil") &&
           !task.op->hasAttr("partialReduce");
  }
  static bool outsideLoops(Operation *op, Operation *scope) {
    for (Operation *p = op->getParentOp(); p && p != scope;
         p = p->getParentOp())
      if (!isa<scf::IfOp>(p))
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
      if (!isa<scf::IfOp>(p))
        return false;
    return allocParent->isAncestor(taskOp);
  }
  void add(Operation *op, Value buffer, const TaskOpInfo *task = nullptr,
           bool release = false) {
    events[op].push_back(observations.size());
    observations.push_back({buffer, task, release, op});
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
        if (isViewFormingOp(user)) {
          for (Value result : user->getResults())
            if (isa<MemRefType>(result.getType()))
              work.push_back(result);
          continue;
        }
        if (isa<TaskOp, memref::DimOp, memref::RankOp, memref::DeallocOp>(user))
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

  void collect() {
    DenseMap<Operation *, const TaskOpInfo *> tasks;
    for (const auto &task : graph.tasks)
      tasks[task.op] = &task;
    scope->walk<WalkOrder::PreOrder>([&](Operation *op) {
      auto task = tasks.find(op);
      if (task != tasks.end()) {
        const TaskOpInfo &info = *task->second;
        // Include writes and reduceTargets (partial updates/RMWs are omitted
        // from getInputs).
        for (Value value : info.reads)
          add(op, value, &info);
        for (Value value : info.writes)
          add(op, value, &info);
        for (Value value : info.reduceTargets)
          add(op, value, &info);
        llvm::SmallPtrSet<Value, 8> declared;
        for (Value value : info.reads)
          declared.insert(value);
        for (Value value : info.writes)
          declared.insert(value);
        for (Value value : info.reduceTargets)
          declared.insert(value);
        bool opaque = false;
        op->walk([&](Operation *nested) {
          if (nested == op || isa<dhir::YieldOp>(nested))
            return;
          if (isa<CallOpInterface>(nested)) {
            opaque = true;
            return;
          }
          if (nested->getNumRegions()) {
            if (!isa<LoopLikeOpInterface, RegionBranchOpInterface>(nested))
              opaque = true;
          } else if (!isa<MemoryEffectOpInterface>(nested) &&
                     !isMemoryEffectFree(nested))
            opaque = true;
          if (auto memory = dyn_cast<MemoryEffectOpInterface>(nested)) {
            SmallVector<MemoryEffects::EffectInstance> effects;
            memory.getEffects(effects);
            for (auto &effect : effects) {
              if (isa<MemoryEffects::Allocate>(effect.getEffect()))
                continue;
              Value value = effect.getValue();
              if (!value || !isa<MemRefType>(value.getType())) {
                opaque = true;
                continue;
              }
              Value base = baseOf(value);
              Operation *def = base ? base.getDefiningOp() : nullptr;
              if (def && op->isAncestor(def) &&
                  isa<memref::AllocOp, memref::AllocaOp>(def))
                continue;
              if (isa<MemoryEffects::Read, MemoryEffects::Write>(
                      effect.getEffect()) &&
                  (declared.contains(value) ||
                   llvm::any_of(declared, [&](Value region) {
                     return shardRegionContains(region, value).isProven();
                   })))
                continue;
              opaque = true;
            }
          }
        });
        if (opaque)
          add(op, {}, &info);
        return WalkResult::skip(); // Task bodies are summarized atomically.
      }
      if (op == scope || isa<dhir::YieldOp>(op))
        return WalkResult::advance();
      if (isa<CallOpInterface>(op)) {
        add(op, {});
        return WalkResult::skip();
      }
      if (op->hasTrait<OpTrait::ReturnLike>())
        for (Value value : op->getOperands())
          if (isa<MemRefType>(value.getType()))
            add(op, value);
      if (isa<RegionBranchOpInterface>(op)) {
        if (!isa<scf::IfOp, scf::ForOp, scf::WhileOp, scf::ExecuteRegionOp,
                 scf::IndexSwitchOp>(op))
          add(op, {});
        return WalkResult::advance();
      }
      if (auto memory = dyn_cast<MemoryEffectOpInterface>(op)) {
        SmallVector<MemoryEffects::EffectInstance> effects;
        memory.getEffects(effects);
        for (auto &effect : effects) {
          if (isa<MemoryEffects::Allocate>(effect.getEffect()))
            continue;
          Value value = effect.getValue();
          if (value && !isa<MemRefType>(value.getType()))
            value = {};
          add(op, value, nullptr, isa<MemoryEffects::Free>(effect.getEffect()));
        }
      } else if (!isMemoryEffectFree(op)) {
        add(op, {});
        return WalkResult::skip();
      }
      return WalkResult::advance();
    });
  }

  bool sameOwner(const TaskOpInfo &producer, unsigned index,
                 const Observation &use, bool requireEqual = false) const {
    if (!use.task || !use.buffer || !ordinary(*use.task))
      return false;
    int64_t dim = partitionDim(producer, index);
    if (dim < 0 || !taskPlacement(use.task->op))
      return false;
    Value base = baseOf(producer.actualBuffer[index]);
    for (const auto &owner : graph.tasks) {
      if (!sameGroup(producer, owner) ||
          taskPlacement(owner.op) != taskPlacement(use.task->op) ||
          index >= owner.writes.size() || index >= owner.actualBuffer.size())
        continue;
      if (baseOf(owner.actualBuffer[index]) != base ||
          partitionDim(owner, index) != dim)
        return false;
      return shardRegionContains(owner.writes[index], use.buffer, requireEqual)
          .isProven();
    }
    return false;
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
  bool matchingWriter(const TaskOpInfo &producer, unsigned index,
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
          !outputs.find(owner.op)->second[write].ownership.needsRootGather)
        return false;
      bool covered = false;
      for (const auto &pOwner : graph.tasks) {
        if (!sameGroup(producer, pOwner) ||
            taskPlacement(pOwner.op) != taskPlacement(owner.op) ||
            index >= pOwner.writes.size() ||
            index >= pOwner.actualBuffer.size())
          continue;
        if (baseOf(pOwner.actualBuffer[index]) == base &&
            shardRegionContains(owner.writes[write], pOwner.writes[index],
                                /*requireEqual=*/false)
                .isProven())
          covered = true;
      }
      if (!covered)
        return false;
    }
    return oldCount == newCount;
  }

public:
  OwnershipTransferPlan(const DependencyGraph &graph, Operation *scope,
                        bool print)
      : graph(graph), scope(scope), residency(scope, graph, print) {}

  LogicalResult build() {
    for (const auto &task : graph.tasks) {
      auto &list = outputs[task.op];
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
        entry.ownership = decideOutputOwnership(
            graph, task, i, reduction ? 0 : partitionDim(task, i));
        Value base = baseOf(i < task.actualBuffer.size() ? task.actualBuffer[i]
                                                         : task.writes[i]);
        entry.refreshReason = task.refresh.lookup(base);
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
        // A saved deferSync hint can outlive the proof that produced it.
        // Without checked input halos, a replicated or cross-owner reader
        // needs this version before the loop exits.
        entry.canDefer = loop && task.op->getParentOp() == loop &&
                         task.op->hasAttr("deferSync") && ordinary(task) &&
                         !entry.ownership.needsAllRanksBroadcast &&
                         entry.refreshReason.empty();
        entry.terminalBroadcast =
            !entry.refreshReason.empty() ||
            (entry.broadcast && hasReaderAfterLoop(loop, base));
      }
    }
    collect();
    if (observations.size() > 4096)
      return success();
    residency.build();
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
          if (use.task && (!use.buffer ||
                           (baseOf(use.buffer) != base &&
                            !disjointStorage(aliases, base, baseOf(use.buffer))
                                 .isProven())))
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
            if (!use.buffer)
              return false;
            Value other = baseOf(use.buffer);
            if (other != base &&
                disjointStorage(aliases, base, other).isProven())
              continue;
            if (other != base || (use.release && !privateBuffer) ||
                (!use.release && !sameOwner(task, index, use)))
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
                  !matchingWriter(task, index, later, j))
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
        auto &entry = outputs[task.op][index];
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
    for (const auto &task : graph.tasks)
      for (unsigned i = 0; i < task.writes.size(); ++i) {
        const auto &entry = lookup(task.op, i);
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
              const auto &next = lookup(later.op, j);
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

  bool isResidentLoop(Operation *loop) const {
    return residency.contains(loop);
  }
  bool usesInputHalos(Operation *loop) const {
    return residency.contains(loop) || residency.singleField(loop);
  }
  ArrayRef<InputHaloDemand> inputHalos(Operation *task) const {
    return residency.lookup(task);
  }

  const OutputTransfer &lookup(Operation *task, unsigned index) const {
    return outputs.find(task)->second[index];
  }
};

} // namespace mlir::dhir
#endif

#ifndef DHIR_OWNERSHIP_PLAN_H
#define DHIR_OWNERSHIP_PLAN_H

#include "bufferDemand.h"
#include "ownership.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace mlir::dhir {

// Disambiguates fresh local allocations from entry arguments within a ScheduleOp scope.
class ScheduleAllocationAliasAnalysis {
  Operation *scope;
public:
  explicit ScheduleAllocationAliasAnalysis(Operation *scope) : scope(scope) {}
  AliasResult alias(Value a, Value b) {
    auto freshVsInput = [&](Value fresh, Value input) {
      auto arg = dyn_cast<BlockArgument>(input);
      Operation *def = fresh.getDefiningOp();
      return def && isa<memref::AllocOp, memref::AllocaOp>(def) &&
             scope->isAncestor(def) && arg &&
             arg.getOwner() == &scope->getRegion(0).front();
    };
    return freshVsInput(a, b) || freshVsInput(b, a)
        ? AliasResult::NoAlias : AliasResult::MayAlias;
  }
  ModRefResult getModRef(Operation *, Value) { return ModRefResult::getModAndRef(); }
};

struct OutputTransfer {
  OutputOwnership ownership;
  bool elide = false;
  // Later writer whose gather materializes an observable version; null for private storage.
  Operation *materializeAt = nullptr;
};

// Immutable transfer plan computed before schedule mutation; unknowns preserve baseline transfers.
class OwnershipTransferPlan {
  struct Observation {
    Value buffer;
    const TaskOpInfo *task = nullptr;
    bool release = false;
    Operation *op = nullptr;
  };
  const DependencyGraph &graph;
  Operation *scope;
  DenseMap<Operation *, SmallVector<OutputTransfer>> outputs;
  DemandEvents events;
  SmallVector<Observation> observations;

  static Value baseOf(Value value) {
    return value ? getMemRefAccess(value).baseMemRef : Value();
  }
  static int64_t partitionDim(const TaskOpInfo &task, unsigned index) {
    auto dims = task.op->getAttrOfType<DenseI64ArrayAttr>("outputPartitionDims");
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
    for (Operation *p = op->getParentOp(); p && p != scope; p = p->getParentOp())
      if (!isa<scf::IfOp>(p)) return false;
    return scope->isAncestor(op);
  }
  void add(Operation *op, Value buffer, const TaskOpInfo *task = nullptr,
           bool release = false) {
    events[op].push_back(observations.size());
    observations.push_back({buffer, task, release, op});
  }

  // True if base is allocated inside scope and never escapes via views, returns, or opaque ops.
  bool isPrivate(Value base) const {
    Operation *def = base.getDefiningOp();
    if (!def || !isa<memref::AllocOp, memref::AllocaOp>(def) ||
        !scope->isAncestor(def)) return false;
    SmallVector<Value> work{base};
    llvm::SmallPtrSet<Value, 16> seen;
    while (!work.empty()) {
      Value value = work.pop_back_val();
      if (!seen.insert(value).second) continue;
      for (Operation *user : value.getUsers()) {
        if (!scope->isAncestor(user)) return false;
        if (isViewFormingOp(user)) {
          for (Value result : user->getResults())
            if (isa<MemRefType>(result.getType())) work.push_back(result);
          continue;
        }
        if (isa<TaskOp, memref::LoadOp, memref::StoreOp, memref::CopyOp,
                affine::AffineLoadOp, affine::AffineStoreOp, memref::DimOp,
                memref::RankOp, memref::DeallocOp>(user)) continue;
        return false;
      }
    }
    return true;
  }

  void collect() {
    DenseMap<Operation *, const TaskOpInfo *> tasks;
    for (const auto &task : graph.tasks) tasks[task.op] = &task;
    scope->walk<WalkOrder::PreOrder>([&](Operation *op) {
      auto task = tasks.find(op);
      if (task != tasks.end()) {
        const TaskOpInfo &info = *task->second;
        // Include writes and reduceTargets (partial updates/RMWs are omitted from getInputs).
        for (Value value : info.reads) add(op, value, &info);
        for (Value value : info.writes) add(op, value, &info);
        for (Value value : info.reduceTargets) add(op, value, &info);
        llvm::SmallPtrSet<Value, 8> declared;
        for (Value value : info.reads) declared.insert(value);
        for (Value value : info.writes) declared.insert(value);
        for (Value value : info.reduceTargets) declared.insert(value);
        bool opaque = false;
        op->walk([&](Operation *nested) {
          if (nested == op || isa<dhir::YieldOp>(nested)) return;
          if (isa<CallOpInterface>(nested)) { opaque = true; return; }
          if (nested->getNumRegions()) {
            if (!isa<LoopLikeOpInterface, RegionBranchOpInterface>(nested)) opaque = true;
          } else if (!isa<MemoryEffectOpInterface>(nested) && !isMemoryEffectFree(nested))
            opaque = true;
          if (auto memory = dyn_cast<MemoryEffectOpInterface>(nested)) {
            SmallVector<MemoryEffects::EffectInstance> effects;
            memory.getEffects(effects);
            for (auto &effect : effects) {
              if (isa<MemoryEffects::Allocate>(effect.getEffect())) continue;
              Value value = effect.getValue();
              if (!value || !isa<MemRefType>(value.getType())) { opaque = true; continue; }
              Value base = baseOf(value);
              Operation *def = base.getDefiningOp();
              if (def && op->isAncestor(def) && isa<memref::AllocOp, memref::AllocaOp>(def))
                continue;
              if (isa<MemoryEffects::Read, MemoryEffects::Write>(effect.getEffect()) &&
                  (declared.contains(value) || llvm::any_of(declared, [&](Value region) {
                    return shardRegionContains(region, value).isProven();
                  }))) continue;
              opaque = true;
            }
          }
        });
        if (opaque) add(op, {}, &info);
        return WalkResult::skip(); // Task bodies are summarized atomically.
      }
      if (op == scope || isa<dhir::YieldOp>(op)) return WalkResult::advance();
      if (isa<CallOpInterface>(op)) {
        add(op, {});
        return WalkResult::skip();
      }
      if (op->hasTrait<OpTrait::ReturnLike>())
        for (Value value : op->getOperands())
          if (isa<MemRefType>(value.getType())) add(op, value);
      if (isa<RegionBranchOpInterface>(op)) {
        if (!isa<scf::IfOp, scf::ForOp, scf::WhileOp, scf::ExecuteRegionOp,
                 scf::IndexSwitchOp>(op)) add(op, {});
        return WalkResult::advance();
      }
      if (auto memory = dyn_cast<MemoryEffectOpInterface>(op)) {
        SmallVector<MemoryEffects::EffectInstance> effects;
        memory.getEffects(effects);
        for (auto &effect : effects) {
          if (isa<MemoryEffects::Allocate>(effect.getEffect())) continue;
          Value value = effect.getValue();
          if (value && !isa<MemRefType>(value.getType())) value = {};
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
    if (!use.task || !use.buffer || !ordinary(*use.task)) return false;
    int64_t dim = partitionDim(producer, index);
    if (dim < 0 || !taskPlacement(use.task->op)) return false;
    Value base = baseOf(producer.actualBuffer[index]);
    for (const auto &owner : graph.tasks) {
      if (!sameGroup(producer, owner) || taskPlacement(owner.op) != taskPlacement(use.task->op) ||
          index >= owner.writes.size() || index >= owner.actualBuffer.size()) continue;
      if (baseOf(owner.actualBuffer[index]) != base || partitionDim(owner, index) != dim)
        return false;
      return shardRegionContains(owner.writes[index], use.buffer, requireEqual).isProven();
    }
    return false;
  }

  Operation *groupEnd(const TaskOpInfo &producer) const {
    Operation *first = producer.op, *last = producer.op;
    llvm::SmallPtrSet<Attribute, 8> placements;
    for (const auto &task : graph.tasks) {
      if (!sameGroup(producer, task)) continue;
      if (!ordinary(task) || !taskPlacement(task.op) ||
          !placements.insert(taskPlacement(task.op)).second) return nullptr;
      if (task.op->isBeforeInBlock(first)) first = task.op;
      if (last->isBeforeInBlock(task.op)) last = task.op;
    }
    // Reject groups interleaved with non-member tasks or effectful ops.
    for (Operation *op = first; op != last; op = op->getNextNode()) {
      if (isa<TaskOp>(op)) {
        bool member = llvm::any_of(graph.tasks, [&](const TaskOpInfo &task) {
          return task.op == op && sameGroup(producer, task);
        });
        if (!member) return nullptr;
      } else if (!isMemoryEffectFree(op) &&
                 !isa<memref::AllocOp, memref::AllocaOp>(op)) return nullptr;
    }
    return last;
  }

  // Require matching placements and exact regions across the entire producer group.
  bool matchingWriter(const TaskOpInfo &producer, unsigned index,
                      const TaskOpInfo &later, unsigned write) const {
    unsigned oldCount = 0, newCount = 0;
    Value base = baseOf(producer.actualBuffer[index]);
    for (const auto &owner : graph.tasks)
      if (sameGroup(producer, owner)) ++oldCount;
    for (const auto &owner : graph.tasks) {
      if (!sameGroup(later, owner)) continue;
      ++newCount;
      if (write >= owner.actualBuffer.size() || write >= owner.writes.size() ||
          baseOf(owner.actualBuffer[write]) != base ||
          partitionDim(owner, write) != partitionDim(producer, index) ||
          !outputs.find(owner.op)->second[write].ownership.needsRootGather ||
          !sameOwner(producer, index, {owner.writes[write], &owner}, true))
        return false;
    }
    return oldCount == newCount;
  }

public:
  OwnershipTransferPlan(const DependencyGraph &graph, Operation *scope)
      : graph(graph), scope(scope) {}

  LogicalResult build() {
    for (const auto &task : graph.tasks) {
      auto &list = outputs[task.op];
      for (unsigned i = 0; i < task.writes.size(); ++i)
        list.push_back({decideOutputOwnership(graph, task, i, partitionDim(task, i))});
    }
    collect();
    if (observations.size() > 4096) return success();
    DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
    SymbolTableCollection symbols;
    solver.load<dataflow::DeadCodeAnalysis>();
    solver.load<dataflow::SparseConstantPropagation>();
    solver.load<BufferDemandAnalysis>(symbols, events, scope);
    if (failed(solver.initializeAndRun(scope))) return failure();

    AliasAnalysis aliases(scope);
    aliases.addAnalysisImplementation(ScheduleAllocationAliasAnalysis(scope));
    DominanceInfo dominance(scope);
    for (const auto &task : graph.tasks) {
      if (!ordinary(task) || !outsideLoops(task.op, scope)) continue;
      Operation *end = groupEnd(task);
      if (!end) continue;
      auto *state = solver.lookupState<BufferDemandState>(solver.getProgramPointAfter(end));
      if (!state || !state->ready) continue;
      for (unsigned index = 0; index < task.writes.size(); ++index) {
        if (index >= task.actualBuffer.size() || partitionDim(task, index) < 0) continue;
        Value base = baseOf(task.actualBuffer[index]);
        if (!base || baseOf(task.writes[index]) != base) continue;
        bool privateBuffer = isPrivate(base), ordered = true;
        // Skip if any task observation has an unresolved alias to another buffer.
        for (const auto &use : observations)
          if (use.task && (!use.buffer ||
              (baseOf(use.buffer) != base &&
               !disjointStorage(aliases, base, baseOf(use.buffer)).isProven())))
            ordered = false;
        if (!ordered) continue;

        auto localUntil = [&](Operation *anchor) {
          for (unsigned id : state->uses) {
            const auto &use = observations[id];
            // Anchor's gather restores the contract; still check the anchor's own body.
            if (anchor && anchor != use.op &&
                dominance.properlyDominates(anchor, use.op)) continue;
            if (!use.buffer) return false;
            Value other = baseOf(use.buffer);
            if (other != base && disjointStorage(aliases, base, other).isProven()) continue;
            if (other != base || (use.release && !privateBuffer) ||
                (!use.release && !sameOwner(task, index, use))) return false;
          }
          return true;
        };

        Operation *anchor = nullptr;
        // Coalesce observable versions into the latest matching unconditional writer.
        if (!privateBuffer && task.op->getParentOp() == scope) {
          for (const auto &later : graph.tasks) {
            if (!ordinary(later) || later.op->getParentOp() != scope ||
                !end->isBeforeInBlock(later.op)) continue;
            for (unsigned j = 0; j < later.actualBuffer.size() && j < later.writes.size(); ++j) {
              if (baseOf(later.actualBuffer[j]) != base ||
                  !matchingWriter(task, index, later, j)) continue;
              auto *candidate = groupEnd(later);
              if (candidate && localUntil(candidate) &&
                  (!anchor || anchor->isBeforeInBlock(candidate))) anchor = candidate;
            }
          }
        }
        if (privateBuffer ? !localUntil(nullptr) : !anchor) continue;
        auto &entry = outputs[task.op][index];
        entry.elide = true;
        entry.materializeAt = anchor;
        entry.ownership.kind = OwnershipKind::RetainOwnedShard;
        entry.ownership.needsRootGather = false;
        entry.ownership.needsAllRanksBroadcast = false;
        entry.ownership.reason = privateBuffer
            ? "dataflow: private version used only by its owners"
            : "dataflow: retain version until a later matching writer materializes it";
      }
    }
    return verify();
  }

  LogicalResult verify() const {
    for (const auto &task : graph.tasks)
      for (unsigned i = 0; i < task.writes.size(); ++i) {
        const auto &entry = lookup(task.op, i);
        if (!entry.elide) continue;
        if (!entry.materializeAt) {
          if (isPrivate(baseOf(task.actualBuffer[i]))) continue;
          return task.op->emitError("retained output has no materialization obligation");
        }
        // Chains must move forward in the same block and terminate in a gather.
        bool found = false;
        for (const auto &later : graph.tasks) {
          if (later.op != entry.materializeAt ||
              later.op->getBlock() != task.op->getBlock() ||
              !task.op->isBeforeInBlock(later.op)) continue;
          for (unsigned j = 0; j < later.actualBuffer.size() && j < later.writes.size(); ++j)
            if (baseOf(later.actualBuffer[j]) == baseOf(task.actualBuffer[i])) {
              const auto &next = lookup(later.op, j);
              found |= next.elide ? next.materializeAt != nullptr
                                  : next.ownership.needsRootGather;
            }
        }
        if (!found) return task.op->emitError("retained output has no later materialization");
      }
    return success();
  }

  const OutputTransfer &lookup(Operation *task, unsigned index) const {
    return outputs.find(task)->second[index];
  }
};

} // namespace mlir::dhir
#endif

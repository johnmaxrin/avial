#include "analysis/loopResidency.h"

#include "analysis/accessProof.h"
#include "analysis/depGraph.h"
#include "analysis/bufferValidity.h"
#include "analysis/scheduleAlias.h"
#include "analysis/scheduleControl.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::dhir {
namespace {
using Group = SmallVector<const TaskOpInfo *>;
using Exchanges = SmallVector<InputHaloExchange, 1>;

// The exit transfer rebuilds the cut from loop-external operands. A load,
// region argument, or effectful producer cannot be replayed after the loop.
// verifyCollectiveControl has already checked the range expression language.
bool hasStableCuts(TaskOp task, scf::ForOp loop) {
  llvm::SmallSetVector<Value, 8> work;
  for (Value bound : task.getRangeOperands())
    work.insert(bound);
  for (size_t i = 0; i < work.size(); ++i) {
    Value value = work[i];
    if (loop.isDefinedOutsideOfLoop(value))
      continue;
    Operation *def = value.getDefiningOp();
    if (!def || def->getNumRegions() || !isPure(def))
      return false;
    work.insert(def->operand_begin(), def->operand_end());
  }
  return true;
}

bool sameCuts(const ShardRegion &a, const ShardRegion &b) {
  return equalIndexExpressions(a.start, b.start).isProven() &&
         equalIndexExpressions(a.end, b.end).isProven();
}

bool matchesOwner(Value view, const ShardRegion &owner) {
  if (view == owner.logical || view == owner.written)
    return true;
  return matchesShardSlice(owner, view);
}

// Proves an unconditional full-buffer fill covering [0, dimSize(d)) on all
// dims.
static bool isFullFieldFillLoop(scf::ForOp root, Value field,
                                AliasAnalysis &aliases,
                                ArrayRef<Value> fields) {
  auto type = dyn_cast<MemRefType>(field.getType());
  if (!type || type.getRank() < 1)
    return false;
  SmallVector<scf::ForOp> nest;
  SmallVector<Value> ivs;
  scf::ForOp cur = root;
  while (cur) {
    if (!cur.getInitArgs().empty() || cur.getUnsignedCmp() ||
        getConstantIntValue(cur.getLowerBound()) != std::optional<int64_t>(0) ||
        getConstantIntValue(cur.getStep()) != std::optional<int64_t>(1))
      return false;
    int64_t d = nest.size();
    if (d >= type.getRank())
      return false;
    auto eq = ValueBoundsConstraintSet::areEqual(
        ValueBoundsConstraintSet::Variable(cur.getUpperBound()),
        ValueBoundsConstraintSet::Variable(field, d));
    if (failed(eq) || !*eq)
      return false;
    nest.push_back(cur);
    ivs.push_back(cur.getInductionVar());
    scf::ForOp next;
    bool bad = false;
    for (Operation &op : cur.getBody()->without_terminator()) {
      if (auto inner = dyn_cast<scf::ForOp>(op)) {
        if (next) {
          bad = true;
          break;
        }
        next = inner;
      } else if (d + 1 < type.getRank() &&
                 (op.getNumRegions() || !isMemoryEffectFree(&op))) {
        bad = true;
        break;
      }
    }
    if (bad)
      return false;
    cur = next;
  }
  if (int64_t(nest.size()) != type.getRank())
    return false;
  bool sawStore = false, ok = true;
  for (Operation &op : nest.back().getBody()->without_terminator()) {
    if (auto st = dyn_cast<memref::StoreOp>(op)) {
      if (st.getMemRef() != field || st.getIndices().size() != ivs.size()) {
        ok = false;
        break;
      }
      for (auto [idx, iv] : llvm::zip(st.getIndices(), ivs))
        if (idx != iv)
          ok = false;
      sawStore = true;
    } else if (auto ld = dyn_cast<memref::LoadOp>(op)) {
      for (Value f : fields)
        if (!disjointStorage(aliases, f, uniqueBufferBase(ld.getMemRef()))
                 .isProven())
          ok = false;
    } else if (op.getNumRegions() || !isMemoryEffectFree(&op)) {
      ok = false;
    }
  }
  return ok && sawStore;
}

// One proof for absolute and rebased tasks, regardless of field count. No
// decisions are published until all readers, writers and backedges pass.
class LoopProof {
  Operation *scope;
  const DependencyGraph &graph;
  const ShardRegions &regions;
  const ShardAccesses &accesses;
  scf::ForOp loop;
  ArrayAttr devices;
  AliasAnalysis aliases;
  DenseMap<Operation *, unsigned> placements;
  llvm::MapVector<int64_t, Group> groups;
  llvm::SetVector<Value> fields;
  DenseMap<Value, unsigned> ids;
  DenseMap<Value, SmallVector<const ShardRegion *>> owners;
  ValidityEvents events;

  bool disjoint(Value a, Value b) {
    return disjointStorage(aliases, a, b).isProven() ||
           graph.provesDisjoint(loop, a, b);
  }

  const ShardRegion &cuts(const TaskOpInfo *task) const {
    return regions.find(task->op)->second.front();
  }

  bool collectOwners() {
    if (!loop.getInitArgs().empty() || loop.getUnsignedCmp() || !devices ||
        devices.empty())
      return false;
    DenseMap<int64_t, unsigned> groupLevel;
    for (auto [level, members] : llvm::enumerate(graph.levels)) {
      for (size_t index : members) {
        const auto &info = graph.tasks[index];
        if (!loop->isAncestor(info.op))
          continue;
        auto task = cast<TaskOp>(info.op);
        if (task->getParentOp() != loop || !info.shardGroup || info.isGPU() ||
            task->hasAttr("partialReduce") || info.actualBuffer.empty() ||
            graph.guardedGroups.contains(info.emissionGroup))
          return false;
        // The input action and its full-refresh alternative must both run
        // before *any* owner in this group starts consuming the field.
        auto [it, inserted] = groupLevel.try_emplace(info.repId, level);
        if (!inserted && it->second != level)
          return false;
        auto &group = groups[info.repId];
        unsigned node = group.size();
        if (node >= devices.size() || devices[node] != task.getTarget())
          return false;
        if (!hasStableCuts(task, loop))
          return false;
        if (node &&
            !equalIndexExpressions(cuts(group.back()).end, cuts(&info).start)
                 .isProven())
          return false;
        group.push_back(&info);
        placements[task] = node;
        for (const ShardRegion &region : regions.find(info.op)->second) {
          Value field = region.logical;
          if (uniqueBufferBase(field) != field ||
              !definedOutsideScope(field, loop) ||
              !cast<MemRefType>(field.getType()).getLayout().isIdentity())
            return false;
          if (fields.insert(field)) {
            if (fields.size() > 64)
              return false;
            ids[field] = fields.size() - 1;
            owners[field].resize(devices.size());
          }
          auto &known = owners[field][node];
          if (known &&
              (known->axis != region.axis || !sameCuts(*known, region)))
            return false;
          known = &region;
          // Even a conditional store can dirty part of the slab.
          events[task].write.push_back(ids[field]);
        }
      }
    }
    if (fields.empty() || llvm::any_of(groups, [&](const auto &entry) {
          return entry.second.size() != devices.size();
        }))
      return false;
    for (Value a : fields) {
      for (auto *owner : owners[a])
        if (!owner || owner->axis != owners[a].front()->axis)
          return false;
      for (Value b : fields)
        if (a != b && !disjoint(a, b))
          return false;
    }
    return true;
  }

  // A missing relation disables residency. A proven contradiction in a saved
  // task is an error and must not be treated as a declined optimization.
  FailureOr<bool> collectReads(const Group &group, Exchanges &actions) {
    DenseMap<Value, unsigned> byField;
    for (auto [node, info] : llvm::enumerate(group)) {
      auto task = cast<TaskOp>(info->op);
      for (const auto &access : accesses.find(task)->second) {
        if (access.isWrite)
          continue; // Already checked by verifyShardWriters.
        Value view = resolveTaskOperand(task, access.memref);
        if (!view || (!llvm::is_contained(info->writes, view) &&
                      !llvm::is_contained(info->reads, view)))
          return false;
        Value base = uniqueBufferBase(view);
        if (!base)
          return false;
        if (!ids.contains(base)) {
          if (llvm::any_of(fields,
                           [&](Value field) { return !disjoint(field, base); }))
            return false;
          continue;
        }
        auto owner = *owners[base][node];
        const auto &range = cuts(info);
        if (!sameCuts(owner, range) || !matchesOwner(view, owner))
          return false;
        // Use the dominating cuts of the actual access. The equal writer
        // expression can occur later, beyond the scope of this band.
        owner.start = range.start;
        owner.end = range.end;
        // All endpoints in this contiguous group are checked before any
        // participant consumes its inputs. The final endpoint therefore
        // bounds every IV, including IVs of dynamically sized subranges.
        auto delta = getShardDisplacement(access.op, owner, view,
                                          cuts(group.back()).end);
        if (failed(delta) || *delta == INT64_MIN)
          return false;
        if (*delta == 0)
          continue;
        if (view != base || llvm::is_contained(info->actualBuffer, base))
          return false;
        if (!task->hasAttr("stencil") ||
            task->getAttrOfType<IntegerAttr>("stencilPartitionDim").getInt() !=
                owner.axis)
          return false;
        StringRef side = *delta < 0 ? "haloLeft" : "haloRight";
        int64_t need = std::abs(*delta);
        auto declared = task->getAttrOfType<IntegerAttr>(side).getInt();
        if (need > declared) {
          task.emitOpError()
              << side << " = " << declared << " does not cover input " << base
              << " on axis " << owner.axis << " (required depth " << need
              << ")";
          return failure();
        }
        auto [it, inserted] = byField.try_emplace(base, actions.size());
        if (inserted) {
          auto &action =
              actions.emplace_back(InputHaloExchange{base, owner.axis, {}});
          // Always use values defined before this level. An adjacent owner
          // might never read this field, but can still owe its neighbor data.
          for (auto *member : group) {
            const auto &range = cuts(member);
            if (!sameCuts(range, *owners[base][placements[member->op]]))
              return false;
            action.owners.push_back({range.start, range.end});
          }
        }
        auto &demand = actions[it->second].owners[node];
        demand.left = std::max(demand.left, -*delta);
        demand.right = std::max(demand.right, *delta);
      }
    }
    return true;
  }

  bool checkValidity() {
    // Only full replicated copies outside the loop establish initial validity.
    auto invalidate = [&](Operation *op, Value value = {}) {
      for (Value field : fields)
        if (!value || !disjointStorage(aliases, field, uniqueBufferBase(value))
                           .isProven())
          events[op].invalidate.push_back(ids[field]);
    };
    bool serialObservation = false;
    scope->walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (op == scope || isa<DisjointOp, AllDisjointOp>(op))
        return WalkResult::advance();
      if (placements.count(op))
        return WalkResult::skip();
      if (auto copy = dyn_cast<memref::CopyOp>(op)) {
        if (!loop->isAncestor(op) && ids.count(copy.getTarget())) {
          bool independent = llvm::all_of(fields, [&](Value f) {
            return disjointStorage(aliases, f,
                                   uniqueBufferBase(copy.getSource()))
                .isProven();
          });
          if (independent)
            events[op].initialize.push_back(ids[copy.getTarget()]);
          else
            invalidate(op, copy.getTarget());
        } else
          invalidate(op, copy.getTarget());
        if (loop->isAncestor(op))
          serialObservation = true;
        return WalkResult::skip();
      }
      if (auto forOp = dyn_cast<scf::ForOp>(op)) {
        if (!loop->isAncestor(op) && forOp != loop) {
          for (Value field : fields) {
            if (isFullFieldFillLoop(forOp, field, aliases,
                                    fields.getArrayRef())) {
              events[forOp].initialize.push_back(ids[field]);
              return WalkResult::skip();
            }
          }
        }
        return WalkResult::advance();
      }
      if (isa<scf::IfOp>(op))
        return WalkResult::advance();
      if (isa<TaskOp, CallOpInterface>(op)) {
        invalidate(op);
        return WalkResult::skip();
      }
      if (auto memory = dyn_cast<MemoryEffectOpInterface>(op)) {
        SmallVector<MemoryEffects::EffectInstance> effects;
        memory.getEffects(effects);
        for (const auto &effect : effects) {
          if (isa<MemoryEffects::Allocate>(effect.getEffect()))
            continue;
          Value value = effect.getValue();
          if (!value || !isa<MemRefType>(value.getType())) {
            invalidate(op);
            continue;
          }
          if (isa<MemoryEffects::Read>(effect.getEffect())) {
            if (loop->isAncestor(op))
              for (Value field : fields)
                if (!disjointStorage(aliases, field, uniqueBufferBase(value))
                         .isProven())
                  serialObservation = true;
          } else
            invalidate(op, value);
        }
      } else if (!isMemoryEffectFree(op) && !isa<dhir::YieldOp>(op)) {
        invalidate(op);
        return WalkResult::skip();
      }
      return WalkResult::advance();
    });
    if (serialObservation)
      return false;
    // Entry memref args start replicated; fresh local allocs start
    // uninitialized.
    SmallVector<unsigned> entryValid;
    for (Value field : fields)
      if (auto arg = dyn_cast<BlockArgument>(field);
          arg && arg.getOwner() == &scope->getRegion(0).front())
        entryValid.push_back(ids[field]);
    DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
    solver.load<dataflow::DeadCodeAnalysis>();
    solver.load<dataflow::SparseConstantPropagation>();
    solver.load<BufferValidityAnalysis>(events, entryValid);
    if (failed(solver.initializeAndRun(scope)))
      return false;
    // Every field has an owning writer in this loop and may be refreshed
    // wholesale, including untouched borders and conditionally written cells.
    // Requiring it to remain valid across each task also covers zero trips.
    auto validAt = [&](ProgramPoint *point) {
      auto *state = solver.lookupState<BufferValidityState>(point);
      return state && state->ready && llvm::all_of(fields, [&](Value field) {
               return state->valid.contains(ids[field]);
             });
    };
    for (const auto &entry : placements)
      if (!validAt(solver.getProgramPointBefore(entry.first)))
        return false;
    return validAt(solver.getProgramPointAfter(loop));
  }

public:
  LoopProof(Operation *scope, const DependencyGraph &graph,
            const ShardRegions &regions, const ShardAccesses &accesses,
            scf::ForOp loop, ArrayAttr devices)
      : scope(scope), graph(graph), regions(regions), accesses(accesses),
        loop(loop), devices(devices), aliases(scope) {
    aliases.addAnalysisImplementation(ScheduleAllocationAliasAnalysis(scope));
  }

  FailureOr<bool> analyze(DenseMap<Operation *, Exchanges> &inputs,
                          bool print) {
    if (!collectOwners()) {
      if (print)
        llvm::errs() << "[residency] unable to prove common owners\n";
      return false;
    }
    DenseMap<Operation *, Exchanges> pending;
    bool multiple = false;
    for (auto &entry : groups) {
      Exchanges actions;
      auto legal = collectReads(entry.second, actions);
      if (failed(legal))
        return failure();
      if (!*legal) {
        if (print)
          llvm::errs() << "[residency] unable to prove read footprint of group "
                       << entry.first << "\n";
        return false;
      }
      if (!actions.empty()) {
        multiple |= actions.size() > 1;
        pending[entry.second.front()->op] = std::move(actions);
      }
    }
    // Without faces, no owner reads a different owner's version. Deferring
    // assembly preserves the eager execution by induction on each slab,
    // provided the output planner also excludes serial conflicts. This does
    // not establish initial availability for the computation itself.
    if (pending.empty())
      return true;
    if (!checkValidity()) {
      if (print)
        llvm::errs() << "[residency] unproved field validity\n";
      return false;
    }
    if (print) {
      llvm::errs() << "[residency] checked " << (multiple ? "multi" : "single")
                   << "-field loop: " << fields.size() << " owned buffers, "
                   << placements.size() << " tasks\n";
      for (auto &entry : groups)
        for (auto &action : pending[entry.second.front()->op])
          for (auto [node, demand] : llvm::enumerate(action.owners))
            llvm::errs() << "[halo-demand] repId=" << entry.first
                         << " node=" << node << " field=" << ids[action.base]
                         << " left=" << demand.left << " right=" << demand.right
                         << "\n";
    }
    for (auto &entry : pending) {
      // Reads at the two outer borders see replicated, unwritten storage.
      // They alone require no communication (including for a single node).
      for (auto &action : entry.second) {
        action.owners.front().left = action.owners.back().right = 0;
        if (llvm::any_of(action.owners, [](const HaloOwner &owner) {
              return owner.left || owner.right;
            }))
          inputs[entry.first].push_back(std::move(action));
      }
    }
    return true;
  }
};
} // namespace

LogicalResult LoopResidencyPlan::build(Operation *scope,
                                       const DependencyGraph &graph,
                                       const ShardRegions &regions,
                                       const ShardAccesses &accesses,
                                       bool print) {
  auto module = scope->getParentOfType<ModuleOp>();
  if (!module)
    return success();
  auto devices = module->getAttrOfType<ArrayAttr>("dhir.target_devices");
  llvm::SetVector<Operation *> candidates;
  for (const auto &task : graph.tasks)
    if (isa<scf::ForOp>(task.op->getParentOp()) &&
        !nearestEnclosingSerialLoop(task.op->getParentOp()))
      candidates.insert(task.op->getParentOp());
  for (Operation *candidate : candidates) {
    LoopProof proof(scope, graph, regions, accesses,
                    cast<scf::ForOp>(candidate), devices);
    auto resident = proof.analyze(inputs, print);
    if (failed(resident))
      return failure();
    if (*resident)
      loops.insert(candidate);
  }
  return success();
}
} // namespace mlir::dhir

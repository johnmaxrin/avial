#include "analysis/loopResidency.h"

#include "analysis/accessProof.h"
#include "analysis/accessDependence.h"
#include "analysis/depGraph.h"
#include "analysis/bufferAvailability.h"
#include "analysis/bodyWrites.h"
#include "analysis/collectiveControl.h"
#include "analysis/scheduleObservations.h"
#include "analysis/scheduleAlias.h"
#include "analysis/scheduleControl.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::dhir {
namespace {
using Group = ArrayRef<TaskOpInfo>;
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
  llvm::SetVector<Value> readOnly;
  SmallVector<Group> groups;
  llvm::SetVector<Value> fields;
  DenseMap<Value, unsigned> ids;
  DenseMap<Value, SmallVector<const ShardRegion *>> owners;

  bool disjoint(Value a, Value b) {
    return disjointStorage(aliases, a, b).isProven() ||
           graph.guards.provesDisjoint(loop, a, b);
  }

  const ShardRegion &cuts(const TaskOpInfo &task) const {
    return regions.find(task.op)->second.front();
  }

  bool collectOwners() {
    if (!loop.getInitArgs().empty() || loop.getUnsignedCmp() || !devices ||
        devices.empty())
      return false;
    // The scheduler has already established a common block, a single
    // completion level and corresponding destinations in each group.
    for (const auto &leader : graph.tasks) {
      auto group = graph.shards(leader);
      if (&leader != &group.front() || !loop->isAncestor(leader.op))
        continue;
      if (leader.writes.empty() || leader.op->getParentOp() != loop ||
          leader.op->hasAttr("partialReduce") ||
          graph.guardedGroups.contains(leader.emissionGroup) ||
          !graph.hasContiguousOwners(leader, devices))
        return false;
      groups.push_back(group);
      for (auto [node, info] : llvm::enumerate(group)) {
        auto task = cast<TaskOp>(info.op);
        if (info.touchesUnknownMemory || !hasStableCuts(task, loop))
          return false;
        for (const ShardRegion &region : regions.find(info.op)->second) {
          Value field = region.logical;
          if (region.axis < 0 || uniqueBufferBase(field) != field ||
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
        }
      }
    }
    if (fields.empty())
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
  FailureOr<bool> collectReads(Group group, Exchanges &actions) {
    DenseMap<Value, unsigned> byField;
    for (auto [node, info] : llvm::enumerate(group)) {
      auto task = cast<TaskOp>(info.op);
      for (const auto &access : accesses.find(task)->second) {
        if (access.isWrite)
          continue; // Already checked by verifyShardWriters.
        Value view = resolveTaskOperand(task, access.memref);
        if (!view || (!llvm::is_contained(info.writes, view) &&
                      !llvm::is_contained(info.reads, view)))
          return false;
        Value base = uniqueBufferBase(view);
        if (!base || !isSameOrSafeViewOf(view, base))
          return false;
        if (!ids.contains(base)) {
          if (llvm::any_of(fields,
                           [&](Value field) { return !disjoint(field, base); }))
            return false;
          if (node && isFreshAllocation(base))
            readOnly.insert(base);
          continue;
        }
        auto owner = *owners[base][node];
        if (shardOwnsView(owner, view))
          continue;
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
        if (view != base || llvm::is_contained(info.actualBuffer, base))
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
          for (auto [ownerNode, member] : llvm::enumerate(group)) {
            const auto &range = cuts(member);
            if (!sameCuts(range, *owners[base][ownerNode]))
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

  // A write-only field can start empty if the first group covers it. The
  // owner partition only proves containment. Each actual store must visit
  // every coordinate, unconditionally and with unit stride.
  bool startsWithFullWrite(Value field) {
    if (!ids.contains(field) ||
        cast<MemRefType>(field.getType()).getRank() != 1)
      return false;
    const auto &ranges = owners[field];
    if (getConstantIntValue(ranges.front()->start) != 0 ||
        !matchesDimension(ranges.back()->end, field, 0))
      return false;
    for (Group group : groups) {
      bool writes = llvm::is_contained(group.front().actualBuffer, field);
      for (auto [node, info] : llvm::enumerate(group)) {
        auto task = cast<TaskOp>(info.op);
        bool covers = false;
        for (const auto &access : accesses.find(task)->second) {
          Value view = resolveTaskOperand(task, access.memref);
          if (uniqueBufferBase(view) != field)
            continue;
          if (!access.isWrite)
            return false;
          Operation *band = access.op->getParentOp();
          auto parallel = dyn_cast<scf::ParallelOp>(band);
          if (band->getParentOp() != task ||
              !(isa<scf::ForOp>(band) ||
                (parallel && parallel.getNumLoops() == 1)))
            continue;
          auto delta = getShardDisplacement(access.op, *ranges[node], view, {});
          covers |= succeeded(delta) && *delta == 0;
        }
        if (writes && !covers)
          return false;
      }
      if (writes)
        return true;
    }
    return false;
  }

  // Read the preheader once. The inventory excludes serial clobbers on
  // every iteration. Each subsequent version stays on its fixed owner,
  // with the checked face exchanges supplying cross-owner reads. Include
  // read-only inputs and old bytes of conditionally written fields.
  bool checkInitialVersions(ScheduleObservations &inventory,
                            const BufferAvailability &available,
                            ArrayRef<Value> initial) {
    for (Value field : llvm::concat<const Value>(fields, readOnly)) {
      if (inventory.demand(groups.front().front().op, field, graph)
              .serialConflictInLoop)
        return false;
      // The ownership proof for external storage is relative to the eager
      // schedule. It cannot authorize reading or publishing an entry buffer.
      if (!isFreshAllocation(field)) {
        // A previous modification (even through another argument) can
        // invalidate eager owner rows before this loop. Do not retain them.
        if (!isa<BlockArgument>(field))
          return false;
        for (const auto &use : inventory.all()) {
          if (use.kind == BufferObservation::Read ||
              use.kind == BufferObservation::RootRead ||
              loop->isAncestor(use.op) || precedesVersion(use.op, loop) ||
              inMutuallyExclusiveRankAgreedBranch(loop, use.op, scope,
                                                  graph.guards))
            continue;
          // The schedule planner already requires a previous group to
          // serve the same owner or to publish before a nonlocal reader.
          // This says nothing about writes outside the task schedule.
          if (use.kind == BufferObservation::Task && use.base == field &&
              precedesVersion(loop, use.op))
            continue;
          if (!use.base || !disjoint(field, use.base))
            return false;
        }
        continue;
      }
      if (!definedOutsideScope(field, loop))
        return false;
      if (startsWithFullWrite(field))
        continue;
      switch (available.before(loop, field)) {
      case Availability::Replicated:
        break;
      case Availability::NodeZero:
        if (devices.size() > 1 && !llvm::is_contained(initial, field))
          return false;
        break;
      case Availability::Unknown:
      case Availability::Scheduled:
        return false;
      }
    }
    return true;
  }

public:
  LoopProof(Operation *scope, const DependencyGraph &graph,
            const ShardRegions &regions, const ShardAccesses &accesses,
            scf::ForOp loop, ArrayAttr devices)
      : scope(scope), graph(graph), regions(regions), accesses(accesses),
        loop(loop), devices(devices), aliases(scope) {
    aliases.addAnalysisImplementation(ScheduleAllocationAliasAnalysis(scope));
  }

  // The inventory describes observed views. A completion can also replace
  // the entire logical destination, even when only a slice was observed.
  // Exempt only the verified writer group and its exact output slot.
  bool otherOutputsSeparated(Operation *at, Value field,
                             const TaskOpInfo &writer, unsigned slot) {
    for (const auto &member : graph.tasks) {
      if (!at->isAncestor(member.op))
        continue;
      bool sameGroup = &graph.shards(member).front() == &writer;
      for (auto [index, output] : llvm::enumerate(member.actualBuffer)) {
        if (sameGroup && index == slot && output == field)
          continue;
        if (!graph.guards.provesSeparated(aliases, at, field, output))
          return false;
      }
    }
    return true;
  }

  // Independent fallback for a field with one unconditional writer
  // group. The full loop proof above is still required for halos, private
  // storage and cooperating writers. A peer may keep its slab only if
  // every actual reader, including a nested loop, uses that same owner.
  struct FieldProof {
    bool isolated = false;
    bool local = false;
  };
  FieldProof analyzeField(const TaskOpInfo &writer, unsigned slot,
                          const ScheduleObservations &inventory) {
    Value field = writer.actualBuffer[slot];
    auto arg = dyn_cast<BlockArgument>(field);
    if (!arg || arg.getOwner() != &scope->getRegion(0).front() ||
        !cast<MemRefType>(field.getType()).getLayout().isIdentity() ||
        loop.getUnsignedCmp() || !loop.getInitArgs().empty() ||
        writer.op->getParentOp() != loop || !devices ||
        graph.guardedGroups.contains(writer.emissionGroup) ||
        !graph.hasContiguousOwners(writer, devices) ||
        regions.find(writer.op)->second[slot].axis < 0 ||
        !otherOutputsSeparated(loop, field, writer, slot))
      return {};
    for (const auto &use : inventory.all()) {
      if (!loop->isAncestor(use.op))
        continue;
      if (!use.base)
        return {};
      if (use.base != field) {
        if (!graph.guards.provesSeparated(aliases, loop, field, use.view))
          return {};
      } else if (use.kind != BufferObservation::Task)
        return {};
    }
    bool local = llvm::all_of(graph.shards(writer), [&](const auto &member) {
      return hasStableCuts(cast<TaskOp>(member.op), loop);
    });
    for (const auto &member : graph.tasks) {
      if (!local)
        break;
      if (member.touchesUnknownMemory)
        return {};
      if (!loop->isAncestor(member.op))
        continue;
      auto task = cast<TaskOp>(member.op);
      auto *owner = graph.owner(writer, task.getTarget());
      if (!owner)
        return {};
      const auto &region = regions.find(owner->op)->second[slot];
      for (const auto &access : accesses.find(member.op)->second) {
        if (access.isWrite)
          continue;
        Value view = resolveTaskOperand(task, access.memref);
        if (graph.guards.provesSeparated(aliases, loop, field, view))
          continue;
        // A reader in a different group must follow the producer in
        // each iteration. It cannot rely on an unseeded first iteration.
        auto *anchor = loop.getBody()->findAncestorOpInBlock(*member.op);
        if (!isSameOrSafeViewOf(view, field) ||
            (&graph.shards(member).front() != &writer &&
             (!anchor ||
              !graph.shards(writer).back().op->isBeforeInBlock(anchor))) ||
            !shardOwnsRead(region, task, access, view))
          local = false;
      }
    }
    return {true, local};
  }

  // Lift a seed across an unconditional, nonempty inner loop. An eager
  // writer restores the complete version each time. Retained owners must
  // keep identical coordinates and be the only observers of dirty data.
  scf::ForOp seedScope(const TaskOpInfo &writer, unsigned slot, bool local,
                       const ScheduleObservations &inventory) {
    auto parent = dyn_cast<scf::ForOp>(loop->getParentOp());
    if (!parent || !parent.getInitArgs().empty() || parent.getUnsignedCmp())
      return loop;
    auto trips =
        cast<LoopLikeOpInterface>(loop.getOperation()).getStaticTripCount();
    Value field = writer.actualBuffer[slot];
    if (!trips || trips->isZero() ||
        !otherOutputsSeparated(parent, field, writer, slot))
      return loop;
    if (local && !llvm::all_of(graph.shards(writer), [&](const auto &member) {
          return hasStableCuts(cast<TaskOp>(member.op), parent);
        }))
      return loop;
    for (const auto &use : inventory.all()) {
      if (!parent->isAncestor(use.op) || loop->isAncestor(use.op))
        continue;
      if (graph.guards.provesSeparated(aliases, parent, field, use.view))
        continue;
      if (local || use.kind != BufferObservation::Task || use.base != field)
        return loop;
      const auto &task = inventory.taskInfo(cast<TaskOp>(use.op));
      if (task.touchesUnknownMemory)
        return loop;
    }
    return parent;
  }

  // A publication replaces the peer's former contents. Even a private
  // allocation can have a serial user relying on those local bytes. Check
  // the entire input set before committing to an eager or resident path.
  LogicalResult verifyPublications(ScheduleObservations &inventory,
                                   const BufferAvailability &available,
                                   ArrayRef<Value> initial) {
    if (initial.empty())
      return success();
    DenseSet<Value> published(initial.begin(), initial.end());
    DenseSet<Value> outputs;
    llvm::SetVector<Value> required(initial.begin(), initial.end());
    for (const auto &member : graph.tasks) {
      if (!loop->isAncestor(member.op))
        continue;
      for (Value output : member.actualBuffer)
        outputs.insert(uniqueBufferBase(output));
      auto task = cast<TaskOp>(member.op);
      if (task.getTarget() == devices[0])
        continue;
      SmallVector<std::pair<Value, Value>> reads;
      bool consumes = false;
      for (const auto &access : accesses.find(task)->second) {
        if (access.isWrite)
          continue;
        Value view = resolveTaskOperand(task, access.memref);
        Value base = uniqueBufferBase(view);
        reads.emplace_back(view, base);
        consumes |= published.contains(base);
      }
      if (!consumes)
        continue;
      // A peer computing an index from two divergent copies of the same
      // source can go out of bounds if only one of the copies is replaced.
      // The availability solver tracks allocations. A schedule argument
      // may instead carry a still-valid replicated entry promise.
      for (auto [view, base] : reads) {
        if (!base || !isSameOrSafeViewOf(view, base) ||
            (!published.contains(base) &&
             available.before(loop, base) != Availability::Replicated &&
             !inventory.replicatedEntry(task, base, {view}, graph.guards)))
          return task.emitOpError(
              "cannot mix published and unproved loop inputs on a peer");
        if (isFreshAllocation(base))
          required.insert(base);
      }
    }
    // All fields start common after publication. The serial observation
    // below forces every preceding group writer to deliver its result.
    // Close the invariant over serial updates as well. A loaded value may
    // flow only into checked updates, never into unrelated peer computation.
    DenseMap<Operation *, bool> updates;
    auto update = [&](Operation *op) {
      auto [it, inserted] = updates.try_emplace(op, false);
      if (inserted) {
        if (Value target = getReplicatedUpdateTarget(op, loop, published)) {
          it->second = true;
          outputs.insert(target);
        }
      }
      return it->second;
    };
    for (Value field : required) {
      Operation *conflict = nullptr;
      inventory.forPotentialUses(field, [&](const BufferObservation &use) {
        if (conflict || use.kind == BufferObservation::Task ||
            use.kind == BufferObservation::RootRead ||
            precedesVersion(loop, use.op) ||
            inMutuallyExclusiveRankAgreedBranch(loop, use.op, scope,
                                                graph.guards))
          return;
        bool inside = loop->isAncestor(use.op);
        if (use.kind == BufferObservation::Read) {
          if (!published.contains(field) || isOpTriviallyDead(use.op))
            return;
          auto access = getAccessOperands(use.op);
          if (inside && access && !access->writes &&
              llvm::all_of(use.op->getUsers(), update))
            return;
          // A post-loop copy or convergence observation is an explicit consumer
          // of the assembled result. A read-only input has no such producer.
          if (!inside && outputs.contains(field) && use.base == field &&
              isa<memref::CopyOp, ObserveOp>(use.op))
            return;
        } else if (inside && use.kind == BufferObservation::Write &&
                   update(use.op))
          return;
        else if (!inside && (use.kind == BufferObservation::Release ||
                             use.kind == BufferObservation::Write))
          return;
        conflict = use.op;
      });
      if (conflict)
        return conflict->emitOpError(
            "serial effect conflicts with private loop input publication");
    }
    return success();
  }

  FailureOr<bool> analyze(DenseMap<Operation *, Exchanges> &inputs,
                          ScheduleObservations &inventory,
                          const BufferAvailability &available,
                          ArrayRef<Value> initial, bool print) {
    if (!collectOwners()) {
      if (print)
        llvm::errs() << "[residency] unable to prove common owners\n";
      return false;
    }
    DenseMap<Operation *, Exchanges> pending;
    bool multiple = false;
    for (Group group : groups) {
      Exchanges actions;
      auto legal = collectReads(group, actions);
      if (failed(legal))
        return failure();
      if (!*legal) {
        if (print)
          llvm::errs() << "[residency] unable to prove read footprint of group "
                       << group.front().repId << "\n";
        return false;
      }
      if (!actions.empty()) {
        multiple |= actions.size() > 1;
        pending[group.front().op] = std::move(actions);
      }
    }
    if (!checkInitialVersions(inventory, available, initial)) {
      if (print)
        llvm::errs()
            << "[residency] unproved field validity or serial conflict\n";
      return false;
    }
    if (pending.empty())
      return true;
    if (print) {
      llvm::errs() << "[residency] checked " << (multiple ? "multi" : "single")
                   << "-field loop: " << fields.size() << " owned buffers, "
                   << groups.size() * devices.size() << " tasks\n";
      for (Group group : groups)
        for (auto &action : pending[group.front().op])
          for (auto [node, demand] : llvm::enumerate(action.owners))
            llvm::errs() << "[halo-demand] repId=" << group.front().repId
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
                                       ScheduleObservations &inventory,
                                       const EntryInputs &entries, bool print) {
  auto module = scope->getParentOfType<ModuleOp>();
  if (!module)
    return success();
  auto devices = module->getAttrOfType<ArrayAttr>("dhir.target_devices");
  // Publication supplies an input even when a conditional writer, moving
  // cuts or an intervening observation prevents deferring any output.
  // Inventory order fixes the collective sequence independently of hashing.
  llvm::MapVector<Operation *, llvm::SetVector<Value>> candidates;
  for (const auto &task : graph.tasks) {
    Operation *loop = nearestEnclosingSerialLoop(task.op);
    if (!isa_and_nonnull<scf::ForOp>(loop) || nearestEnclosingSerialLoop(loop))
      continue;
    auto &initial = candidates[loop];
    // The root already has its own entry version. Only peer tasks can
    // require a preheader copy. Keep the loop for exit demand analysis.
    if (!task.node)
      continue;
    auto consider = [&](Value view) {
      Value base = uniqueBufferBase(view);
      if (isFreshAllocation(base) && definedOutsideScope(base, loop) &&
          isSameOrSafeViewOf(view, base))
        initial.insert(base);
    };
    for (Value field : task.actualBuffer)
      consider(field);
    for (const auto &access : accesses.find(task.op)->second)
      if (!access.isWrite)
        consider(resolveTaskOperand(cast<TaskOp>(task.op), access.memref));
  }

  if (candidates.empty() && llvm::none_of(graph.tasks, [](const auto &t) {
        return isa<scf::ForOp>(t.op->getParentOp());
      }))
    return success();
  const auto &available = *inventory.available;
  for (auto &[candidate, fields] : candidates) {
    if (devices && devices.size() > 1 && !fields.empty() &&
        hasUniformDistributionDomain(candidate)) {
      for (Value field : fields)
        if (available.before(candidate, field) == Availability::NodeZero &&
            isPrivateAllocation(field, scope) &&
            cast<MemRefType>(field.getType()).getLayout().isIdentity() &&
            supportsRuntimeDisjointLayout(field))
          publications[candidate].insert(field);
    }
    LoopProof proof(scope, graph, regions, accesses,
                    cast<scf::ForOp>(candidate), devices);
    if (failed(proof.verifyPublications(inventory, available,
                                        initialPublications(candidate))))
      return failure();
    auto resident = proof.analyze(inputs, inventory, available,
                                  initialPublications(candidate), print);
    if (failed(resident))
      return failure();
    if (*resident)
      loops.insert(candidate);
  }
  // A peer read or a partial overwrite can require the old bytes. Index
  // those obligations once per block, including readers in other groups.
  DenseSet<std::pair<Block *, Value>> needed;
  for (const auto &[task, fields] : entries)
    for (Value field : fields)
      needed.insert({task->getBlock(), field});

  for (const auto &writer : graph.tasks) {
    auto loop = dyn_cast<scf::ForOp>(writer.op->getParentOp());
    if (!loop || &graph.shards(writer).front() != &writer)
      continue;
    LoopProof proof(scope, graph, regions, accesses, loop, devices);
    for (unsigned slot = 0; slot < writer.actualBuffer.size(); ++slot) {
      Value field = writer.actualBuffer[slot];
      auto result = contains(loop)
                        ? LoopProof::FieldProof{}
                        : proof.analyzeField(writer, slot, inventory);
      if (result.local)
        fixed.insert({loop, field});
      if (!needed.contains({writer.op->getBlock(), field}))
        continue;

      // Only an isolated writer that itself needs a seed may use a
      // partial collective. A general preheader refresh alone says
      // nothing about the unchanged complement on later iterations.
      if (result.isolated &&
          llvm::any_of(graph.shards(writer), [&](const auto &member) {
            return llvm::is_contained(entries.find(member.op)->second, field);
          })) {
        auto home = proof.seedScope(writer, slot, result.local, inventory);
        publications[home].insert(field);
        seeded.insert({loop, field});
        continue;
      }
      auto demand = inventory.demand(writer.op, field, graph);
      if (!demand.serialConflictInLoop && !demand.unresolvedAlias)
        publications[loop].insert(field);
    }
  }
  return success();
}
} // namespace mlir::dhir

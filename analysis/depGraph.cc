#include "analysis/scheduleAlias.h"
#include "analysis/depGraph.h"
#include "analysis/placementDemand.h"

#include "analysis/bodyWrites.h"
#include "analysis/collectiveControl.h"
#include "analysis/scheduleControl.h"
#include "analysis/scheduleObservations.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"

#include <map>
#include <optional>
#include <string>

namespace mlir {
namespace dhir {

// The nearest serial loop enclosing `op`, or null.  This is the loop a
// deferred sync would be emitted after.
mlir::Operation *nearestEnclosingSerialLoop(mlir::Operation *op) {
  for (mlir::Operation *p = op->getParentOp(); p; p = p->getParentOp()) {
    if (isa<LoopLikeOpInterface>(p))
      return p;
    if (mlir::isa<mlir::dhir::ScheduleOp>(p))
      return nullptr;
  }
  return nullptr;
}

bool precedesVersion(Operation *producer, Operation *observer) {
  for (Operation *anchor = producer; anchor; anchor = anchor->getParentOp()) {
    Block *block = anchor->getBlock();
    if (!block)
      return false;
    auto *prior = block->findAncestorOpInBlock(*observer);
    if (!prior)
      continue;
    if (prior == anchor || !prior->isBeforeInBlock(anchor))
      return false;
    for (auto *parent = block->getParentOp(); parent;
         parent = parent->getParentOp()) {
      if (isa<ScheduleOp>(parent))
        return true;
      if (!isa<scf::IfOp, DisjointOp>(parent))
        return false;
    }
  }
  return false;
}

bool inMutuallyExclusiveRankAgreedBranch(mlir::Operation *origin,
                                         mlir::Operation *candidate,
                                         mlir::Operation *scope,
                                         const ScheduleGuards &guards) {
  if (!origin || !candidate || !scope)
    return false;
  for (mlir::Operation *p = origin; p && p != scope; p = p->getParentOp()) {
    if (auto entry = dyn_cast<DisjointOp>(p))
      return entry.getDistributed().isAncestor(origin->getParentRegion()) &&
             entry.getOrdered().isAncestor(candidate->getParentRegion());
    auto ifOp = mlir::dyn_cast<mlir::scf::IfOp>(p);
    if (!ifOp || !guards.contains(p))
      continue;
    bool inLoop = false;
    for (mlir::Operation *anc = ifOp->getParentOp(); anc;
         anc = anc->getParentOp()) {
      if (mlir::isa<mlir::LoopLikeOpInterface>(anc)) {
        inLoop = true;
        break;
      }
    }
    if (inLoop)
      continue;
    bool origInThen =
        ifOp.getThenRegion().isAncestor(origin->getParentRegion());
    bool origInElse =
        ifOp.getElseRegion().isAncestor(origin->getParentRegion());
    bool candInThen =
        ifOp.getThenRegion().isAncestor(candidate->getParentRegion());
    bool candInElse =
        ifOp.getElseRegion().isAncestor(candidate->getParentRegion());
    if ((origInThen && candInElse) || (origInElse && candInThen))
      return true;
  }
  return false;
}

static bool isDefinedInside(mlir::Operation *op, mlir::Value val) {
  mlir::Operation *owner = val.getDefiningOp()
                               ? val.getDefiningOp()
                               : val.getParentRegion()->getParentOp();
  return owner && op->isAncestor(owner);
}

// The buffers outside `op` that an access to `val`, a memref defined inside
// `op`, may touch, appended to `out`; false if they are unknown. Buffers `op`
// allocates are its own, and constant globals are never written, so neither is
// listed; another global has no value outside `op` to name it by. A value
// traced back to a block argument of a region inside `op` (a loop's iter_arg)
// may point into any buffer `op` uses from outside, as `usedOutside` lists
// them: an iter_arg starts as, and is yielded, a value `op` has. Any other
// value that cannot be traced (a memref made from a pointer or an integer, a
// loop's result) may point anywhere.
static bool collectOuterBuffers(mlir::Operation *op, mlir::Value val,
                                llvm::ArrayRef<mlir::Value> usedOutside,
                                llvm::SmallVectorImpl<mlir::Value> &out) {
  llvm::SmallVector<mlir::Value> bases;
  mlir::Value untraced;
  if (!collectUnderlyingMemRefs(val, bases, nullptr, &untraced)) {
    if (!mlir::isa<mlir::BlockArgument>(untraced) ||
        !isDefinedInside(op, untraced))
      return false;
    llvm::append_range(out, usedOutside);
    return true;
  }
  for (mlir::Value base : bases) {
    if (!isDefinedInside(op, base)) {
      out.push_back(base);
      continue;
    }
    auto get = base.getDefiningOp<mlir::memref::GetGlobalOp>();
    if (!get)
      continue; // A fresh allocation of op's own
    auto global =
        mlir::SymbolTable::lookupNearestSymbolFrom<mlir::memref::GlobalOp>(
            get, get.getNameAttr());
    if (!global || !global.getConstant())
      return false;
  }
  return true;
}

bool collectMemoryEffects(mlir::Operation *op,
                          llvm::SmallVectorImpl<mlir::Value> &reads,
                          llvm::SmallVectorImpl<mlir::Value> &writes,
                          bool &touchesUnknown) {
  // A vote is an ordering effect but reads only descriptor metadata. It
  // does not consume or invalidate a version of the buffer's contents.
  if (isa<AllDisjointOp>(op))
    return true;
  auto effectsOpt = mlir::getEffectsRecursively(op);
  if (!effectsOpt) {
    touchesUnknown = true;
    for (mlir::Value operand : op->getOperands()) {
      if (mlir::isa<mlir::MemRefType>(operand.getType())) {
        reads.push_back(operand);
        writes.push_back(operand);
      }
    }
    return true;
  }

  // The memrefs op takes or that its nested ops use from outside it, computed
  // on first need.
  std::optional<llvm::SmallVector<mlir::Value>> usedOutside;
  auto getUsedOutside = [&]() -> llvm::ArrayRef<mlir::Value> {
    if (!usedOutside) {
      llvm::SetVector<mlir::Value> used(op->operand_begin(), op->operand_end());
      for (mlir::Region &region : op->getRegions())
        mlir::getUsedValuesDefinedAbove(region, used);
      usedOutside.emplace();
      for (mlir::Value v : used)
        if (mlir::isa<mlir::BaseMemRefType>(v.getType()))
          usedOutside->push_back(v);
    }
    return *usedOutside;
  };

  for (const auto &inst : *effectsOpt) {
    auto *eff = inst.getEffect();
    bool isRead = mlir::isa<mlir::MemoryEffects::Read>(eff);
    bool isWrite =
        mlir::isa<mlir::MemoryEffects::Write, mlir::MemoryEffects::Free>(eff);
    if (!isRead && !isWrite)
      continue;

    mlir::Value val = inst.getValue();
    if (!val || !mlir::isa<mlir::MemRefType>(val.getType())) {
      touchesUnknown = true;
      continue;
    }

    // A value defined inside op (a view, an arith.select or scf.if of buffers,
    // an iter_arg) stands for the buffers outside op it may point into.
    llvm::SmallVector<mlir::Value, 2> targets;
    if (!isDefinedInside(op, val))
      targets.push_back(val);
    else if (!collectOuterBuffers(op, val, getUsedOutside(), targets))
      touchesUnknown = true;

    for (mlir::Value target : targets) {
      if (isRead && !llvm::is_contained(reads, target))
        reads.push_back(target);
      if (isWrite && !llvm::is_contained(writes, target))
        writes.push_back(target);
    }
  }

  // Region ops: count every memref operand as read+write, since e.g.
  // loop-carried iter_args hide the underlying aliases behind region block
  // arguments.
  if (op->getNumRegions() > 0) {
    for (mlir::Value operand : op->getOperands()) {
      if (!mlir::isa<mlir::MemRefType>(operand.getType()))
        continue;
      if (!llvm::is_contained(reads, operand))
        reads.push_back(operand);
      if (!llvm::is_contained(writes, operand))
        writes.push_back(operand);
    }
  }
  return !reads.empty() || !writes.empty() || touchesUnknown;
}

bool &depGraphDebugEnabled() {
  static bool enabled = false;
  return enabled;
}

static bool containsTaskOp(mlir::Operation &op) {
  return op.walk([](TaskOp) { return mlir::WalkResult::interrupt(); })
      .wasInterrupted();
}

llvm::SmallVector<ScheduleStage>
getScheduleStages(mlir::dhir::ScheduleOp schedule) {
  llvm::SmallVector<ScheduleStage> stages;
  Block *body = &schedule.getBody().front();
  // DisjointOp verifies the complete entry shape. Its fallback never contains
  // tasks and is cloned in source order by dhir-to-mpi.
  if (auto guard =
          dyn_cast_or_null<DisjointOp>(body->getTerminator()->getPrevNode()))
    body = &guard.getDistributed().front();
  // Inventory whole top-level operations first, including every nested
  // task. A loop/control region is indivisible. Preserve the indexed
  // scheduler and its allocation deferral unchanged on ordinary entries.
  DenseMap<Operation *, bool> routes;
  bool ordinary = false, advanced = false;
  for (Operation &op : body->without_terminator())
    op.walk([&](TaskOp task) {
      bool shard = task->hasAttr("outputPartitionDims");
      routes[&op] |= shard;
      ordinary |= !shard;
      advanced |= shard;
    });
  bool route = advanced && !ordinary;
  for (Operation &op : body->without_terminator()) {
    auto it = routes.find(&op);
    if (it != routes.end())
      route = it->second;
    if (!route && isa<scf::ForOp>(op) && it != routes.end()) {
      stages.emplace_back().taskLoop = cast<scf::ForOp>(op);
      continue;
    }
    if (stages.empty() || stages.back().taskLoop ||
        stages.back().advanced != route)
      stages.emplace_back().advanced = route;
    stages.back().ops.push_back(&op);
  }
  return stages;
}

std::vector<TaskOpInfo *>
DependencyGraph::tasksAt(llvm::ArrayRef<size_t> level) {
  std::vector<TaskOpInfo *> result;
  result.reserve(level.size());
  for (size_t index : level)
    result.push_back(&tasks[index]);
  return result;
}

Value uniqueBufferBase(Value value) {
  SmallVector<Value> bases;
  return value && collectUnderlyingMemRefs(value, bases) && bases.size() == 1
             ? bases.front()
             : Value();
}

bool ScheduleGuards::provesDisjoint(Operation *origin, Value lhs,
                                    Value rhs) const {
  if (!lhs || !rhs || lhs == rhs)
    return false;
  for (Operation *parent = origin->getParentOp(); parent;
       parent = parent->getParentOp()) {
    auto found = pairs.find(parent);
    if (found == pairs.end() ||
        !parent->getRegion(0).isAncestor(origin->getParentRegion()))
      continue;
    // These exclusions can be used for loop-carried demand as well as
    // same-iteration conflicts. A vote over moving slices A[t] and B[t]
    // says nothing about the intersection of A[t] and B[t+1]. Only the
    // voted spans have to be fixed. Their contained views may move.
    Operation *outer = nullptr;
    for (auto *p = parent->getParentOp(); p && !isa<ScheduleOp>(p);
         p = p->getParentOp())
      if (isa<LoopLikeOpInterface>(p))
        outer = p;
    for (auto [first, second] : found->second) {
      if (outer && (!definedOutsideScope(first, outer) ||
                    !definedOutsideScope(second, outer)))
        continue;
      if ((isSameOrSafeViewOf(lhs, first) && isSameOrSafeViewOf(rhs, second)) ||
          (isSameOrSafeViewOf(lhs, second) && isSameOrSafeViewOf(rhs, first)))
        return true;
    }
  }
  return false;
}

bool ScheduleGuards::provesSeparated(AliasAnalysis &aliases, Operation *origin,
                                     Value lhs, Value rhs) const {
  if (!origin || !lhs || !rhs || lhs == rhs)
    return false;
  if (provesDisjoint(origin, lhs, rhs))
    return true;
  Value a = uniqueBufferBase(lhs), b = uniqueBufferBase(rhs);
  return a && b && isSameOrSafeViewOf(lhs, a) && isSameOrSafeViewOf(rhs, b) &&
         disjointStorage(aliases, a, b).isProven();
}

// The predicate itself is the proof. Only the true arm inherits the pairs
// (provesDisjoint checks region dominance). Never infer pairs from attributes,
// unrelated votes, or a reconstruction of lowered guard arithmetic.
void ScheduleGuards::index(Operation *guard) {
  if (!guard || pairs.contains(guard))
    return;
  auto add = [&](ValueRange buffers) {
    for (size_t i = 0; i < buffers.size(); i += 2)
      pairs[guard].emplace_back(buffers[i], buffers[i + 1]);
  };
  if (auto check = dyn_cast<DisjointOp>(guard)) {
    add(check.getBuffers());
    return;
  }
  auto branch = dyn_cast<scf::IfOp>(guard);
  if (!branch)
    return;
  auto schedule = branch->getParentOfType<ScheduleOp>();
  if (!schedule)
    return;
  // An extent-only decision may separate a distributed arm from an
  // ordered fallback without supplying any alias pairs. Check the path
  // through the branch itself before using such exclusivity.
  if (hasUniformDistributionDomain(branch.thenYield()))
    pairs.try_emplace(guard);
  for (Value term : positiveConjuncts(branch.getCondition())) {
    auto vote = term.getDefiningOp<AllDisjointOp>();
    if (vote && vote->getParentOfType<ScheduleOp>() == schedule)
      add(vote.getBuffers());
  }
}

void ScheduleGuards::indexAncestors(Operation *origin) {
  for (auto *p = origin->getParentOp(); p && !isa<ScheduleOp>(p);
       p = p->getParentOp())
    index(p);
}

ArrayRef<TaskOpInfo> DependencyGraph::shards(const TaskOpInfo &member) const {
  const auto &group = shardGroups.find(member.group)->second;
  return ArrayRef<TaskOpInfo>(tasks).slice(group.first,
                                           group.placements.size());
}

const TaskOpInfo *DependencyGraph::owner(const TaskOpInfo &member,
                                         Attribute device) const {
  const auto &group = shardGroups.find(member.group)->second;
  auto it = group.placements.find(device);
  return it == group.placements.end() ? nullptr : &tasks[it->second];
}

bool DependencyGraph::hasContiguousOwners(const TaskOpInfo &member,
                                          ArrayAttr devices) const {
  auto group = shards(member);
  if (!devices || group.size() != devices.size())
    return false;
  for (auto [node, info] : llvm::enumerate(group)) {
    auto task = cast<TaskOp>(info.op);
    if (task.getTarget() != devices[node])
      return false;
    if (node && !devices.empty()) {
      auto previous = cast<TaskOp>(group[node - 1].op);
      if (task.getRangeOperands().empty() &&
          previous.getOutRanges()[1] != task.getOutRanges()[0])
        return false;
    }
  }
  return true;
}

// IDs propose membership only. Validate the common control point, interval
// order, output correspondence and unique logical placements first.
LogicalResult
DependencyGraph::indexGroups(const ScheduleObservations &inventory,
                             AliasAnalysis &aliases) {
  DenseMap<int64_t, size_t> explicitGroups;
  auto canJoin = [&](const TaskOpInfo &member, size_t index) {
    if (!index || member.writes.empty() || member.touchesUnknownMemory)
      return false;
    const auto &prev = tasks[index - 1];
    if (prev.shardGroup || prev.emissionGroup != member.emissionGroup ||
        prev.actualBuffer != member.actualBuffer || prev.node >= member.node ||
        prev.floors != member.floors)
      return false;
    // Only disjoint slabs with matching slots can form one completed value.
    // Check RAW and WAR for every peer, including implicit reads.
    for (auto [a, b] :
         llvm::zip_equal(inventory.regions.find(prev.op)->second,
                         inventory.regions.find(member.op)->second)) {
      if (!a.sliced() || !b.sliced() || a.axis != b.axis ||
          !equalIndexExpressions(a.end, b.start).isProven())
        return false;
    }
    auto independent = [&](const TaskOpInfo &a, const TaskOpInfo &b) {
      if (a.touchesUnknownMemory || !a.capturedWrites.empty())
        return false;
      for (Value out : a.writes)
        for (Value other : llvm::concat<const Value>(b.memoryReads, b.writes))
          if (!disjointRegions({out, -1, {}, {}}, {other, -1, {}, {}}) &&
              !guards.provesSeparated(aliases, a.op, out, other))
            return false;
      return true;
    };
    for (size_t k = prev.group; k < index; ++k)
      if (!independent(tasks[k], member) || !independent(member, tasks[k]))
        return false;
    return true;
  };
  for (auto [i, t] : llvm::enumerate(tasks)) {
    bool explicitGroup = bool(t.shardGroup);
    if (explicitGroup)
      t.group = explicitGroups.try_emplace(*t.shardGroup, i).first->second;
    else
      t.group = canJoin(t, i) ? tasks[i - 1].group : i;
    auto [it, fresh] = shardGroups.try_emplace(
        t.group, ShardGroup{t.group, DenseMap<Attribute, size_t>()});
    auto &first = tasks[it->second.first];
    if (!fresh && (first.emissionGroup != t.emissionGroup ||
                   first.op->getBlock() != t.op->getBlock() ||
                   tasks[i - 1].group != t.group ||
                   first.actualBuffer != t.actualBuffer ||
                   first.op->getAttr("outputPartitionDims") !=
                       t.op->getAttr("outputPartitionDims")))
      return t.op->emitError("inconsistent CPU shard group");
    if (!fresh && explicitGroup) {
      auto current = cast<TaskOp>(t.op);
      auto previous = cast<TaskOp>(tasks[i - 1].op);
      if (previous.getRangeOperands().empty() !=
          current.getRangeOperands().empty())
        return current.emitOpError("mixed static and dynamic shard intervals");
      if (!current.getRangeOperands().empty() &&
          !equalIndexExpressions(previous.getRangeOperands()[1],
                                 current.getRangeOperands()[0])
               .isProven())
        return current.emitOpError("unproven dynamic CPU shard boundary");
      if (current.getRangeOperands().empty() &&
          previous.getOutRanges()[1] > current.getOutRanges()[0])
        return current.emitOpError(
            "overlapping or unordered CPU shard intervals");
      if (first.op->getAttr("partialReduce") !=
              t.op->getAttr("partialReduce") ||
          first.op->getAttr("partialReduceKinds") !=
              t.op->getAttr("partialReduceKinds"))
        return current.emitOpError(
            "inconsistent reduction descriptors across shards");
      for (StringRef attr :
           {"stencil", "stencilPartitionDim", "haloLeft", "haloRight"})
        if (first.op->getAttr(attr) != t.op->getAttr(attr))
          return current.emitOpError(
              "inconsistent stencil descriptors across shards");
    }
    if (!it->second.placements.try_emplace(cast<TaskOp>(t.op).getTarget(), i)
             .second)
      return t.op->emitError("repeated CPU shard owner");
  }
  return success();
}

// Serial effects and control are hard cuts. A run can contain pure setup and
// allocations. Compute its topological levels from indexed storage conflicts.
LogicalResult
DependencyGraph::indexSchedule(ScheduleOp schedule, ArrayRef<Operation *> roots,
                               const ScheduleObservations &inventory) {
  AliasAnalysis aliases(schedule);
  aliases.addAnalysisImplementation(ScheduleAllocationAliasAnalysis(schedule));
  DenseSet<Operation *> controls;
  DenseMap<size_t, Operation *> last;
  size_t run = 0;
  Block *entry = &schedule.getBody().front();
  if (!roots.empty())
    entry = roots.front()->getBlock();
  guards.index(entry->getParentOp());
  for (Operation *root : roots)
    root->walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (!isa<TaskOp>(op))
        return WalkResult::advance();
      for (auto *p = op->getParentOp(); p != entry->getParentOp();
           p = p->getParentOp())
        if (!controls.insert(p).second)
          break;
      return WalkResult::skip();
    });
  DenseSet<Operation *> selected(roots.begin(), roots.end());
  std::function<LogicalResult(Block &)> collect =
      [&](Block &block) -> LogicalResult {
    ++run;
    blocks.try_emplace(&block);
    for (Operation &op : block.without_terminator()) {
      if (&block == entry && !selected.contains(&op))
        continue;
      if (auto task = dyn_cast<TaskOp>(op)) {
        auto info = inventory.taskInfo(task);
        info.emissionGroup = run;
        if (task.getOutputPartitionDimsAttr() &&
            (!info.shardGroup || *info.shardGroup != info.repId))
          return task.emitOpError(
              "expected CPU shards with matching shardGroup and repId");
        if (info.shardGroup && !info.capturedWrites.empty())
          return task.emitOpError("undeclared write in CPU shard");
        position[&op] = tasks.size();
        last[run] = &op;
        tasks.push_back(std::move(info));
        continue;
      }
      if (controls.contains(&op)) {
        if (!isa<scf::ForOp, scf::WhileOp, scf::IfOp>(op))
          return op.emitError("unsupported nested task control flow");
        guards.index(&op);
        for (Region &region : op.getRegions())
          if (!region.empty() && failed(collect(region.front())))
            return failure();
      } else if (isa<memref::AllocOp, memref::AllocaOp>(op) ||
                 (isMemoryEffectFree(&op) && !isa<AllDisjointOp>(op)))
        continue;
      ++run;
    }
    return success();
  };
  if (failed(collect(*entry)) || failed(indexGroups(inventory, aliases)))
    return failure();
  struct Use {
    size_t index;
    Value view, base;
    bool write;
  };
  DenseMap<Value, SmallVector<Use>> buckets;
  SmallVector<Use> external, unknown, all;
  SmallVector<size_t> fast(tasks.size()), strict(tasks.size());
  DenseMap<size_t, SmallVector<size_t>> byRun;
  size_t comparisons = 0;
  for (size_t begin = 0; begin < tasks.size();) {
    size_t end = begin, id = tasks[begin].emissionGroup, offset = levels.size();
    while (end < tasks.size() && tasks[end].emissionGroup == id)
      ++end;
    EmissionGroupPlan plan;
    buckets.clear();
    external.clear();
    unknown.clear();
    all.clear();
    for (size_t j = begin; j < end; ++j) {
      auto &t = tasks[j];
      size_t first = t.group;
      SmallVector<Use> uses;
      auto add = [&](Value v, bool w) {
        uses.push_back({j, v, uniqueBufferBase(v), w});
      };
      for (Value v : t.memoryReads)
        add(v, false);
      for (Value v : t.writes)
        add(v, true);
      for (Value v : t.capturedWrites)
        add(v, true);
      // An absolute completion can touch the entire assembled field.
      if (t.shardGroup)
        for (auto [i, v] : llvm::enumerate(t.actualBuffer))
          if (v != t.writes[i])
            add(v, true);
      if (t.touchesUnknownMemory)
        add({}, true);
      for (auto use : uses) {
        auto inspect = [&](ArrayRef<Use> prior) {
          for (const auto &p : prior) {
            if (p.index >= first || (!p.write && !use.write))
              continue;
            ++comparisons;
            bool guardable = false;
            if (p.base && use.base) {
              if (p.base == use.base) {
                if (disjointSubviews(p.view, use.view))
                  continue;
              } else {
                if (guards.provesSeparated(aliases, t.op, p.view, use.view))
                  continue;
                guardable = disjointStorage(aliases, p.base, use.base).status ==
                                ProofStatus::Unknown &&
                            isSameOrSafeViewOf(p.view, p.base) &&
                            isSameOrSafeViewOf(use.view, use.base) &&
                            supportsRuntimeDisjointLayout(p.base) &&
                            supportsRuntimeDisjointLayout(use.base) &&
                            definedOutsideScope(p.base, t.op) &&
                            definedOutsideScope(use.base, t.op);
              }
            }
            t.strictDeps.push_back(p.index);
            strict[first] = std::max(strict[first], strict[p.index] + 1);
            if (guardable) {
              auto pair = std::make_pair(p.base, use.base);
              if (!llvm::is_contained(plan.guardPairs, pair) &&
                  !llvm::is_contained(plan.guardPairs,
                                      std::make_pair(use.base, p.base)))
                plan.guardPairs.push_back(pair);
            } else {
              t.deps.push_back(p.index);
              fast[first] = std::max(fast[first], fast[p.index] + 1);
            }
          }
        };
        if (!use.base)
          inspect(all);
        else {
          inspect(unknown);
          if (isFreshAllocation(use.base))
            inspect(buckets[use.base]);
          else
            inspect(external);
        }
      }
      for (auto use : uses) {
        all.push_back(use);
        if (!use.base)
          unknown.push_back(use);
        else if (isFreshAllocation(use.base))
          buckets[use.base].push_back(use);
        else
          external.push_back(use);
      }
      for (auto *deps : {&t.deps, &t.strictDeps}) {
        llvm::sort(*deps);
        deps->erase(std::unique(deps->begin(), deps->end()), deps->end());
      }
      for (size_t i : t.deps)
        DHIR_DEPGRAPH_LOG(llvm::errs()
                          << "  Dependency (memory): Task " << i
                          << " (repId=" << tasks[i].repId << ") -> Task " << j
                          << " (repId=" << t.repId << ")\n");
      if (j + 1 < end && tasks[j + 1].group == first)
        continue;
      while (offset + fast[first] >= levels.size())
        levels.emplace_back();
      while (strict[first] >= plan.conservativeLevels.size())
        plan.conservativeLevels.emplace_back();
      for (size_t k = first; k <= j; ++k) {
        fast[k] = fast[first];
        strict[k] = strict[first];
        levels[offset + fast[first]].push_back(k);
        plan.conservativeLevels[strict[first]].push_back(k);
      }
    }
    for (size_t l = offset; l < levels.size(); ++l)
      byRun[id].push_back(l);
    if (!plan.guardPairs.empty() &&
        !std::equal(fast.begin() + begin, fast.begin() + end,
                    strict.begin() + begin)) {
      plan.optimisticLevels.assign(byRun[id].begin(), byRun[id].end());
      guardedGroups.try_emplace(id, std::move(plan));
    }
    begin = end;
  }
  for (auto &[block, events] : blocks) {
    for (Operation &op : block->without_terminator()) {
      if (block == entry && !selected.contains(&op))
        continue;
      if (!isa<TaskOp>(op)) {
        events.push_back({controls.contains(&op) ? ScheduleEvent::Control
                                                 : ScheduleEvent::Serial,
                          &op});
        continue;
      }
      size_t id = tasks[position.lookup(&op)].emissionGroup;
      if (last.lookup(id) != &op)
        continue;
      if (guardedGroups.contains(id))
        events.push_back({ScheduleEvent::Guarded, &op, id});
      else
        for (size_t l : byRun[id])
          events.push_back({ScheduleEvent::Level, &op, l});
    }
  }
  DHIR_DEPGRAPH_LOG(llvm::errs() << "Collected " << tasks.size() << " tasks\n";
                    for (auto [i, l] : llvm::enumerate(levels)) llvm::errs()
                    << "Level " << i << ": " << l.size() << " tasks\n";
                    llvm::errs()
                    << "Scheduling complete: " << levels.size() << " levels, "
                    << comparisons << " candidate pairs\n");
  return success();
}

bool DependencyGraph::usesScheduledResult(
    mlir::Operation &op,
    const llvm::DenseSet<mlir::Operation *> &scheduledOps) {
  mlir::Block *block = op.getBlock();
  auto walkResult = op.walk([&](mlir::Operation *nested) {
    for (mlir::Value operand : nested->getOperands()) {
      mlir::Operation *def = operand.getDefiningOp();
      while (def && def->getBlock() != block)
        def = def->getParentOp();
      if (def && scheduledOps.count(def))
        return mlir::WalkResult::interrupt();
    }
    return mlir::WalkResult::advance();
  });
  return walkResult.wasInterrupted();
}

mlir::LogicalResult
DependencyGraph::build(const ScheduleStage &stage,
                       const ScheduleObservations &inventory) {
  DHIR_DEPGRAPH_LOG(llvm::errs() << "-- Building task dependency graph\n");
  if (stage.taskLoop)
    DHIR_DEPGRAPH_LOG(llvm::errs() << "Found tasks inside scf.for loop\n");
  if (failed(stage.taskLoop ? collectLoopTasks(stage.taskLoop, inventory)
                            : collectTasks(stage.ops, inventory)))
    return mlir::failure();
  DHIR_DEPGRAPH_LOG(llvm::errs() << "Collected " << tasks.size() << " tasks\n");

  if (stage.taskLoop)
    guards.index(stage.taskLoop->getParentOp());
  else if (!stage.ops.empty())
    guards.index(stage.ops.front()->getParentOp());
  buildDependencies();
  return mlir::success();
}

mlir::LogicalResult
DependencyGraph::collectLoopTasks(mlir::scf::ForOp taskLoop,
                                  const ScheduleObservations &inventory) {
  mlir::Operation *lastTask = nullptr;
  for (mlir::Operation &o : taskLoop.getBody()->getOperations())
    if (mlir::isa<TaskOp>(&o))
      lastTask = &o;
  bool seenTask = false;
  for (mlir::Operation &o : taskLoop.getBody()->getOperations()) {
    if (auto task = mlir::dyn_cast<TaskOp>(&o)) {
      seenTask = true;
      tasks.push_back(inventory.taskInfo(task));
      continue;
    }
    if (o.hasTrait<mlir::OpTrait::IsTerminator>())
      continue;
    if (o.getNumRegions() > 0 && containsTaskOp(o))
      return o.emitOpError(
          "nested dhir.task inside the task loop body is not supported");
    if (!seenTask || loopEpilogueStart)
      continue;
    llvm::SmallVector<mlir::Value> r, w;
    bool unk = false;
    if (!collectMemoryEffects(&o, r, w, unk))
      continue;
    if (lastTask->isBeforeInBlock(&o)) {
      loopEpilogueStart = &o;
      continue;
    }
    return o.emitOpError()
           << (unk ? "has unknown memory effects" : "has memory effects")
           << " between dhir.tasks in the task loop; hoisting would "
              "reorder it";
  }
  return mlir::success();
}

mlir::LogicalResult
DependencyGraph::collectTasks(llvm::ArrayRef<mlir::Operation *> ops,
                              const ScheduleObservations &inventory) {
  llvm::DenseSet<mlir::Operation *> scheduledOps;
  for (mlir::Operation *o : ops) {
    if (auto task = mlir::dyn_cast<TaskOp>(o)) {
      tasks.push_back(inventory.taskInfo(task));
      scheduledOps.insert(o);
      continue;
    }

    if (o->getNumRegions() > 0 && containsTaskOp(*o))
      return o->emitOpError(
          "has a dhir.task nested in it, which is supported only in an "
          "scf.for");

    TaskOpInfo info;
    bool hasEffects = collectMemoryEffects(o, info.reads, info.writes,
                                           info.touchesUnknownMemory);
    // A pure op is hoisted ahead of the tasks, unless it uses the result of a
    // scheduled op (e.g. the metadata of a buffer an scf.if picks): then it
    // is scheduled too, after its producer.
    if (!hasEffects && !usesScheduledResult(*o, scheduledOps))
      continue;

    info.op = o;
    info.target = TargetType::CPU;
    info.isMemoryOp = true;
    info.repId = -1;
    scheduledOps.insert(o);
    tasks.push_back(std::move(info));
  }

  // An op of a later stage may use the results: it is emitted after this one.
  llvm::DenseSet<mlir::Operation *> stageOps(ops.begin(), ops.end());
  auto topLevelInStage = [&](mlir::Operation *u) -> mlir::Operation * {
    while (u && !stageOps.contains(u))
      u = u->getParentOp();
    return u;
  };
  for (const TaskOpInfo &info : tasks) {
    if (!info.isMemoryOp)
      continue;
    for (mlir::Value res : info.op->getResults()) {
      for (mlir::Operation *user : res.getUsers()) {
        mlir::Operation *topUser = topLevelInStage(user);
        if (topUser && !scheduledOps.count(topUser))
          return info.op->emitOpError(
              "has results used by prologue-hoisted op; hoisting would "
              "reorder it before tasks");
      }
    }
  }
  return mlir::success();
}

// A base identifies an allocation or an external descriptor. Only fresh
// allocations have exclusive buckets. Distinct external descriptors can
// refer to the same storage, including in ordinary serial operations.
void DependencyGraph::buildDependencies() {
  DHIR_DEPGRAPH_LOG(llvm::errs() << "-- Analyzing task dependencies\n");
  size_t n = tasks.size();

  struct Use {
    size_t task;
    Value view;
    bool write;
  };
  llvm::DenseMap<mlir::Value, llvm::SmallVector<Use>> usesByBase;
  std::vector<bool> readsUnknown(n), writesUnknown(n), touchesMemory(n),
      writesMemory(n);
  for (size_t t = 0; t < n; ++t) {
    TaskOpInfo &task = tasks[t];
    auto addUse = [&](mlir::Value value, bool write) {
      SmallVector<Value> bases;
      bool known = collectUnderlyingMemRefs(value, bases);
      touchesMemory[t] = true;
      if (write)
        writesMemory[t] = true;
      if (!known) {
        (write ? writesUnknown : readsUnknown)[t] = true;
        return;
      }
      for (mlir::Value base : bases)
        usesByBase[base].push_back({t, value, write});
    };
    for (Value value : task.isMemoryOp ? task.reads : task.memoryReads)
      addUse(value, false);
    for (mlir::Value value : llvm::concat<mlir::Value>(
             task.writes, task.capturedWrites, task.reduceTargets))
      addUse(value, true);
  }

  // Memory conflicts, as candidates[j] = the earlier tasks j conflicts with.
  std::vector<llvm::SmallVector<size_t>> candidates(n);
  auto addConflict = [&](size_t a, size_t b) {
    if (a != b)
      candidates[std::max(a, b)].push_back(std::min(a, b));
  };
  auto ordered = [&](size_t t) {
    return tasks[t].touchesUnknownMemory || isa<AllDisjointOp>(tasks[t].op);
  };
  for (size_t t = 0; t < n; ++t) {
    if (!ordered(t) && !writesUnknown[t] && !readsUnknown[t])
      continue;
    for (size_t u = 0; u < n; ++u)
      if (ordered(t) || ordered(u) || (writesUnknown[t] && touchesMemory[u]) ||
          (readsUnknown[t] && writesMemory[u]))
        addConflict(t, u);
  }
  // Use coordinates only within one base. Across external bases a guard
  // must cover both actual views, including any intervening view changes.
  // Keep fresh allocations out of the pairwise alias queries entirely.
  SmallVector<Value> writers, readers;
  for (const auto &entry : usesByBase) {
    Value base = entry.first;
    ArrayRef<Use> uses = entry.second;
    if (!isa_and_nonnull<memref::AllocOp, memref::AllocaOp>(
            base.getDefiningOp())) {
      bool written = llvm::any_of(uses, [](const Use &u) { return u.write; });
      (written ? writers : readers).push_back(base);
    }
    for (const Use &w : uses) {
      if (!w.write)
        continue;
      for (const Use &other : uses)
        if (other.task != w.task && !disjointSubviews(w.view, other.view))
          addConflict(w.task, other.task);
    }
  }
  if (!writers.empty()) {
    auto schedule = tasks.front().op->getParentOfType<ScheduleOp>();
    AliasAnalysis aliases(schedule);
    aliases.addAnalysisImplementation(
        ScheduleAllocationAliasAnalysis(schedule));
    SmallVector<Value> external(writers);
    external.append(readers);
    for (auto [i, a] : llvm::enumerate(writers)) {
      for (Value b : ArrayRef<Value>(external).drop_front(i + 1)) {
        if (disjointStorage(aliases, a, b).isProven())
          continue;
        for (const Use &x : usesByBase.find(a)->second)
          for (const Use &y : usesByBase.find(b)->second) {
            if (x.task == y.task || (!x.write && !y.write))
              continue;
            if (guards.provesDisjoint(tasks[x.task].op, x.view, y.view) &&
                guards.provesDisjoint(tasks[y.task].op, x.view, y.view))
              continue;
            addConflict(x.task, y.task);
          }
      }
    }
  }

  // SSA uses: the task that contains a user of i's result.
  llvm::DenseMap<mlir::Operation *, size_t> taskOf;
  for (size_t t = 0; t < n; ++t)
    taskOf[tasks[t].op] = t;
  std::vector<llvm::SmallVector<size_t>> ssaDeps(n);
  for (size_t i = 0; i < n; ++i)
    for (mlir::Value res : tasks[i].op->getResults())
      for (mlir::Operation *user : res.getUsers())
        for (mlir::Operation *o = user; o; o = o->getParentOp())
          if (auto it = taskOf.find(o); it != taskOf.end()) {
            if (it->second > i)
              ssaDeps[it->second].push_back(i);
            break;
          }

  for (size_t j = 0; j < n; ++j) {
    llvm::SmallVector<size_t> &deps = tasks[j].deps;
    deps = ssaDeps[j];
    // A replicate number survives checkpoint reload and can be reused.
    // Only the storage and view proofs above can discharge memory edges.
    llvm::append_range(deps, candidates[j]);
    llvm::sort(deps);
    deps.erase(std::unique(deps.begin(), deps.end()), deps.end());

    if (depGraphDebugEnabled())
      for (size_t i : deps) {
        auto nameAttrI = tasks[i].op->getAttrOfType<mlir::StringAttr>("name");
        auto nameAttrJ = tasks[j].op->getAttrOfType<mlir::StringAttr>("name");
        llvm::errs() << "  Dependency ("
                     << (llvm::is_contained(ssaDeps[j], i) ? "SSA def-use"
                                                           : "memory")
                     << "): Task " << i << " "
                     << (nameAttrI ? nameAttrI.getValue() : "unnamed")
                     << " (repId=" << tasks[i].repId << ") -> Task " << j << " "
                     << (nameAttrJ ? nameAttrJ.getValue() : "unnamed")
                     << " (repId=" << tasks[j].repId << ")\n";
      }
  }
}

void DependencyGraph::printDiGraph() {
  if (!depGraphDebugEnabled())
    return;
  llvm::errs() << "\n-- Task Dependency Graph (DOT format) --\n";
  llvm::errs() << "digraph TaskGraph {\n";
  llvm::errs() << "  rankdir=LR;\n";
  llvm::errs() << "  node [shape=box];\n";

  // Add node labels with repId information
  for (auto &task : tasks) {
    auto nameAttr = task.op->getAttrOfType<mlir::StringAttr>("name");
    std::string name = nameAttr ? nameAttr.getValue().str() : "unnamed";

    std::string label = name + "\\nrepId=" + std::to_string(task.repId);
    std::string color = task.isGPU() ? "lightblue" : "lightgray";

    llvm::errs() << "  \"" << name << "_" << task.repId << "\" [label=\""
                 << label << "\", style=filled, fillcolor=" << color << "];\n";
  }

  llvm::errs() << "\n";

  // Add edges for dependencies
  for (auto &task : tasks) {
    auto nameAttr = task.op->getAttrOfType<mlir::StringAttr>("name");
    std::string name = nameAttr ? nameAttr.getValue().str() : "unnamed";

    for (size_t depIndex : task.deps) {
      const TaskOpInfo &dep = tasks[depIndex];
      auto depNameAttr = dep.op->getAttrOfType<mlir::StringAttr>("name");
      std::string depName =
          depNameAttr ? depNameAttr.getValue().str() : "unnamed";

      llvm::errs() << "  \"" << depName << "_" << dep.repId << "\" -> \""
                   << name << "_" << task.repId << "\";\n";
    }
  }

  // Add subgraph clusters for each repId
  std::map<int64_t, std::vector<const TaskOpInfo *>> repIdGroups;
  for (const TaskOpInfo &task : tasks) {
    repIdGroups[task.repId].push_back(&task);
  }

  llvm::errs() << "\n  // Replicate groups\n";
  for (auto &[repId, taskList] : repIdGroups) {
    llvm::errs() << "  subgraph cluster_rep" << repId << " {\n";
    llvm::errs() << "    label=\"Replicate " << repId << "\";\n";
    llvm::errs() << "    style=dashed;\n";

    for (auto *task : taskList) {
      auto nameAttr = task->op->getAttrOfType<mlir::StringAttr>("name");
      std::string name = nameAttr ? nameAttr.getValue().str() : "unnamed";
      llvm::errs() << "    \"" << name << "_" << task->repId << "\";\n";
    }

    llvm::errs() << "  }\n";
  }

  llvm::errs() << "}\n";
  llvm::errs() << "-- End Task Dependency Graph --\n\n";
}

mlir::LogicalResult DependencyGraph::schedule(dhir::ScheduleOp scheduleOp) {
  DHIR_DEPGRAPH_LOG(llvm::errs()
                    << "-- Scheduling tasks using topological sort\n");

  // Kahn's algorithm, a level at a time: a level is the tasks whose
  // dependences are all in earlier levels, in program order.
  size_t n = tasks.size();
  std::vector<size_t> inDegree(n);
  std::vector<llvm::SmallVector<size_t>> successors(n);
  for (size_t j = 0; j < n; ++j) {
    inDegree[j] = tasks[j].deps.size();
    for (size_t i : tasks[j].deps)
      successors[i].push_back(j);
  }
  std::vector<size_t> currentLevel;
  for (size_t i = 0; i < n; ++i)
    if (inDegree[i] == 0)
      currentLevel.push_back(i);

  size_t numScheduled = 0;
  int level = 0;
  while (!currentLevel.empty()) {
    if (depGraphDebugEnabled()) {
      llvm::errs() << "Level " << level << ": " << currentLevel.size()
                   << " tasks\n";

      // Print tasks in this level
      for (size_t i : currentLevel) {
        auto nameAttr = tasks[i].op->getAttrOfType<mlir::StringAttr>("name");
        std::string name = nameAttr ? nameAttr.getValue().str() : "unnamed";
        llvm::errs() << "  - Task " << name << " (repId=" << tasks[i].repId
                     << ")\n";
      }
    }

    numScheduled += currentLevel.size();
    std::vector<size_t> nextLevel;
    for (size_t t : currentLevel)
      for (size_t s : successors[t])
        if (--inDegree[s] == 0)
          nextLevel.push_back(s);
    llvm::sort(nextLevel);
    levels.push_back(std::move(currentLevel));
    currentLevel = std::move(nextLevel);
    level++;
  }

  if (numScheduled < n) {
    mlir::InFlightDiagnostic diag = scheduleOp.emitError()
                                    << "dependence cycle: " << n - numScheduled
                                    << " tasks cannot be scheduled";
    for (size_t i = 0; i < n; ++i)
      if (inDegree[i] > 0)
        diag.attachNote(tasks[i].op->getLoc()) << "not scheduled";
    return diag;
  }

  DHIR_DEPGRAPH_LOG(llvm::errs()
                    << "Scheduling complete: " << level << " levels\n");
  return mlir::success();
}

} // namespace dhir
} // namespace mlir

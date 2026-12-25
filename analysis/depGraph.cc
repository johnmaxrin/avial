#include "analysis/scheduleAlias.h"
#include "analysis/depGraph.h"

#include "analysis/bodyWrites.h"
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

// Whether two boxes, given by offsets and sizes per dim, overlap. Boxes whose
// ranks differ cannot be compared, so they may overlap.
static bool rangesOverlap(llvm::ArrayRef<int64_t> offset1,
                          llvm::ArrayRef<int64_t> size1,
                          llvm::ArrayRef<int64_t> offset2,
                          llvm::ArrayRef<int64_t> size2) {
  if (offset1.size() != size1.size() || offset2.size() != size2.size() ||
      offset1.size() != offset2.size())
    return true;

  for (size_t dim = 0; dim < offset1.size(); ++dim) {
    int64_t start1 = offset1[dim];
    __int128 end1 = __int128(start1) + size1[dim];
    int64_t start2 = offset2[dim];
    __int128 end2 = __int128(start2) + size2[dim];

    // No overlap in this dimension means no overall overlap
    if (end1 <= start2 || end2 <= start1)
      return false;
  }

  return true;
}

namespace {

// The buffers a memref access may touch and, for a static unit-stride subview
// of a single buffer, the range it covers.
struct MemRefAccess {
  llvm::SmallVector<mlir::Value> bases;
  bool unknownBase = false; // May alias any buffer
  llvm::SmallVector<int64_t> offsets;
  llvm::SmallVector<int64_t> sizes;
  bool isSubview = false;
};

} // namespace

static MemRefAccess getMemRefAccess(mlir::Value val) {
  MemRefAccess access;
  access.unknownBase = !collectUnderlyingMemRefs(val, access.bases);

  auto subviewOp = val.getDefiningOp<mlir::memref::SubViewOp>();
  if (!subviewOp || access.unknownBase || access.bases.size() != 1)
    return access;

  // Nested, dynamic or strided subviews: treat as whole-buffer accesses.
  mlir::Value source = subviewOp.getSource();
  bool sourceIsBase = source == access.bases.front();
  bool hasDynamicOrStrided =
      llvm::any_of(subviewOp.getStaticOffsets(), mlir::ShapedType::isDynamic) ||
      llvm::any_of(subviewOp.getStaticSizes(), mlir::ShapedType::isDynamic) ||
      !llvm::all_of(subviewOp.getStaticStrides(),
                    [](int64_t s) { return s == 1; });
  if (sourceIsBase && !hasDynamicOrStrided) {
    access.isSubview = true;
    llvm::append_range(access.offsets, subviewOp.getStaticOffsets());
    llvm::append_range(access.sizes, subviewOp.getStaticSizes());
  }
  return access;
}

// Whether two memory accesses may touch the same memory.
static bool accessesConflict(const MemRefAccess &access1,
                             const MemRefAccess &access2) {
  if (access1.unknownBase || access2.unknownBase)
    return true;

  bool sharesBase = llvm::any_of(access1.bases, [&](mlir::Value base) {
    return llvm::is_contained(access2.bases, base);
  });
  if (!sharesBase)
    return false;

  // Only two subviews of the same single buffer can be told apart.
  if (!access1.isSubview || !access2.isSubview)
    return true;
  return rangesOverlap(access1.offsets, access1.sizes, access2.offsets,
                       access2.sizes);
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
  const auto &group = shardGroups.find(member.repId)->second;
  return ArrayRef<TaskOpInfo>(tasks).slice(group.first,
                                           group.placements.size());
}

const TaskOpInfo *DependencyGraph::owner(const TaskOpInfo &member,
                                         Attribute device) const {
  const auto &group = shardGroups.find(member.repId)->second;
  auto it = group.placements.find(device);
  return it == group.placements.end() ? nullptr : &tasks[it->second];
}

// IDs propose membership only. Validate the common control point, interval
// order, output correspondence and unique logical placements first.
LogicalResult DependencyGraph::indexShards() {
  for (auto [i, t] : llvm::enumerate(tasks)) {
    auto [it, fresh] = shardGroups.try_emplace(
        t.repId, ShardGroup{i, DenseMap<Attribute, size_t>()});
    auto &first = tasks[it->second.first];
    if (!fresh && (first.emissionGroup != t.emissionGroup ||
                   first.op->getBlock() != t.op->getBlock() ||
                   tasks[i - 1].repId != t.repId ||
                   first.actualBuffer != t.actualBuffer ||
                   first.op->getAttr("outputPartitionDims") !=
                       t.op->getAttr("outputPartitionDims")))
      return t.op->emitError("inconsistent CPU shard group");
    if (!fresh) {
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

LogicalResult
DependencyGraph::planShards(ScheduleOp schedule, const ScheduleStage &stage,
                            const ScheduleObservations &inventory) {
  Block &body = *stage.ops.front()->getBlock();
  guards.index(body.getParentOp());
  body.walk([&](scf::IfOp branch) { guards.index(branch); });
  DenseSet<Operation *> members(stage.ops.begin(), stage.ops.end());
  size_t group = 0;
  std::function<LogicalResult(Block &)> collect =
      [&](Block &block) -> LogicalResult {
    for (Operation &op : block.without_terminator()) {
      if (&block == &body && !members.contains(&op))
        continue;
      if (auto task = dyn_cast<TaskOp>(op)) {
        auto info = inventory.taskInfo(task);
        info.emissionGroup = group;
        if (info.isGPU() || !info.shardGroup || *info.shardGroup != info.repId)
          return task.emitOpError(
              "expected CPU shards with matching shardGroup and repId");
        if (!info.capturedWrites.empty())
          return task.emitOpError("undeclared write in CPU shard");
        tasks.push_back(std::move(info));
        continue;
      }
      if (containsTaskOp(op)) {
        if (!isa<scf::ForOp, scf::WhileOp, scf::IfOp>(op))
          return op.emitError("unsupported nested task control flow");
        for (Region &region : op.getRegions()) {
          if (region.empty())
            continue;
          ++group;
          if (failed(collect(region.front())))
            return failure();
        }
      } else if (isMemoryEffectFree(&op) ||
                 isa<memref::AllocOp, memref::AllocaOp>(op))
        continue;
      ++group;
    }
    return success();
  };
  if (failed(collect(body)) || failed(indexShards()))
    return failure();
  AliasAnalysis aliases(schedule);
  aliases.addAnalysisImplementation(ScheduleAllocationAliasAnalysis(schedule));
  std::vector<size_t> fast(tasks.size()), strict(tasks.size());
  std::vector<SmallVector<std::pair<Value, bool>>> uses(tasks.size());
  for (size_t i = 0; i < tasks.size(); ++i) {
    auto &t = tasks[i];
    auto add = [&](Value value, bool write) {
      if (isa<MemRefType>(value.getType()))
        uses[i].emplace_back(value, write);
    };
    for (auto v : t.memoryReads)
      add(v, false);
    for (auto v : t.writes)
      add(v, true);
    // A completion may publish the entire logical destination, including
    // cells outside the written view. Keep these effects ordered as well as
    // any accesses to a private partial buffer.
    for (auto [slot, value] : llvm::enumerate(t.actualBuffer))
      if (value != t.writes[slot])
        add(value, true);
  }
  for (size_t begin = 0; begin < tasks.size();) {
    size_t end = begin;
    size_t id = tasks[begin].emissionGroup;
    while (end < tasks.size() && tasks[end].emissionGroup == id)
      ++end;
    EmissionGroupPlan plan;
    size_t offset = levels.size();
    // Contract only contiguous groups. All external edges point forward,
    // so the maximum predecessor level over every member is final before
    // any successor is visited. Keep per-pair alias evidence for both arms.
    for (size_t j = begin; j < end; ++j) {
      const auto &group = shardGroups.find(tasks[j].repId)->second;
      size_t first = group.first;
      for (size_t i = 0; i < first; ++i) {
        bool hard =
            tasks[i].touchesUnknownMemory || tasks[j].touchesUnknownMemory;
        SmallVector<std::pair<Value, Value>> pairs;
        for (auto [a, wa] : uses[i])
          for (auto [b, wb] : uses[j]) {
            if (!wa && !wb)
              continue;
            Value x = uniqueBufferBase(a), y = uniqueBufferBase(b);
            auto proof = disjointStorage(aliases, x, y);
            if (proof.isProven() || (guards.provesDisjoint(tasks[i].op, a, b) &&
                                     guards.provesDisjoint(tasks[j].op, a, b)))
              continue;
            if (x && x == y) {
              if (i >= begin &&
                  accessesConflict(getMemRefAccess(a), getMemRefAccess(b)))
                hard = true;
              continue;
            }
            if (i < begin || proof.status != ProofStatus::Unknown || !x || !y ||
                !isSameOrSafeViewOf(a, x) || !isSameOrSafeViewOf(b, y) ||
                !supportsRuntimeDisjointLayout(x) ||
                !supportsRuntimeDisjointLayout(y)) {
              hard = true;
              if (wa && !guards.provesDisjoint(tasks[i].op, a, b))
                tasks[i].refresh[x] = "task-alias";
              if (wb && !precedesVersion(tasks[j].op, tasks[i].op) &&
                  !guards.provesDisjoint(tasks[j].op, a, b))
                tasks[j].refresh[y] = "task-alias";
            } else
              pairs.emplace_back(x, y);
          }
        if (i < begin || (!hard && pairs.empty()))
          continue;
        strict[first] = std::max(strict[first], strict[i] + 1);
        if (hard) {
          fast[first] = std::max(fast[first], fast[i] + 1);
          tasks[j].deps.push_back(i);
          DHIR_DEPGRAPH_LOG(llvm::errs()
                            << "Memory dependency detected between CPU tasks "
                            << i << " and " << j << "\n");
          for (auto [a, b] : pairs) {
            tasks[i].refresh[a] = "ordered-alias";
            tasks[j].refresh[b] = "ordered-alias";
          }
        } else
          for (auto [a, b] : pairs)
            if (!llvm::is_contained(plan.guardPairs, std::make_pair(a, b)) &&
                !llvm::is_contained(plan.guardPairs, std::make_pair(b, a)))
              plan.guardPairs.emplace_back(a, b);
      }
      if (j + 1 != first + group.placements.size())
        continue;
      if (offset + fast[first] >= levels.size())
        levels.emplace_back();
      if (strict[first] >= plan.conservativeLevels.size())
        plan.conservativeLevels.emplace_back();
      for (size_t member = first; member <= j; ++member) {
        fast[member] = fast[first];
        strict[member] = strict[first];
        levels[offset + fast[first]].push_back(member);
        plan.conservativeLevels[strict[first]].push_back(member);
      }
    }
    if (!plan.guardPairs.empty() &&
        std::equal(fast.begin() + begin, fast.begin() + end,
                   strict.begin() + begin)) {
      // Even a pre-existing hard edge cannot make a remote reader current.
      for (auto [a, b] : plan.guardPairs) {
        for (size_t index = begin; index < end; ++index) {
          tasks[index].refresh[a] = "suppressed-guard";
          tasks[index].refresh[b] = "suppressed-guard";
        }
      }
      plan.guardPairs.clear();
    }
    if (!plan.guardPairs.empty()) {
      for (size_t k = offset; k < levels.size(); ++k)
        plan.optimisticLevels.push_back(k);
      guardedGroups.try_emplace(id, std::move(plan));
    }
    begin = end;
  }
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

  std::vector<MemRefAccess> accesses;
  llvm::DenseMap<mlir::Value, size_t> accessOf;
  struct Use {
    size_t task;
    size_t access;
    Value view;
    bool write;
  };
  llvm::DenseMap<mlir::Value, llvm::SmallVector<Use>> usesByBase;
  std::vector<bool> readsUnknown(n), writesUnknown(n), touchesMemory(n),
      writesMemory(n);
  for (size_t t = 0; t < n; ++t) {
    TaskOpInfo &task = tasks[t];
    auto addUse = [&](mlir::Value value, bool write) {
      auto [it, inserted] = accessOf.try_emplace(value, accesses.size());
      if (inserted)
        accesses.push_back(getMemRefAccess(value));
      const MemRefAccess &access = accesses[it->second];
      touchesMemory[t] = true;
      if (write)
        writesMemory[t] = true;
      if (access.unknownBase) {
        (write ? writesUnknown : readsUnknown)[t] = true;
        return;
      }
      for (mlir::Value base : access.bases)
        usesByBase[base].push_back({t, it->second, value, write});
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
      if (ordered(t) || ordered(u) ||
          (writesUnknown[t] && touchesMemory[u]) ||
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
        if (other.task != w.task &&
            accessesConflict(accesses[w.access], accesses[other.access]))
          addConflict(w.task, other.task);
    }
  }
  if (!writers.empty()) {
    auto schedule = tasks.front().op->getParentOfType<ScheduleOp>();
    AliasAnalysis aliases(schedule);
    aliases.addAnalysisImplementation(ScheduleAllocationAliasAnalysis(schedule));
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
    for (size_t i : candidates[j]) {
      // Same repId means the same replicate: those tasks run in parallel.
      bool sameReplicate = !tasks[i].isMemoryOp && !tasks[j].isMemoryOp &&
                           tasks[i].repId >= 0 &&
                           tasks[i].repId == tasks[j].repId;
      if (!sameReplicate)
        deps.push_back(i);
    }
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

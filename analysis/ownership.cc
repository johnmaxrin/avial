#include "analysis/ownershipPlan.h"
#include "analysis/accessDependence.h"
#include "analysis/window.h"
#include "analysis/accessProof.h"
#include "analysis/bodyWrites.h"
#include "includes/clusterConfig.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"
#include "analysis/scheduleObservations.h"
#include "analysis/placementDemand.h"
#include "includes/memrefLayout.h"
#include "analysis/scheduleAlias.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

namespace mlir::dhir {
namespace {
// A task with fixed placement cannot be silently moved to the root when a
// payload backedge aliases. For a single linear pass we can check the live
// addresses at execution, just as for dynamic transport endpoints.
static std::optional<EntryCheck>
linearEntryCheck(const TaskOpInfo::EntryDependence &edge, Operation *task) {
  auto loop = dyn_cast<scf::ForOp>(edge.writer->getParentOp());
  if (!loop || loop->getParentOp() != task || loop.getUnsignedCmp() ||
      edge.reader->getParentOp() != loop || edge.reader == edge.writer ||
      !edge.reader->isBeforeInBlock(edge.writer) ||
      getConstantIntValue(loop.getStep()) != 1)
    return std::nullopt;
  auto lo = getConstantIntValue(loop.getLowerBound());
  auto hi = getConstantIntValue(loop.getUpperBound());
  auto layout = DataLayout::closest(task);
  if (!lo || !hi || *lo < 0 || *lo >= *hi ||
      layout.getTypeSizeInBits(loop.getInductionVar().getType()) != 64)
    return std::nullopt;
  auto span = [&](Value v, Operation *op) -> std::optional<EntrySpan> {
    auto view = getStaticViewLayout(v);
    auto access = getAccessOperands(op);
    if (!view || view->shape.size() != 1 || view->strides[0] != 1 || !access ||
        !definedOutsideScope(v, task))
      return std::nullopt;
    auto type = cast<MemRefType>(v.getType());
    Type element = type.getElementType();
    if (type.getMemorySpace() || !element.isIntOrIndexOrFloat())
      return std::nullopt;
    auto bits = layout.getTypeSizeInBits(element);
    if (bits != 8 && bits != 16 && bits != 32 && bits != 64)
      return std::nullopt;
    auto delta = accessIVOffset(op, access->buffer, 0, loop.getInductionVar());
    int64_t start, end;
    if (!delta || llvm::AddOverflow(*lo, *delta, start) || start < 0 ||
        llvm::AddOverflow(*hi, *delta, end) || end > view->shape[0])
      return std::nullopt;
    int64_t bytes = bits.getFixedValue() / 8;
    if (llvm::MulOverflow(view->offset + start, bytes, start) ||
        llvm::MulOverflow(view->offset + end, bytes, end))
      return std::nullopt;
    return EntrySpan{v, start, end};
  };
  auto write = span(edge.store, edge.writer),
       read = span(edge.read, edge.reader);
  if (!write || !read)
    return std::nullopt;
  bool sameWidth = write->end - write->begin == read->end - read->begin;
  return EntryCheck{*write, *read, sameWidth};
}

// Collective control has already established identical enclosing loop IVs.
// Within one group invocation a path can fix an IV to a constant. Substitute
// that value in the other path's guards. This never rules out a backedge.
static bool exclusiveInIteration(Operation *read, Operation *write) {
  auto comparisons = [](Operation *op) {
    SmallVector<arith::CmpIOp> comparisons;
    for (Operation *p = op->getParentOp(); !isa<TaskOp>(p);
         p = p->getParentOp()) {
      auto branch = dyn_cast<scf::IfOp>(p);
      if (!branch || !branch.getThenRegion().isAncestor(op->getParentRegion()))
        continue;
      for (Value term : positiveConjuncts(branch.getCondition()))
        if (auto cmp = term.getDefiningOp<arith::CmpIOp>())
          comparisons.push_back(cmp);
    }
    return comparisons;
  };
  auto a = comparisons(read), b = comparisons(write);
  auto contradicts = [&](arith::CmpIOp bind, arith::CmpIOp test) {
    if (bind.getPredicate() != arith::CmpIPredicate::eq)
      return false;
    Value iv = bind.getLhs();
    auto arg = dyn_cast<BlockArgument>(iv);
    if (!arg || !iv.getType().isIndex() || test.getLhs() != iv)
      return false;
    auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
    if (!loop || loop.getInductionVar() != iv || !loop->isAncestor(read) ||
        !loop->isAncestor(write))
      return false;
    auto fixed = getConstantIntValue(bind.getRhs());
    auto other = getConstantIntValue(test.getRhs());
    if (!fixed || !other)
      return false;
    auto width = DataLayout::closest(loop)
                     .getTypeSizeInBits(iv.getType())
                     .getFixedValue();
    return width && width <= 64 &&
           !arith::applyCmpPredicate(test.getPredicate(), APInt(width, *fixed),
                                     APInt(width, *other));
  };
  for (auto lhs : a)
    for (auto rhs : b)
      if (contradicts(lhs, rhs) || contradicts(rhs, lhs))
        return true;
  return false;
}

// Predicates on task-local IVs do not constrain another owner's execution.
// Every store to the corresponding output on every peer must be excluded.
static bool excludesPeerWrites(Operation *read, ArrayRef<TaskOpInfo> group,
                               unsigned slot, const ShardAccesses &accesses) {
  for (const auto &peer : group) {
    if (peer.op->isAncestor(read))
      continue;
    auto task = cast<TaskOp>(peer.op);
    for (const auto &write : accesses.find(peer.op)->second)
      if (write.isWrite &&
          resolveTaskOperand(task, write.memref) == peer.writes[slot] &&
          !exclusiveInIteration(read, write.op))
        return false;
  }
  return true;
}

// Disjoint owner coordinates require disjoint storage. Slicing and casting
// an identity descriptor preserve injectivity with positive slice strides.
static bool independentCoordinates(Value field) {
  while (auto type = dyn_cast<MemRefType>(field.getType())) {
    if (type.getLayout().isIdentity())
      return true;
    if (auto alias = field.getDefiningOp<memref::CastOp>()) {
      field = alias.getSource();
      continue;
    }
    auto slice = field.getDefiningOp<memref::SubViewOp>();
    if (!slice || !llvm::all_of(slice.getMixedStrides(), [](OpFoldResult step) {
          return getConstantIntValue(step).value_or(0) > 0;
        }))
      return false;
    field = slice.getSource();
  }
  return false;
}

// All cuts are ordered and checked before any member runs. An access
// below the first cut cannot overlap even a different owner's stores.
static bool readsBeforeGroup(Operation *read, const ShardRegion &first,
                             const ShardRegion &last) {
  auto load = dyn_cast<memref::LoadOp>(read);
  if (!load)
    return false;
  Value index = load.getIndices()[first.axis];
  auto start = getConstantIntValue(first.start);
  auto coordinate = getConstantIntValue(index);
  if (start && coordinate)
    return *coordinate < *start;

  auto lower = dyn_cast<Value>(first.start);
  if (!lower)
    return false;
  // Dynamic partitioning normalizes an empty domain to [0, 0).
  // Strip the select only if the opposite arm makes ALL shards empty.
  if (auto select = lower.getDefiningOp<arith::SelectOp>()) {
    auto upper = dyn_cast<Value>(last.end);
    if (!upper)
      return false;
    if (auto maximum = upper.getDefiningOp<arith::MaxSIOp>();
        maximum && maximum.getRhs() == lower)
      upper = maximum.getLhs();
    auto end = upper.getDefiningOp<arith::SelectOp>();
    if (!end || end.getCondition() != select.getCondition() ||
        !equalIndexExpressions(select.getFalseValue(), end.getFalseValue())
             .isProven())
      return false;
    lower = select.getTrueValue();
  }
  auto signedLoop = [](Value iv) -> scf::ForOp {
    auto arg = dyn_cast<BlockArgument>(iv);
    if (!arg)
      return {};
    auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
    return loop && !loop.getUnsignedCmp() && loop.getInductionVar() == iv
               ? loop
               : scf::ForOp();
  };
  // A signed loop IV is strictly below its upper bound, so IV + 1
  // cannot wrap even if the add carries no overflow flags.
  if (auto add = lower.getDefiningOp<arith::AddIOp>();
      add && getConstantIntValue(add.getRhs()) == 1 &&
      signedLoop(add.getLhs())) {
    lower = add.getLhs();
    if (index == lower)
      return true;
  }
  auto loop = signedLoop(index);
  return loop && loop.getUpperBound() == lower;
}

// A group executes without communication between members, even in the strict
// alias schedule. Check actual loads and captures against all logical outputs
// before contracting that group for visibility or residency. indexShards
// establishes ordered intervals, verifyShardWriters confines their stores,
// and reduction completion separately checks seed and partial isolation.
static LogicalResult verifyShardIndependence(const DependencyGraph &graph,
                                             const ShardRegions &regions,
                                             const ShardAccesses &accesses,
                                             AliasAnalysis &aliases) {
  for (const auto &leader : graph.tasks) {
    auto group = graph.shards(leader);
    if (!leader.shardGroup || group.size() < 2 || &leader != &group.front())
      continue;
    auto separated = [&](Value a, Value b) {
      return graph.guards.provesSeparated(aliases, leader.op, a, b) ||
             disjointStaticSubviews(a, b);
    };
    ArrayRef<ShardRegion> outputs = regions.find(leader.op)->second;
    for (auto [slot, output] : llvm::enumerate(outputs)) {
      if (output.axis < 0)
        continue;
      Value field = output.logical;
      if (!independentCoordinates(field))
        return leader.op->emitOpError()
               << "cannot prove independent coordinates for shard output "
               << slot;
      for (const auto &other : outputs.take_front(slot))
        if (other.axis >= 0 && !separated(field, other.logical))
          return leader.op->emitOpError(
              "cannot prove separation of shard outputs");
      for (const auto &member : group) {
        auto task = cast<TaskOp>(member.op);
        const auto &region = regions.find(member.op)->second[slot];
        for (const BufferAccess &access : accesses.find(member.op)->second) {
          if (access.isWrite)
            continue;
          Value view = resolveTaskOperand(task, access.memref);
          if (separated(field, view) ||
              shardOwnsRead(region, task, access, view) ||
              (view == field &&
               readsBeforeGroup(access.op, output,
                                regions.find(group.back().op)->second[slot])))
            continue;
          // A nonlocal read may still be disjoint in time. Do not use this
          // exception across different, possibly aliased descriptors.
          if (isSameOrSafeViewOf(view, field) &&
              excludesPeerWrites(access.op, group, slot, accesses))
            continue;
          return access.op->emitOpError() << "cannot prove independence from "
                                             "peer writes to shard output "
                                          << slot;
        }
      }
    }
  }
  return success();
}

} // namespace

class VerifiedSchedule::Builder {
  const DependencyGraph &graph;
  Operation *scope;
  VerifiedSchedule plan;
  EntryInputs entries;
  DenseMap<Value, SmallVector<std::pair<const TaskOpInfo *, unsigned>>> writers;
  // Straight-line coverage is checked per view by entryInputs. Only the
  // loop proof can additionally supply an input across an iteration edge.
  bool suppliedByLoop(const TaskOpInfo &task, Value field) const {
    auto it = writers.find(field);
    if (it == writers.end())
      return false;
    for (auto [producer, slot] : it->second) {
      auto &transfer = plan.lookup(*producer, slot);
      if (transfer.exitLoop && transfer.exitLoop->isAncestor(task.op))
        return true;
    }
    return false;
  }
  bool print;
  static Value baseOf(Value value) {
    return value ? uniqueBufferBase(value) : Value();
  }

  // Keep the copy at its original point. A private copy consumed solely by
  // root can also follow a complete distributed GPU producer. The root
  // demand gathers the other owners' rows while its own stay on the GPU.
  bool canCopyOnRoot(memref::CopyOp copy, const ShardRegions &regions) const {
    auto found = writers.find(copy.getSource());
    if (found == writers.end())
      return false;
    bool produced = false;
    for (auto [writer, slot] : found->second) {
      if (writer->op->getBlock() != copy->getBlock())
        return false;
      auto peers = graph.shards(*writer);
      if (peers.size() == 1) {
        if (writer->node)
          return false;
      } else if (peers.front().node ||
                 !llvm::all_of(
                     peers,
                     [](const TaskOpInfo &peer) { return peer.isGPU(); }) ||
                 !completeSlabs(graph, regions, *writer, slot))
        return false;
      produced |= writer->op->isBeforeInBlock(copy);
    }
    return produced &&
           hasPrivateCopyReaders(copy, scope, [&](Operation *op, Value base) {
             auto pos = graph.position.find(op);
             if (pos == graph.position.end())
               return false;
             const auto &reader = graph.tasks[pos->second];
             return !reader.node && graph.shards(reader).size() == 1 &&
                    llvm::is_contained(reader.memoryReads, base) &&
                    !llvm::is_contained(reader.writes, base) &&
                    !llvm::is_contained(reader.actualBuffer, base);
           });
  }

  // Compare the entire owner map, including nodes that do not appear
  // among the final readers. A forwarding copy has just one set of cuts.
  bool sameCopyCuts(const OwnerCopy &a, const OwnerCopy &b,
                    const ShardRegions &regions) const {
    auto peers = graph.shards(graph.tasks[a.group]);
    const auto &other = graph.tasks[b.group];
    if (graph.shards(other).size() != peers.size())
      return false;
    for (const auto &peer : peers) {
      auto *match = graph.owner(other, cast<TaskOp>(peer.op).getTarget());
      if (!match)
        return false;
      const auto &x = regions.find(peer.op)->second[a.slot];
      const auto &y = regions.find(match->op)->second[b.slot];
      if (x.axis != y.axis ||
          getConstantIntValue(x.start) != getConstantIntValue(y.start) ||
          getConstantIntValue(x.end) != getConstantIntValue(y.end))
        return false;
    }
    return true;
  }

  // Check the actual observations as well as the SSA walk. Task-local
  // views can differ from the descriptor passed to the task. During
  // selection a new forwarding copy would inherit this component's cuts.
  // On replay every such copy must already have a compatible action.
  bool copyReadsCovered(memref::CopyOp copy, const OwnerCopy &action,
                        const ScheduleObservations &inventory,
                        Operation *forward = nullptr) const {
    const auto &writer = graph.tasks[action.group];
    const auto &regions = inventory.regions;
    auto axis = regions.find(writer.op)->second[action.slot].axis;
    Value dst = baseOf(copy.getTarget());
    bool valid = true;
    inventory.forPotentialUses(dst, [&](const BufferObservation &use) {
      if (!valid || use.base != dst || use.op == copy ||
          use.kind == BufferObservation::Release ||
          precedesVersion(copy, use.op))
        return;
      if (use.kind == BufferObservation::Write && isa<memref::CopyOp>(use.op) &&
          disjointStaticSubviews(copy.getTarget(), use.view))
        return;
      if (use.kind == BufferObservation::Read && use.view == dst) {
        auto *next = plan.ownerCopy(use.op);
        valid = next ? (next->component || next->readerCuts) &&
                           sameCopyCuts(action, *next, regions)
                     : use.op == forward;
        return;
      }
      if (use.kind != BufferObservation::Task) {
        valid = false;
        return;
      }
      auto *owner = graph.owner(writer, cast<TaskOp>(use.op).getTarget());
      auto slab = getSlabRegion(use.view, axis);
      if (!owner || !slab || !sameCopyAxis(dst, slab->base, axis)) {
        valid = false;
        return;
      }
      const auto &part = regions.find(owner->op)->second[action.slot];
      auto lo = getConstantIntValue(part.start),
           hi = getConstantIntValue(part.end);
      valid = lo && hi && getConstantIntValue(slab->offset) == lo &&
              getConstantIntValue(slab->extent) == *hi - *lo;
    });
    return valid;
  }

  // Derive the cuts from an actual, complete set of producer views. A
  // reduction into an initialized tile may inherit old cells. The ordinary
  // read obligations for those cells and all earlier writers remain in force.
  std::optional<OwnerCopy> projectCopy(memref::CopyOp copy,
                                       const ScheduleObservations &inventory) {
    auto it = writers.find(copy.getSource());
    if (it == writers.end() || !isFreshAllocation(copy.getSource()))
      return std::nullopt;
    const TaskOpInfo *writer = nullptr;
    unsigned slot = 0;
    for (auto [task, index] : it->second) {
      if (task->op->getBlock() != copy->getBlock())
        return std::nullopt;
      if (task->op->isBeforeInBlock(copy)) {
        writer = task;
        slot = index;
      }
    }
    if (!writer || graph.shards(*writer).size() < 2 ||
        !completeSlabs(graph, inventory.regions, *writer, slot))
      return std::nullopt;
    int64_t axis = inventory.regions.find(writer->op)->second[slot].axis;
    if (!preservesCopyAxis(copy, axis))
      return std::nullopt;
    bool current = true;
    inventory.forPotentialUses(copy.getSource(), [&](const auto &use) {
      if (use.kind != BufferObservation::Write &&
          use.kind != BufferObservation::Release)
        return;
      auto *at = copy->getBlock()->findAncestorOpInBlock(*use.op);
      if (!at || (writer->op->isBeforeInBlock(at) && at->isBeforeInBlock(copy)))
        current = false;
    });
    if (!current)
      return std::nullopt;
    auto checkTarget = [&](memref::CopyOp part, CopyPath &path) {
      Value dst = baseOf(part.getTarget());
      auto reader = [&](Operation *op, Value view) {
        auto pos = graph.position.find(op);
        if (pos == graph.position.end() || !part->isBeforeInBlock(op))
          return false;
        const auto &task = graph.tasks[pos->second];
        return !task.touchesUnknownMemory &&
               llvm::is_contained(task.memoryReads, view) &&
               llvm::none_of(task.actualBuffer,
                             [&](Value v) { return baseOf(v) == dst; });
      };
      if (!hasPrivateCopyReaders(part, scope, reader, &path) ||
          llvm::any_of(path.assembly,
                       [&](memref::CopyOp component) {
                         return plan.copyOnRoot(component);
                       }) ||
          !copyReadsCovered(part, {writer->group, slot}, inventory,
                            path.forward))
        return false;
      // A partial target must keep its surrounding initialization. Leave
      // fills and all other disjoint pieces at their original host events.
      if (part.getTarget() == dst || !path.assembly.empty())
        return true;
      bool initialized = false;
      inventory.forPotentialUses(dst, [&](const auto &use) {
        if (use.kind == BufferObservation::Write && use.view == dst)
          if (auto *fill = fullStoreDomain(use.op))
            initialized |= fill->getBlock() == part->getBlock() &&
                           fill->isBeforeInBlock(part);
      });
      return initialized;
    };
    CopyPath path;
    if (!checkTarget(copy, path))
      return std::nullopt;
    if (path.forward) {
      CopyPath next;
      if (!preservesCopyAxis(path.forward, axis) ||
          !checkTarget(path.forward, next) || !next.assembly.empty() ||
          writers.count(path.forward.getSource()) ||
          plan.copyOnRoot(path.forward) || plan.stageCopy(path.forward))
        return std::nullopt;
      // Install only after both checks succeed. An existing action has
      // already been checked against the entire producer map above.
      plan.ownerCopies.try_emplace(path.forward,
                                   OwnerCopy{writer->group, slot, copy});
    }
    return OwnerCopy{writer->group, slot};
  }

  // A merged view, a subrange, or a chain of full copies can have different
  // row coordinates from its producer. Take the actual consumer's cuts and
  // project them back through each copy, in reverse program order. This is
  // useful for device copies where a full transfer would stage remote rows.
  std::optional<OwnerCopy>
  projectReaderCopy(memref::CopyOp copy,
                    const ScheduleObservations &inventory) const {
    Value src = copy.getSource(), dst = copy.getTarget(), base = baseOf(src);
    auto from = dyn_cast<MemRefType>(src.getType());
    auto to = dyn_cast<MemRefType>(dst.getType());
    if (!from || !to || !isFreshAllocation(dst) || !isFreshAllocation(base) ||
        !supportsSlabExchange(copy, to) || from.getShape() != to.getShape() ||
        getContiguity(from) != Contiguity::Contiguous ||
        !containsStaticRegion({base}, {src}) || plan.copyOnRoot(copy) ||
        plan.stageCopy(copy))
      return std::nullopt;
    int64_t axis = 0;
    while (axis < to.getRank() && to.getDimSize(axis) == 1)
      ++axis;
    if (axis == to.getRank())
      return std::nullopt;

    // A copy of an earlier copy is eligible only when its source was
    // populated in this block. A host clobber, release, or overlapping
    // writer through an alternate descriptor keeps the full host event.
    Operation *source = nullptr;
    auto it = writers.find(base);
    if (it != writers.end()) {
      if (it->second.size() != 1)
        return std::nullopt;
      auto [writer, slot] = it->second.front();
      if (!completeSlabs(graph, inventory.regions, *writer, slot))
        return std::nullopt;
      source = writer->op;
    }
    bool valid = true;
    inventory.forPotentialUses(base, [&](const BufferObservation &use) {
      if (use.base != base || (use.kind != BufferObservation::Write &&
                               use.kind != BufferObservation::Release))
        return;
      auto *at = copy->getBlock()->findAncestorOpInBlock(*use.op);
      if (at && copy->isBeforeInBlock(at))
        return;
      if (!source && isa<memref::CopyOp>(use.op) && use.view == base &&
          !plan.copyOnRoot(use.op))
        source = use.op;
      else
        valid = false;
    });
    if (!valid || !source || source->getBlock() != copy->getBlock() ||
        !source->isBeforeInBlock(copy))
      return std::nullopt;

    std::optional<OwnerCopy> action;
    auto readOnly = [&](Operation *op, Value view) {
      if (!copy->isBeforeInBlock(op))
        return false;
      if (auto *next = plan.ownerCopy(op)) {
        if (!next->readerCuts || view != dst)
          return false;
        action = *next;
        return true;
      }
      auto pos = graph.position.find(op);
      if (pos == graph.position.end())
        return false;
      const auto &task = graph.tasks[pos->second];
      if (task.touchesUnknownMemory ||
          !llvm::is_contained(task.memoryReads, view) ||
          llvm::any_of(task.actualBuffer,
                       [&](Value v) { return baseOf(v) == dst; }))
        return false;
      if (!action)
        for (auto [i, field] : llvm::enumerate(task.actualBuffer)) {
          if (inventory.regions.find(op)->second[i].axis == axis &&
              cast<MemRefType>(field.getType()).getDimSize(axis) ==
                  to.getDimSize(axis) &&
              graph.shards(task).size() > 1 &&
              completeSlabs(graph, inventory.regions, task, i)) {
            action = OwnerCopy{task.group, unsigned(i), nullptr, true};
            break;
          }
        }
      return action.has_value();
    };
    CopyPath path;
    if (!hasPrivateCopyReaders(copy, scope, readOnly, &path) || !action ||
        !copyReadsCovered(copy, *action, inventory))
      return std::nullopt;
    return action;
  }

  // Placement can only estimate the snapshot demand. Bind it to actual
  // peer reads here, including reads through per-task projections. Replay
  // against the independent observation index before emitting the action.
  bool needsEntryCopy(memref::CopyOp copy,
                      const ScheduleObservations *replay = nullptr) const {
    bool peer = false;
    auto readOnly = [&](Operation *op, Value view) {
      auto it = graph.position.find(op);
      if (it == graph.position.end())
        return false;
      const auto &task = graph.tasks[it->second];
      Value base = baseOf(view);
      auto aliases = [&](Value v) { return baseOf(v) == base; };
      if (llvm::any_of(task.actualBuffer, aliases) || task.touchesUnknownMemory)
        return false;
      if (task.node) {
        if (replay)
          replay->forPotentialUses(base, [&](const BufferObservation &use) {
            peer |= use.op == op && use.kind == BufferObservation::Task &&
                    use.base == base;
          });
        else
          peer |= llvm::any_of(task.memoryReads, aliases);
      }
      return true;
    };
    return hasEntryCopyReaders(copy, scope, readOnly) && peer;
  }

  static bool isLoopLocalPrivate(Operation *taskOp, Value base,
                                 Operation *scope) {
    if (!isFreshAllocation(base))
      return false;
    Operation *allocParent = base.getDefiningOp()->getParentOp();
    if (!allocParent || allocParent == scope || !scope->isAncestor(allocParent))
      return false;
    for (Operation *p = taskOp->getParentOp(); p && p != allocParent;
         p = p->getParentOp())
      if (!isa<scf::IfOp, DisjointOp>(p))
        return false;
    return allocParent->isAncestor(taskOp);
  }

  // Every strict level preceding another level can feed a remote reader.
  // A loop backedge also observes the final level. Record this alternative
  // in the plan so elision and emission see the same publication effects.
  void planAliasFallbacks() {
    for (const auto &item : graph.guardedGroups) {
      const auto &guard = item.second;
      DenseSet<Value> bases;
      for (auto [a, b] : guard.guardPairs) {
        bases.insert(a);
        bases.insert(b);
      }
      for (auto [i, level] : llvm::enumerate(guard.conservativeLevels)) {
        if (i + 1 == guard.conservativeLevels.size() &&
            !nearestEnclosingSerialLoop(graph.tasks[level.front()].op))
          break;
        for (size_t member : level) {
          const auto &task = graph.tasks[member];
          if (&graph.shards(task).front() != &task)
            continue;
          for (auto [out, buffer] : llvm::enumerate(task.actualBuffer))
            if (bases.contains(baseOf(buffer)))
              plan.outputs[task.group][out].broadcastOnAlias = true;
        }
      }
    }
  }

public:
  Builder(const DependencyGraph &graph, Operation *scope, bool print)
      : graph(graph), scope(scope), print(print) {}

  LogicalResult build(ScheduleObservations &inventory,
                      const ShardRegions &regions,
                      const ShardAccesses &accesses) {

    AliasAnalysis aliases(scope);
    aliases.addAnalysisImplementation(ScheduleAllocationAliasAnalysis(scope));
    if (failed(verifyShardIndependence(graph, regions, accesses, aliases)))
      return failure();
    for (const auto &task : graph.tasks) {
      if (task.isGPU()) {
        auto device = planDevice(task);
        if (failed(device))
          return failure();
        plan.devices.try_emplace(task.op, std::move(*device));
      }
      if (task.node)
        for (const auto &edge : task.entryDependences) {
          if (graph.guards.provesSeparated(aliases, task.op, edge.store,
                                           edge.read))
            continue;
          auto check = linearEntryCheck(edge, task.op);
          if (!check)
            return task.op->emitOpError(
                "cannot preserve a peer read after a write through possibly "
                "aliased entry descriptors");
          plan.entryChecks[task.op].push_back(*check);
        }
      auto needed = inventory.entryInputs(task, graph.guards);
      if (failed(needed))
        return failure();
      entries.try_emplace(task.op, std::move(*needed));
    }
    DenseSet<Value> otherViews;
    for (const auto &task : graph.tasks)
      if (&graph.shards(task).back() == &task)
        for (auto [i, field] : llvm::enumerate(task.actualBuffer)) {
          writers[field].emplace_back(&task, i);
          if (Value root = baseOf(field); root && root != field)
            otherViews.insert(root);
        }
    if (nodes() > 1) {
      // Resolve root-only copies before considering any assembly, including
      // components that occur after the first candidate in program order.
      SmallVector<memref::CopyOp> candidates;
      for (const auto &use : inventory.all())
        if (use.kind == BufferObservation::Read)
          if (auto copy = dyn_cast<memref::CopyOp>(use.op)) {
            if (canCopyOnRoot(copy, regions))
              plan.rootCopies.insert(copy);
            else if (needsEntryCopy(copy))
              plan.stagedCopies.insert(copy);
            else if (!otherViews.contains(copy.getSource()))
              candidates.push_back(copy);
          }
      for (auto copy : candidates)
        if (auto action = projectCopy(copy, inventory))
          plan.ownerCopies.try_emplace(copy, *action);
      if (!plan.devices.empty())
        for (auto copy : llvm::reverse(candidates))
          if (!plan.ownerCopy(copy) &&
              !otherViews.contains(baseOf(copy.getSource())))
            if (auto action = projectReaderCopy(copy, inventory))
              plan.ownerCopies.try_emplace(copy, *action);
    }
    inventory.indexReplacements(graph);
    if (failed(plan.residency.build(scope, graph, regions, accesses, inventory,
                                    entries, print)))
      return failure();
    // An immediate whole-field broadcast would overwrite another owner's
    // still-dirty slab. Decide once per field, across all writers and groups,
    // while allowing independent fields in the same level to differ.
    struct FieldDemand {
      bool immediate = false, afterLoop = false, rootReader = false;
      SmallVector<std::pair<size_t, unsigned>> outputs;
    };
    DenseMap<std::pair<Operation *, Value>, FieldDemand> fields;
    for (const auto &task : graph.tasks) {
      auto members = graph.shards(task);
      if (&members.front() != &task)
        continue;
      auto &list = plan.outputs[task.group];
      for (unsigned i = 0; i < task.writes.size(); ++i) {
        auto &entry = list.emplace_back();
        for (auto *parent = task.op->getParentOp(); parent && parent != scope;
             parent = parent->getParentOp())
          if (graph.guards.contains(parent) &&
              parent->getRegion(0).isAncestor(task.op->getParentRegion()))
            ++entry.guardDepth;
        if (regions.find(task.op)->second[i].reduction()) {
          auto completion =
              planReductionCompletion(graph, task, i, accesses, aliases);
          if (failed(completion))
            return failure();
          entry.reduction = std::move(*completion);
        }
        Value base = baseOf(task.actualBuffer[i]);
        Operation *loop = nearestEnclosingSerialLoop(task.op);
        Operation *bound = isLoopLocalPrivate(task.op, base, scope)
                               ? base.getDefiningOp()->getParentOp()
                               : scope;
        bool privateBuffer = base && isPrivateAllocation(base, bound);
        entry.delivery = privateBuffer && !entry.reduction
                             ? OutputDelivery::Local
                             : OutputDelivery::NodeZero;
        OutputDemand demand;
        for (const auto &member : members) {
          const auto &r = regions.find(member.op)->second[i];
          auto use =
              inventory.demand(member.op, r.reduction() ? r.logical : r.written,
                               graph, &entries, &plan);
          demand.afterLoop |= use.afterLoop;
          demand.serialConflictInLoop |= use.serialConflictInLoop;
          demand.rootReader |= use.rootReader;
          demand.unresolvedAlias |= use.unresolvedAlias;
          if (use.serialReader)
            demand.serialReader = use.serialReader;
          if (use.readers > demand.readers) {
            demand.readers = use.readers;
            demand.witness = use.witness;
          }
          if (member.floors[i] == OutputDelivery::EveryNode)
            entry.refreshReason = "explicit-broadcast";
          if (!member.shardGroup)
            entry.delivery = std::max(entry.delivery, member.floors[i]);
        }
        entry.reader =
            demand.serialReader ? demand.serialReader : demand.witness;
        entry.delivery = std::max(entry.delivery, demand.readers);
        if (demand.rootReader)
          entry.delivery = std::max(entry.delivery, OutputDelivery::NodeZero);
        if (demand.serialReader)
          entry.delivery = OutputDelivery::EveryNode;
        // The historical column contract observes the entire external field.
        if (task.shardGroup && regions.find(task.op)->second[i].axis > 0 &&
            isa_and_nonnull<BlockArgument>(base) && !loop)
          entry.refreshReason = "column-output";
        if (demand.unresolvedAlias &&
            !graph.guardedGroups.contains(task.emissionGroup)) {
          if (loop)
            return task.op->emitOpError()
                   << "cannot establish loop-carried visibility of output " << i
                   << " across possibly aliased descriptors";
          if (!task.shardGroup && entry.refreshReason.empty() &&
              (demand.serialReader || demand.rootReader ||
               demand.readers == OutputDelivery::EveryNode))
            return task.op->emitOpError()
                   << "cannot establish safe delivery of output " << i
                   << " across possibly aliased descriptors";
          if (task.shardGroup)
            entry.refreshReason = "task-alias";
        }
        if (!entry.refreshReason.empty())
          entry.delivery = OutputDelivery::EveryNode;
        entry.reason = entry.reader
                           ? entry.reader->getName().getStringRef().str()
                       : entry.local() ? "private owner-local version"
                                       : "output contract";
        // A single fully defined private version can stay distributed.
        // The consumer pays only for its missing rows, before first use.
        if (!entry.local() && !entry.reduction && privateBuffer && !loop &&
            !demand.rootReader && !demand.serialReader &&
            !demand.unresolvedAlias && entry.refreshReason.empty() &&
            base == task.actualBuffer[i] && !otherViews.contains(base) &&
            writers.find(base)->second.size() == 1) {
          if (auto window = projectWindow(graph, inventory, scope, task, i)) {
            entry.delivery = OutputDelivery::Local;
            entry.reason = "private slabs with checked input faces";
            entry.windowReader = window->consumer;
            if (print) {
              for (auto [node, owner] :
                   llvm::enumerate(window->exchange.owners))
                llvm::errs()
                    << "[window] group=" << task.group << " out=" << i
                    << " reader="
                    << graph.position.find(window->consumer)->second
                    << " node=" << node << " axis=" << window->exchange.axis
                    << " owned=[" << *getConstantIntValue(owner.start) << ","
                    << *getConstantIntValue(owner.end)
                    << ") left=" << owner.left << " right=" << owner.right
                    << "\n";
            }
            plan.residency.addWindow(window->consumer,
                                     std::move(window->exchange));
            continue;
          }
        }
        // A hard delivery at completion survives even a later full write.
        // A generated local floor leaves only real consumers and escapes.
        if (!entry.reduction && entry.refreshReason.empty() &&
            !graph.guardedGroups.contains(task.emissionGroup) &&
            !demand.rootReader && !demand.serialReader &&
            demand.readers == OutputDelivery::Local &&
            !demand.unresolvedAlias &&
            llvm::all_of(members, [&](const TaskOpInfo &member) {
              return member.floors[i] == OutputDelivery::Local;
            })) {
          if (auto *end = inventory.ownerSuccessor(task, i, graph)) {
            entry.materializeAt = end;
            entry.delivery = OutputDelivery::Local;
            entry.reason = "same owner carries the updated interval";
            continue;
          }
          if (auto *kill = inventory.replacement(members.back().op, base)) {
            entry.materializeAt = kill;
            entry.delivery = OutputDelivery::Local;
            entry.reason = "replaced by unconditional full write";
            continue;
          }
        }
        if (!loop)
          continue;
        // Without a fixed-owner proof a whole-field completion must cover a
        // possible backedge, including owners with a conditional write.
        if (task.shardGroup)
          entry.delivery = OutputDelivery::EveryNode;
        if (!plan.residency.contains(loop, base))
          continue;
        auto &field = fields[{loop, base}];
        field.outputs.emplace_back(task.group, i);
        field.immediate |=
            demand.serialConflictInLoop || !entry.refreshReason.empty() ||
            (!task.shardGroup && task.floors[i] != OutputDelivery::Local);
        field.afterLoop |= demand.afterLoop;
        field.rootReader |= demand.rootReader;
      }
    }
    planAliasFallbacks();
    for (auto &[key, field] : fields) {
      if (field.immediate)
        continue;
      auto [loop, base] = key;
      bool elide = !field.afterLoop && !field.rootReader &&
                   isPrivateAllocation(base, scope);
      for (auto [task, index] : field.outputs) {
        auto &entry = plan.outputs.find(task)->second[index];
        entry.exitLoop = loop;
        entry.delivery = field.afterLoop ? OutputDelivery::EveryNode
                         : elide         ? OutputDelivery::Local
                                         : OutputDelivery::NodeZero;
        entry.reason = "fixed owners until loop exit";
      }
    }
    // A whole publication consumes earlier retained pieces even when the
    // publishing task writes a disjoint part. Materialize them first.
    DenseSet<Value> published;
    for (const auto &writer : llvm::reverse(graph.tasks)) {
      if (&graph.shards(writer).front() != &writer)
        continue;
      for (auto [i, out] : llvm::enumerate(writer.actualBuffer)) {
        auto &action = plan.outputs.find(writer.group)->second[i];
        Value base = baseOf(out);
        if (action.local() && !action.exitLoop && published.contains(base) &&
            !inventory.ownerSuccessor(writer, i, graph)) {
          action.delivery = OutputDelivery::NodeZero;
          action.reason = "supply complement before publication";
        }
        if (writer.shardGroup && action.publishes(true))
          published.insert(base);
      }
    }
    planSnapshots(inventory);
    for (const auto &task : graph.tasks)
      if (failed(planBindings(task)))
        return failure();
    planLifetimes(aliases);
    planAllgathers(regions, accesses, aliases);
    if (failed(freeze(regions)))
      return failure();
    if (!plan.devices.empty()) {
      planHostAccess(graph, plan.host);
      planDeviceReuse(graph, plan, inventory, scope, plan.devices);
    }
    return verify(inventory, regions);
  }

  SmallVector<TaskOutputRegion> contributions(const TaskOpInfo &task,
                                              unsigned i, bool strict) const {
    SmallVector<TaskOutputRegion> result;
    auto &action = plan.lookup(task, i);
    for (auto &member : graph.shards(task))
      result.push_back({member.writes[i], static_cast<int>(member.node),
                        action.publishes(strict)});
    return result;
  }

  int nodes() const {
    return scope->getParentOfType<ModuleOp>()
        ->getAttrOfType<ArrayAttr>(kTargetDevicesAttrName)
        .size();
  }

  LogicalResult freeze(const ShardRegions &regions) {
    for (const auto &task : graph.tasks) {
      if (&graph.shards(task).front() != &task)
        continue;
      for (auto [i, field] : llvm::enumerate(task.actualBuffer)) {
        auto &entry = plan.outputs.find(task.group)->second[i];
        if (entry.exitLoop) {
          plan.exits[entry.exitLoop].emplace_back(task.group, i);
          DenseSet<Operation *> done;
          std::function<bool(Value)> require = [&](Value v) {
            if (definedOutsideScope(v, entry.exitLoop))
              return true;
            Operation *def = v.getDefiningOp();
            if (!def || def->getNumRegions() || !isPure(def))
              return false;
            if (done.insert(def).second) {
              if (!llvm::all_of(def->getOperands(), require))
                return false;
              entry.rebuild.push_back(def);
            }
            return true;
          };
          if (!require(field))
            return task.op->emitOpError("invalid exit field lifetime");
          for (auto &peer : graph.shards(task))
            for (auto endpoint : cast<TaskOp>(peer.op).getRangeOperands())
              if (!require(endpoint))
                return task.op->emitOpError("unavailable exit endpoint");
        }
        if (entry.local() || entry.reduction || entry.allgather)
          continue;
        const auto &r = regions.find(task.op)->second[i];
        // Replace assembly plus refresh with an exact collective only for
        // complete, dense slabs. A root-only assembly already moves each
        // remote byte once. Keep its direct transfers and hard refreshes.
        bool completeRows = task.shardGroup && r.axis == 0 && r.sliced() &&
                            entry.refreshReason.empty() && entry.publishes() &&
                            completeSlabs(graph, regions, task, i);
        bool exact =
            completeRows || (!task.shardGroup && (r.sliced() || r.whole()));
        SmallVector<Operation *> views;
        if (exact && entry.exitLoop)
          for (const auto &member : graph.shards(task)) {
            Value view = member.writes[i];
            if (definedOutsideScope(view, entry.exitLoop))
              continue;
            auto *def = view.getDefiningOp();
            if (!def || def->getNumRegions() || !isPure(def) ||
                llvm::any_of(def->getOperands(), [&](Value v) {
                  return !definedOutsideScope(v, entry.exitLoop);
                })) {
              if (!completeRows)
                return task.op->emitOpError("cannot rematerialize exit view");
              exact = false;
              break;
            }
            views.push_back(def);
          }
        if (exact) {
          // A complete inner-axis partition can use the same strided
          // point-to-point assembly as an explicitly partitioned field.
          // Never broadcast the complement of a partial view.
          if (r.sliced() && !entry.exitLoop &&
              getContiguity(cast<MemRefType>(r.written.getType())) ==
                  Contiguity::NonContiguous &&
              completeSlabs(graph, regions, task, i))
            continue;
          entry.exactViews = true;
          llvm::append_range(entry.rebuild, views);
          entry.transfers =
              planRegionExchange(contributions(task, i, false), nodes());
          if (entry.broadcastOnAlias)
            entry.strictTransfers =
                planRegionExchange(contributions(task, i, true), nodes());
        }
      }
    }
    return success();
  }

  // Resolve the remaining entry obligations after exit placement and
  // elision are final. A root snapshot would overwrite a retained owner's
  // newer bytes, including when its consumer runs inside another loop.
  void planSnapshots(ScheduleObservations &inventory) {
    auto supplied = [&](const TaskOpInfo &task, Value field) {
      for (auto *p = task.op->getParentOp(); p && p != scope;
           p = p->getParentOp())
        if (llvm::is_contained(plan.initialPublications(p), field))
          return true;
      return suppliedByLoop(task, field);
    };

    // Resolve all candidate scopes first. An outer snapshot also supplies
    // an optional inner loop, regardless of the order of their consumers.
    llvm::MapVector<Operation *, llvm::SetVector<Value>> candidates;
    for (const auto &task : graph.tasks) {
      for (Value field : entries.find(task.op)->second) {
        if (supplied(task, field))
          continue;
        // An invariant input uses a private copy, never an in-place
        // publication. Cross an inner loop only if it must execute.
        Operation *home = task.op;
        while (auto loop = dyn_cast<scf::ForOp>(home->getParentOp())) {
          if (home != task.op) {
            auto trips = cast<LoopLikeOpInterface>(home).getStaticTripCount();
            if (!trips || trips->isZero())
              break;
          }
          if (!inventory.loopInvariant(field, loop, graph.guards))
            break;
          home = loop;
        }
        candidates[home].insert(field);
      }
    }
    for (const auto &[home, fields] : candidates) {
      for (Value field : fields) {
        bool covered = false;
        for (auto *p = home->getParentOp(); p && p != scope;
             p = p->getParentOp()) {
          auto it = candidates.find(p);
          if (it != candidates.end() && it->second.contains(field)) {
            covered = true;
            break;
          }
        }
        if (!covered)
          plan.snapshots[home].push_back(field);
      }
    }
  }

  LogicalResult planBindings(const TaskOpInfo &task) {
    InputBindings binding;
    for (Value base : entries.find(task.op)->second)
      for (auto *p = task.op; p && p != scope; p = p->getParentOp())
        if (llvm::is_contained(plan.snapshotsAt(p), base)) {
          binding.copies.push_back(base);
          break;
        }
    if (binding.copies.empty())
      return success();

    DenseSet<Value> seen;
    std::function<bool(Value)> project = [&](Value v) {
      if (!isa<MemRefType>(v.getType()) || !seen.insert(v).second)
        return true;
      SmallVector<Value> bases;
      collectUnderlyingMemRefs(v, bases);
      if (llvm::none_of(bases,
                        [&](Value base) {
                          return llvm::is_contained(binding.copies, base);
                        }) ||
          llvm::is_contained(binding.copies, v))
        return true;
      InputProjection step{v, {}};
      if (auto view = v.getDefiningOp<ViewLikeOpInterface>()) {
        if (!isContainedView(view) || !project(view.getViewSource()))
          return false;
      } else if (auto select = v.getDefiningOp<arith::SelectOp>()) {
        if (!project(select.getTrueValue()) || !project(select.getFalseValue()))
          return false;
      } else if (auto branch = v.getDefiningOp<scf::IfOp>()) {
        unsigned index = cast<OpResult>(v).getResultNumber();
        for (unsigned arm : {0u, 1u}) {
          Block &block = branch->getRegion(arm).front();
          DenseSet<Operation *> done;
          std::function<bool(Value)> require = [&](Value value) {
            if (value.getParentBlock() != &block)
              return project(value);
            auto *op = value.getDefiningOp();
            if (!op || op->getNumRegions() || !isMemoryEffectFree(op))
              return false;
            if (done.insert(op).second) {
              if (!llvm::all_of(op->getOperands(), require))
                return false;
              step.arms[arm].push_back(op);
            }
            return true;
          };
          if (!require(block.getTerminator()->getOperand(index)))
            return false;
        }
      } else {
        return false;
      }
      binding.projections.push_back(std::move(step));
      return true;
    };
    for (Value value :
         llvm::concat<const Value>(task.reads, task.capturedReads, task.writes))
      if (!project(value))
        return task.op->emitOpError("cannot rebuild peer snapshot view ")
               << value;
    plan.bindings.try_emplace(task.op, std::move(binding));
    return success();
  }

  // A snapshot may survive adjacent levels until a possible write. Each
  // path has its own bindings. End the lifetime at the last actual consumer
  // before a clobber or a serial/control boundary.
  void planLifetimes(AliasAnalysis &aliases) {
    llvm::MapVector<Value, size_t> last;
    auto close = [&](bool strict) {
      for (auto [v, id] : last)
        plan.lifetimes[{id, strict}].release.push_back(v);
      last.clear();
    };
    auto visit = [&](ArrayRef<size_t> level, bool strict) {
      size_t id = level.front();
      auto &batch = plan.lifetimes[{id, strict}];
      for (size_t i : level)
        for (Value v : plan.snapshotsAt(graph.tasks[i].op)) {
          if (!last.count(v))
            batch.acquire.push_back(v);
          last[v] = id;
        }
      SmallVector<Value> expired;
      for (auto [v, consumer] : last) {
        for (size_t i : level) {
          auto &t = graph.tasks[i];
          auto overlaps = [&](Value out) {
            return !graph.guards.provesSeparated(aliases, t.op, v, out);
          };
          if (t.touchesUnknownMemory ||
              llvm::any_of(t.actualBuffer, overlaps) ||
              llvm::any_of(t.capturedWrites, overlaps)) {
            plan.lifetimes[{consumer, strict}].release.push_back(v);
            expired.push_back(v);
            break;
          }
        }
      }
      for (Value v : expired)
        last.erase(v);
    };
    // Visit each block in emission order. A pure subview between launches
    // does not read or modify the entry field, so keep a shared snapshot
    // through it. Control and both arms of an alias guard are independent.
    for (const auto &[block, events] : graph.blocks) {
      for (auto event : events) {
        if (event.kind == ScheduleEvent::Level) {
          visit(graph.levels[event.index], false);
          continue;
        }
        if (event.kind == ScheduleEvent::Serial && !plan.devices.empty() &&
            isDeviceProjection(event.op))
          continue;
        close(false);
        if (event.kind == ScheduleEvent::Guarded) {
          for (auto li :
               graph.guardedGroups.find(event.index)->second.optimisticLevels)
            visit(graph.levels[li], false);
          close(false);
        }
      }
      close(false);
    }
    for (auto &[id, guard] : graph.guardedGroups) {
      for (auto &level : guard.conservativeLevels)
        visit(level, true);
      close(true);
    }
  }

  // All other cells in the seeded rectangle are already common. Inspect
  // every verified store on every owner. The coordinate must be shared
  // and available at completion, independently of local task predicates.
  Value singleColumn(const TaskOpInfo &writer, unsigned slot,
                     const ShardAccesses &accesses) const {
    auto loop = dyn_cast<scf::ForOp>(writer.op->getParentOp());
    if (!loop)
      return {};
    Value column;
    for (const auto &member : graph.shards(writer)) {
      auto task = cast<TaskOp>(member.op);
      for (const auto &access : accesses.find(member.op)->second) {
        if (!access.isWrite ||
            resolveTaskOperand(task, access.memref) != member.writes[slot])
          continue;
        auto store = dyn_cast<memref::StoreOp>(access.op);
        if (!store || store.getIndices().size() != 2)
          return {};
        Value index = store.getIndices()[1];
        if ((column && column != index) ||
            (index != loop.getInductionVar() &&
             !(definedOutsideScope(index, task) &&
               (getConstantIntValue(index) ||
                (isa<BlockArgument>(index) &&
                 index.getParentRegion() == &scope->getRegion(0))))))
          return {};
        column = index;
      }
    }
    return column;
  }

  // An unfused refresh publishes the entire logical field. A subinterval
  // suffices only if the single writer has a common initial version and
  // every iteration refreshes all its modified rows before any other use.
  // Use just one group, slot and schedule for the whole collective.
  void planAllgathers(const ShardRegions &regions,
                      const ShardAccesses &accesses, AliasAnalysis &aliases) {
    auto devices = scope->getParentOfType<ModuleOp>()->getAttrOfType<ArrayAttr>(
        kTargetDevicesAttrName);
    for (const auto &level : graph.levels) {
      SmallVector<std::pair<const TaskOpInfo *, unsigned>> outputs;
      for (size_t id : level) {
        const auto &task = graph.tasks[id];
        if (&graph.shards(task).front() != &task)
          continue;
        for (unsigned i = 0; i < task.actualBuffer.size(); ++i)
          outputs.emplace_back(&task, i);
      }
      // Import records the logical destination for each slot. Distinct direct
      // allocations prove separation for the whole level in one pass. Include
      // even the slots that will not use a collective in this proof.
      DenseSet<Value> allocations;
      bool distinctAllocations =
          outputs.size() <= 1 || llvm::all_of(outputs, [&](const auto &output) {
            Value field = output.first->actualBuffer[output.second];
            return isFreshAllocation(field) && allocations.insert(field).second;
          });
      for (auto [task, i] : outputs) {
        auto &entry = plan.outputs.find(task->group)->second[i];
        if (!entry.publishes() || entry.exitLoop || entry.reduction ||
            !nearestEnclosingSerialLoop(task->op) ||
            graph.guardedGroups.contains(task->emissionGroup) ||
            !graph.hasContiguousOwners(*task, devices))
          continue;
        const auto &first = regions.find(task->op)->second[i];
        const auto &last =
            regions.find(graph.shards(*task).back().op)->second[i];
        Value buffer = first.logical;
        auto type = cast<MemRefType>(buffer.getType());
        // A complete set of exact dense views already has a checked static
        // collective. Reserve dynamic row tables for runtime intervals.
        if (!task->shardGroup && first.sliced())
          continue;
        if (first.axis != 0 || !type.getLayout().isIdentity() ||
            type.getRank() < 1 || type.getRank() > 3)
          continue;
        bool complete = getConstantIntValue(first.start) == 0 &&
                        matchesDimension(last.end, buffer, 0);
        if (!complete &&
            (cast<TaskOp>(task->op).getRangeOperands().empty() ||
             !plan.residency.hasSeededWriter(task->op->getParentOp(), buffer)))
          continue;
        // Views, repeated destinations and external storage still need the
        // full alias and guard proof before reordering publications.
        if (!distinctAllocations &&
            llvm::any_of(outputs, [&](const auto &other) {
              auto [writer, slot] = other;
              return (writer != task || slot != i) &&
                     !graph.guards.provesSeparated(aliases, task->op, buffer,
                                                   writer->actualBuffer[slot]);
            }))
          continue;
        // Dynamic counts and displacements are checked in the runtime.
        int64_t count = 1;
        entry.allgather = llvm::all_of(type.getShape(), [&](int64_t size) {
          return ShapedType::isDynamic(size) ||
                 (!llvm::MulOverflow(count, size, count) && count <= INT_MAX);
        });
        if (entry.allgather && type.getRank() == 2 &&
            plan.residency.hasSeededWriter(task->op->getParentOp(), buffer))
          entry.column = singleColumn(*task, i, accesses);
      }
    }
  }

  // Check the final plan after every projection, including strict paths,
  // snapshots and device bindings. No cost-model predicates are used here.
  LogicalResult verify(ScheduleObservations &inventory,
                       const ShardRegions &regions) const {
    // Replay destination observations independently of the candidate's SSA
    // walk. Every actual read must be contained in its own host copy. A GPU
    // producer must write its tile back before the serial event.
    for (auto &item : plan.ownerCopies) {
      auto *op = item.first;
      auto &action = item.second;
      auto copy = cast<memref::CopyOp>(op);
      if (action.readerCuts) {
        auto replay = projectReaderCopy(copy, inventory);
        if (!replay || !sameCopyCuts(action, *replay, regions))
          return op->emitOpError("unverified reader ranges for private copy");
        continue;
      }
      const auto &writer = graph.tasks[action.group];
      auto peers = graph.shards(writer);
      unsigned i = action.slot;
      Value dst = baseOf(copy.getTarget());
      auto axis = regions.find(writer.op)->second[i].axis;
      bool valid = completeSlabs(graph, regions, writer, i) &&
                   preservesCopyAxis(copy, axis) &&
                   isPrivateAllocation(dst, scope) &&
                   isPrivateAllocation(copy.getSource(), scope) &&
                   !plan.stageCopy(op) && !plan.copyOnRoot(op);
      if (action.component) {
        auto *part = plan.ownerCopy(action.component);
        valid &= part && !part->component && part->group == action.group &&
                 part->slot == i && action.component->isBeforeInBlock(op) &&
                 baseOf(cast<memref::CopyOp>(action.component).getTarget()) ==
                     copy.getSource();
      } else
        valid &= writer.actualBuffer[i] == copy.getSource();
      for (auto &peer : peers) {
        valid &= peer.op->getBlock() == op->getBlock() &&
                 peer.op->isBeforeInBlock(op);
        if (auto *device = plan.device(peer.op))
          valid &= llvm::any_of(device->buffers, [&](const DeviceBinding &b) {
            return b.value == peer.writes[i] && b.download;
          });
      }
      valid &= copyReadsCovered(copy, action, inventory);
      if (!valid)
        return op->emitOpError("unverified owner-local copy");
    }
    for (auto *op : plan.rootCopies)
      if (!canCopyOnRoot(cast<memref::CopyOp>(op), regions))
        return op->emitOpError("unverified node-zero copy");
    if (nodes() > 1)
      for (const auto &use : inventory.all())
        if (use.kind == BufferObservation::Read)
          if (auto copy = dyn_cast<memref::CopyOp>(use.op);
              copy && plan.stageCopy(copy) != needsEntryCopy(copy, &inventory))
            return copy.emitOpError("inconsistent host copy snapshot");
    SmallVector<size_t> levelOf(graph.tasks.size(), SIZE_MAX), strict(levelOf);
    for (auto [li, level] : llvm::enumerate(graph.levels))
      for (size_t id : level) {
        if (id >= levelOf.size() || levelOf[id] != SIZE_MAX)
          return scope->emitError("invalid task schedule");
        levelOf[id] = strict[id] = li;
      }
    for (auto &[group, check] : graph.guardedGroups) {
      for (auto li : check.optimisticLevels)
        for (auto id : graph.levels[li])
          strict[id] = SIZE_MAX;
      for (auto [li, level] : llvm::enumerate(check.conservativeLevels))
        for (size_t id : level) {
          if (id >= strict.size() || strict[id] != SIZE_MAX ||
              graph.tasks[id].emissionGroup != group)
            return scope->emitError("invalid strict task schedule");
          strict[id] = li;
        }
    }
    if (failed(verifyDevices(graph, plan, inventory, scope)))
      return failure();
    // Replay the entry obligations even for a strict schedule. Reordering
    // tasks cannot repair a dependence inside a single remote payload.
    AliasAnalysis aliases(scope);
    aliases.addAnalysisImplementation(ScheduleAllocationAliasAnalysis(scope));
    for (const auto &task : graph.tasks) {
      if (!task.node || task.entryDependences.empty())
        continue;
      auto checks = plan.checksFor(task.op);
      auto matches = [](const EntrySpan &a, const EntrySpan &b) {
        return a.view == b.view && a.begin == b.begin && a.end == b.end;
      };
      for (const auto &edge : task.entryDependences) {
        if (graph.guards.provesSeparated(aliases, task.op, edge.store,
                                         edge.read))
          continue;
        auto expected = linearEntryCheck(edge, task.op);
        if (!expected || checks.empty() ||
            !matches(checks.front().store, expected->store) ||
            !matches(checks.front().read, expected->read) ||
            checks.front().allowCoincidence != expected->allowCoincidence)
          return task.op->emitOpError("invalid peer binding overlap check");
        checks = checks.drop_front();
      }
      if (!checks.empty())
        return task.op->emitOpError("unmatched peer binding overlap check");
    }
    DenseSet<Value> live;
    auto replay = [&](ArrayRef<size_t> level, bool conservative) {
      auto &batch = plan.levelInputs(level.front(), conservative);
      for (Value field : batch.acquire)
        if (!live.insert(field).second)
          return false;
      for (auto i : level)
        for (Value field : plan.snapshotsAt(graph.tasks[i].op))
          if (!live.contains(field))
            return false;
      for (Value field : batch.release)
        if (!live.erase(field))
          return false;
      return true;
    };
    for (auto &level : graph.levels)
      if (!replay(level, false))
        return scope->emitError("invalid input lifetime");
    if (!live.empty())
      return scope->emitError("unreleased input");
    for (auto &[id, guard] : graph.guardedGroups) {
      for (auto &level : guard.conservativeLevels)
        if (!replay(level, true))
          return scope->emitError("invalid strict input lifetime");
      if (!live.empty())
        return scope->emitError("unreleased strict input");
    }
    for (auto [id, task] : llvm::enumerate(graph.tasks)) {
      if (levelOf[id] == SIZE_MAX || strict[id] == SIZE_MAX ||
          levelOf[id] != levelOf[task.group] ||
          strict[id] != strict[task.group] ||
          llvm::any_of(task.deps,
                       [&](size_t d) { return levelOf[d] >= levelOf[id]; }) ||
          llvm::any_of(task.strictDeps,
                       [&](size_t d) { return strict[d] >= strict[id]; }))
        return task.op->emitOpError(
            "unsatisfied dependency or split completion");
      if (task.isGPU() && print)
        printDevice(task, id, *plan.device(task.op), llvm::errs());
      for (Value v : entries.find(task.op)->second) {
        bool found = false;
        for (auto *p = task.op; p && p != scope; p = p->getParentOp()) {
          if (llvm::is_contained(plan.snapshotsAt(p), v)) {
            auto *binding = plan.inputsFor(task.op);
            if (!binding || !llvm::is_contained(binding->copies, v) ||
                (p != task.op && !inventory.loopInvariant(v, p, graph.guards)))
              return task.op->emitOpError("invalid input snapshot binding");
            found = true;
          }
          found |= llvm::is_contained(plan.initialPublications(p), v);
        }
        if (!found && !suppliedByLoop(task, v))
          return task.op->emitOpError("missing input snapshot");
      }
      for (auto [i, out] : llvm::enumerate(task.writes)) {
        auto &action = plan.lookup(task, i);
        auto &r = regions.find(task.op)->second[i];
        auto need =
            inventory.demand(task.op, r.reduction() ? r.logical : out, graph,
                             &entries, &plan, print && action.local());
        if (action.windowReader && task.group == id) {
          auto reader = graph.position.find(action.windowReader);
          if (reader == graph.position.end() || !action.local() ||
              levelOf[id] >= levelOf[reader->second] ||
              !verifyWindow(graph, inventory, task, i, action.windowReader,
                            plan.inputHalos(action.windowReader)))
            return task.op->emitOpError()
                   << "invalid input faces for output " << i;
        }
        if ((task.floors[i] == OutputDelivery::EveryNode &&
             (!action.publishes() || action.exitLoop)) ||
            (need.serialReader && !action.publishes()) ||
            (!action.exitLoop && !action.reduction && !action.windowReader &&
             action.delivery < need.readers) ||
            (need.rootReader && action.local()) ||
            r.reduction() != bool(action.reduction))
          return task.op->emitOpError() << "uncovered demand for output " << i;
        if (action.exactViews && task.group == id) {
          if (failed(verifyRegionExchange(task.op->getLoc(),
                                          contributions(task, i, false),
                                          nodes(), action.transfers)) ||
              (action.broadcastOnAlias &&
               failed(verifyRegionExchange(task.op->getLoc(),
                                           contributions(task, i, true),
                                           nodes(), action.strictTransfers))))
            return failure();
        }
      }
    }
    DenseMap<std::pair<Operation *, Value>, Operation *> placements;
    for (const auto &task : graph.tasks)
      for (unsigned i = 0; i < task.writes.size(); ++i) {
        const auto &entry = plan.lookup(task, i);
        auto *loop = task.op->getParentOp();
        if (!entry.materializeAt &&
            plan.residency.contains(loop, task.actualBuffer[i])) {
          auto key = std::make_pair(loop, task.actualBuffer[i]);
          auto [it, inserted] = placements.try_emplace(key, entry.exitLoop);
          if (!inserted && it->second != entry.exitLoop)
            return task.op->emitError("inconsistent field transfer placement");
        }
        if (entry.exitLoop &&
            (task.op->getParentOp() != entry.exitLoop ||
             !plan.residency.contains(entry.exitLoop, task.actualBuffer[i]) ||
             !entry.refreshReason.empty() ||
             graph.guardedGroups.contains(task.emissionGroup)))
          return task.op->emitError("unverified loop exit transfer");
        if (!entry.local())
          continue;
        if (entry.broadcastOnAlias || !entry.refreshReason.empty())
          return task.op->emitError("cannot publish an unassembled output");
        if (!entry.materializeAt) {
          Value base = baseOf(task.actualBuffer[i]);
          Operation *bound = isLoopLocalPrivate(task.op, base, scope)
                                 ? base.getDefiningOp()->getParentOp()
                                 : scope;
          if (isPrivateAllocation(base, bound))
            continue;
          return task.op->emitError(
              "retained output has no materialization obligation");
        }
        if (task.floors[i] != OutputDelivery::Local ||
            (inventory.ownerSuccessor(task, i, graph) != entry.materializeAt &&
             inventory.replacement(graph.shards(task).back().op,
                                   baseOf(task.actualBuffer[i])) !=
                 entry.materializeAt))
          return task.op->emitError(
              "retained output has no complete replacement");
      }
    return success();
  }

  VerifiedSchedule finish() { return std::move(plan); }
};

FailureOr<VerifiedSchedule>
VerifiedSchedule::build(const DependencyGraph &graph, Operation *scope,
                        ScheduleObservations &inventory,
                        const ShardRegions &regions,
                        const ShardAccesses &accesses, bool print) {
  Builder builder(graph, scope, print);
  if (failed(builder.build(inventory, regions, accesses)))
    return failure();

  return builder.finish();
}
} // namespace mlir::dhir

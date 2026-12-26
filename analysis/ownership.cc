#include "analysis/ownershipPlan.h"
#include "analysis/accessProof.h"
#include "analysis/bodyWrites.h"
#include "includes/clusterConfig.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"
#include "analysis/scheduleObservations.h"
#include "analysis/bufferDemand.h"
#include "analysis/scheduleAlias.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"

namespace mlir::dhir {
namespace {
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
    if (group.size() < 2 || &leader != &group.front())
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

// Indexed on one verified schedule revision. The conservative ownership
// decision and the backward demand analysis consume the same observations.
class ShardOwnership {
  const ShardRegions &regions;
  const DependencyGraph &graph;
  DenseMap<Operation *, const TaskOpInfo *> tasks;
  DenseMap<Value, SmallVector<std::pair<const TaskOpInfo *, Value>>> readers;

public:
  ShardOwnership(const DependencyGraph &graph, const ShardRegions &regions,
                 const ScheduleObservations &inventory);
  const TaskOpInfo *taskFor(Operation *op) const { return tasks.lookup(op); }
  bool covers(const TaskOpInfo &producer, unsigned index,
              const TaskOpInfo &consumer, Value view) const;
  void decide(const TaskOpInfo &producer, unsigned index, bool undistributed,
              OutputTransfer &decision) const;
};

// Task identities are unique per verified group and logical placement.
// Writes count as reads until a full overwrite has been proved. Otherwise
// conditional updates and RMWs can transport stale cells from a new owner.
ShardOwnership::ShardOwnership(const DependencyGraph &graph,
                               const ShardRegions &regions,
                               const ScheduleObservations &inventory)
    : regions(regions), graph(graph) {
  for (const auto &task : graph.tasks)
    tasks[task.op] = &task;
  for (const auto &use : inventory.all())
    if (auto *task = taskFor(use.op))
      readers[use.base].push_back({task, use.view});
}

// A whole logical operand may itself be a subview. Only the owner's interval
// within it can establish containment. For a physical output slice we can also
// prove a consumer's narrower region directly.
bool ShardOwnership::covers(const TaskOpInfo &producer, unsigned index,
                            const TaskOpInfo &consumer, Value view) const {
  auto *owner = graph.owner(producer, cast<TaskOp>(consumer.op).getTarget());
  if (!owner)
    return false;
  const auto &outputs = regions.find(owner->op)->second;
  if (index >= outputs.size() || outputs[index].axis < 0)
    return false;
  return shardOwnsView(outputs[index], view);
}

void ShardOwnership::decide(const TaskOpInfo &producer, unsigned writeIndex,
                            bool undistributed,
                            OutputTransfer &decision) const {
  auto *producerOp = producer.op;
  Value base = uniqueBufferBase(producer.actualBuffer[writeIndex]);
  if (!base) {
    decision.reason = "unknown output storage";
    return;
  }

  // A member of the producing group can observe the previous iteration.
  // Without a stationary ownership certificate, even identical SSA slices
  // need not designate the same cells on a backedge.
  if (nearestEnclosingSerialLoop(producerOp)) {
    decision.reason = "loop-carried version requires checked residency";
    return;
  }
  bool anySameOwner = false, anyCrossOwner = false;
  // Alias hazards between distinct bases are accounted for in planShards
  // (strict schedule refreshes or a checked guard). Unknown bases still count.
  for (Value key : {base, Value()}) {
    auto uses = readers.find(key);
    if (uses == readers.end())
      continue;
    for (auto [consumer, view] : uses->second) {
      if (producer.repId == consumer->repId ||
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
    decision.reason =
        undistributed ? "read by undistributed code; materialize on all ranks"
                      : "read whole / cross-owner by a later task; materialize "
                        "on all ranks";
    return;
  }

  decision.delivery = OutputDelivery::NodeZero;
  decision.reason =
      anySameOwner
          ? "same-owner shard read outside a serial loop; assemble on root"
          : "no later reader (terminal/observable output); assemble on root";
}

} // namespace

class OwnershipTransferPlan::Builder {
  const DependencyGraph &graph;
  Operation *scope;
  OwnershipTransferPlan plan;
  EntryInputs entries;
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

  // A later gather can discharge this obligation only if it covers every
  // previous owner on that same device. The graph established corresponding
  // logical outputs and partition axes for every member of each group.
  bool matchingWriter(const ShardOwnership &ownership,
                      const TaskOpInfo &producer, unsigned index,
                      const TaskOpInfo &later, unsigned write) const {
    auto members = graph.shards(producer);
    return members.size() == graph.shards(later).size() &&
           baseOf(later.actualBuffer[write]) ==
               baseOf(producer.actualBuffer[index]) &&
           partitionDim(later, write) == partitionDim(producer, index) &&
           !plan.lookup(later, write).local() &&
           llvm::all_of(members, [&](const TaskOpInfo &owner) {
             return ownership.covers(later, write, owner, owner.writes[index]);
           });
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
              plan.outputs[task.repId][out].broadcastOnAlias = true;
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
    ShardOwnership ownership(graph, regions, inventory);
    AliasAnalysis aliases(scope);
    aliases.addAnalysisImplementation(ScheduleAllocationAliasAnalysis(scope));
    if (failed(verifyShardIndependence(graph, regions, accesses, aliases)))
      return failure();
    for (const auto &task : graph.tasks) {
      auto needed = inventory.entryInputs(task, graph.guards);
      if (failed(needed))
        return failure();
      entries.try_emplace(task.op, std::move(*needed));
    }
    if (failed(plan.residency.build(scope, graph, regions, accesses, inventory,
                                    entries, print)))
      return failure();
    // An immediate whole-field broadcast would overwrite another owner's
    // still-dirty slab. Decide once per field, across all writers and groups,
    // while allowing independent fields in the same level to differ.
    struct FieldDemand {
      bool immediate = false, afterLoop = false, rootReader = false;
      SmallVector<std::pair<int64_t, unsigned>> outputs;
    };
    DenseMap<std::pair<Operation *, Value>, FieldDemand> fields;
    for (const auto &task : graph.tasks) {
      auto members = graph.shards(task);
      if (&members.front() != &task)
        continue;
      auto &list = plan.outputs[task.repId];
      for (unsigned i = 0; i < task.writes.size(); ++i) {
        auto &entry = list.emplace_back();
        for (auto *parent = task.op->getParentOp(); parent && parent != scope;
             parent = parent->getParentOp())
          if (graph.guards.contains(parent) &&
              parent->getRegion(0).isAncestor(task.op->getParentRegion()))
            ++entry.guardDepth;
        if (regions.find(task.op)->second[i].axis < 0) {
          auto completion =
              planReductionCompletion(graph, task, i, accesses, aliases);
          if (failed(completion))
            return failure();
          entry.reduction = std::move(*completion);
        }
        // A private partial has no partition axis. Classify reads of its
        // logical combine destination, which is a whole-buffer result.
        auto demand = inventory.demand(task.op, task.actualBuffer[i], graph);
        ownership.decide(task, i, demand.serialReader || demand.laterStage,
                         entry);
        Value base = baseOf(task.actualBuffer[i]);
        if (demand.serialReader)
          entry.reason = demand.serialReader->getName().getStringRef().str();
        bool explicitBroadcast = false;
        for (const auto &member : members) {
          if (demand.unresolvedAlias && !graph.guardedGroups.contains(task.emissionGroup))
            entry.refreshReason = "task-alias";
          explicitBroadcast |= requestedDelivery(cast<TaskOp>(member.op), i) ==
                               OutputDelivery::EveryNode;
        }
        // Top-level column splits replace loops whose complete results
        // were visible on every rank. Keep that contract per external field,
        // independently of row outputs and loop-carried residency.
        if (partitionDim(task, i) > 0 && isa_and_nonnull<BlockArgument>(base) &&
            !nearestEnclosingSerialLoop(task.op))
          entry.refreshReason = "column-output";
        if (demand.laterStage)
          entry.refreshReason = "stage-boundary";
        if (explicitBroadcast)
          entry.refreshReason = "explicit-broadcast";
        if (!entry.refreshReason.empty())
          entry.delivery = OutputDelivery::EveryNode;
        auto *loop = nearestEnclosingSerialLoop(task.op);
        if (!loop)
          continue;
        if (demand.unresolvedAlias)
          return task.op->emitOpError()
                 << "cannot establish loop-carried visibility of output " << i
                 << " across possibly aliased descriptors";
        if (!plan.residency.contains(loop, base))
          continue;
        auto &field = fields[{loop, base}];
        field.outputs.emplace_back(task.repId, i);
        field.immediate |=
            demand.serialConflictInLoop || !entry.refreshReason.empty();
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
    auto observations = inventory.all();
    if (observations.size() > 4096) {
      planAllgathers(regions, accesses, aliases);
      return verify();
    }
    DemandEvents events;
    for (auto [id, use] : llvm::enumerate(observations))
      events[use.op].push_back(id);
    // A whole-field broadcast consumes the assembled root version and
    // replaces even untouched cells on each peer. It is an observation in
    // its own right, including in the conservative schedule. Index it at
    // completion so the anchor's body is checked separately from its send.
    struct Publication {
      Operation *end;
      Value base;
      const OutputTransfer *transfer;
    };
    SmallVector<Publication> publications;
    for (const auto &task : graph.tasks) {
      if (&graph.shards(task).back() != &task)
        continue;
      for (auto [i, value] : llvm::enumerate(task.actualBuffer)) {
        const auto &entry = plan.lookup(task, i);
        if (entry.publishes(/*conservative=*/true)) {
          events[task.op].push_back(observations.size() + publications.size());
          publications.push_back({task.op, baseOf(value), &entry});
        }
      }
    }
    DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
    SymbolTableCollection symbols;
    solver.load<dataflow::DeadCodeAnalysis>();
    solver.load<dataflow::SparseConstantPropagation>();
    solver.load<BufferDemandAnalysis>(symbols, events, scope);
    if (failed(solver.initializeAndRun(scope)))
      return failure();

    DominanceInfo dominance(scope);
    // Visit complete groups backwards. Every prospective anchor has a final
    // transfer decision before an earlier writer can depend on its gather.
    for (const auto &task : llvm::reverse(graph.tasks)) {
      auto members = graph.shards(task);
      if (&members.front() != &task || !ordinary(task))
        continue;
      bool topLevel = outsideLoops(task.op, scope);
      Operation *end = members.back().op;
      auto *state = solver.lookupState<BufferDemandState>(
          solver.getProgramPointAfter(end));
      if (!state || !state->ready)
        continue;
      for (unsigned index = 0; index < task.writes.size(); ++index) {
        auto &entry = plan.outputs[task.repId][index];
        if (!entry.refreshReason.empty() || entry.broadcastOnAlias ||
            entry.exitLoop)
          continue;
        Value base = baseOf(task.actualBuffer[index]);
        if (!base || llvm::any_of(members, [&](const auto &member) {
              return baseOf(member.writes[index]) != base;
            }))
          continue;
        bool loopLocal = !topLevel && isLoopLocalPrivate(task.op, base, scope);
        if (!topLevel && !loopLocal)
          continue;
        Operation *bound =
            loopLocal ? base.getDefiningOp()->getParentOp() : scope;
        bool privateBuffer = isPrivateAllocation(base, bound), ordered = true;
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
            if (id >= observations.size()) {
              const auto &pub = publications[id - observations.size()];
              if (!pub.transfer->local() && pub.end != anchor &&
                  !(anchor && dominance.properlyDominates(anchor, pub.end)) &&
                  !disjointStorage(aliases, base, pub.base).isProven())
                return false;
              continue;
            }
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
            if (&graph.shards(later).front() != &later || !ordinary(later) ||
                later.op->getParentOp() != scope ||
                !end->isBeforeInBlock(later.op))
              continue;
            for (unsigned j = 0;
                 j < later.actualBuffer.size() && j < later.writes.size();
                 ++j) {
              if (!matchingWriter(ownership, task, index, later, j))
                continue;
              auto *candidate = graph.shards(later).back().op;
              if (localUntil(candidate) &&
                  (!anchor || anchor->isBeforeInBlock(candidate)))
                anchor = candidate;
            }
          }
        }
        if (privateBuffer ? !localUntil(nullptr) : !anchor)
          continue;
        entry.delivery = OutputDelivery::Local;
        entry.materializeAt = anchor;
        entry.reason = privateBuffer
                           ? "dataflow: private version used only by its owners"
                           : "dataflow: retain version until a later matching "
                             "writer materializes it";
      }
    }
    planAllgathers(regions, accesses, aliases);
    return verify();
  }

  // Resolve the remaining entry obligations after exit placement and
  // elision are final. A root snapshot would overwrite a retained owner's
  // newer bytes, including when its consumer runs inside another loop.
  void planSnapshots(ScheduleObservations &inventory) {
    DenseMap<Value, SmallVector<std::pair<const TaskOpInfo *, unsigned>>>
        writers;
    for (const auto &task : graph.tasks)
      if (&graph.shards(task).back() == &task)
        for (auto [i, field] : llvm::enumerate(task.actualBuffer))
          writers[field].emplace_back(&task, i);

    auto supplied = [&](const TaskOpInfo &task, Value field) {
      for (auto *p = task.op->getParentOp(); p && p != scope;
           p = p->getParentOp())
        if (llvm::is_contained(plan.initialPublications(p), field))
          return true;
      auto found = writers.find(field);
      if (found == writers.end())
        return false;
      for (auto [producer, slot] : found->second) {
        const auto &transfer = plan.lookup(*producer, slot);
        if (transfer.exitLoop && transfer.exitLoop->isAncestor(task.op))
          return true;
        if (transfer.local() &&
            producer->op->getBlock() == task.op->getBlock() &&
            producer->op->isBeforeInBlock(task.op))
          return true;
      }
      return false;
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
      for (auto [task, i] : outputs) {
        auto &entry = plan.outputs.find(task->repId)->second[i];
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
        if (first.axis != 0 || !type.getLayout().isIdentity() ||
            type.getRank() < 1 || type.getRank() > 3)
          continue;
        bool complete = getConstantIntValue(first.start) == 0 &&
                        matchesDimension(last.end, buffer, 0);
        if (!complete &&
            (cast<TaskOp>(task->op).getRangeOperands().empty() ||
             !plan.residency.hasSeededWriter(task->op->getParentOp(), buffer)))
          continue;
        // Avoid changing the order of overlapping publications in a level.
        if (llvm::any_of(outputs, [&](const auto &other) {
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

  LogicalResult verify() const {
    DenseMap<std::pair<Operation *, Value>, Operation *> placements;
    for (const auto &task : graph.tasks)
      for (unsigned i = 0; i < task.writes.size(); ++i) {
        const auto &entry = plan.lookup(task, i);
        auto *loop = task.op->getParentOp();
        if (plan.residency.contains(loop, task.actualBuffer[i])) {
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
        // A materialization must move forward to an actual gather.
        bool found = false;
        for (const auto &later : graph.tasks) {
          if (later.op != entry.materializeAt ||
              later.op->getBlock() != task.op->getBlock() ||
              !task.op->isBeforeInBlock(later.op))
            continue;
          for (unsigned j = 0;
               j < later.actualBuffer.size() && j < later.writes.size(); ++j)
            if (baseOf(later.actualBuffer[j]) == baseOf(task.actualBuffer[i])) {
              const auto &next = plan.lookup(later, j);
              found |= !next.local();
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
  builder.planSnapshots(inventory);
  return builder.finish();
}
} // namespace mlir::dhir

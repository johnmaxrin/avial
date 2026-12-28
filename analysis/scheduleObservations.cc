#include "analysis/scheduleObservations.h"
#include "analysis/placementDemand.h"
#include "analysis/ownershipPlan.h"
#include "analysis/collectiveControl.h"
#include "analysis/accessDependence.h"

#include "analysis/scheduleAlias.h"
#include "analysis/bodyWrites.h"
#include "analysis/shardRegion.h"
#include "analysis/window.h"
#include "includes/clusterConfig.h"
#include "analysis/scheduleControl.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::dhir {
namespace {
// A task without a device spec, or whose spec has no GPUs, runs on the CPU.
static TargetType getTargetTypeFromAttr(mlir::Attribute attr) {
  auto spec = mlir::dyn_cast_or_null<mlir::TargetDeviceSpecAttr>(attr);
  return spec && deviceHasGpus(spec) ? TargetType::GPU : TargetType::CPU;
}

static TaskOpInfo makeTaskInfo(dhir::TaskOp task) {
  TaskOpInfo info;
  info.target = getTargetTypeFromAttr(task->getAttr("target"));
  info.op = task.getOperation();
  auto repIdAttr = task->getAttrOfType<mlir::IntegerAttr>("repId");
  info.repId = repIdAttr ? repIdAttr.getInt() : -1;
  for (auto in : task.getInputs())
    info.reads.push_back(in);
  for (auto out : task.getOutputs())
    info.writes.push_back(out);

  info.actualBuffer.append(task.getActualBuffer().begin(),
                           task.getActualBuffer().end());
  info.shardGroup = getSignlessIntValue(task->getAttr("shardGroup"));
  if (auto indices = task->getAttrOfType<DenseI64ArrayAttr>("partialReduce"))
    for (auto index : indices.asArrayRef())
      info.reduceTargets.push_back(info.actualBuffer[index]);
  llvm::SetVector<mlir::Value> captured;
  mlir::getUsedValuesDefinedAbove(task->getRegion(0), captured);
  llvm::append_range(info.captures, captured);
  for (mlir::Value value : captured)
    if (mlir::isa<mlir::BaseMemRefType>(value.getType()) &&
        !llvm::is_contained(info.reads, value) &&
        !llvm::is_contained(info.writes, value))
      info.capturedReads.push_back(value);
  for (mlir::Value value : collectBodyWrites(task->getRegion(0)))
    if (!llvm::is_contained(info.writes, value))
      info.capturedWrites.push_back(value);
  collectTaskReads(task, info);
  return info;
}

// Use the same storage proof at selection and on the saved schedule. Only
// contained views can inherit disjointness of their source descriptors.
SmallVector<Value> readBases(Value view) {
  SmallVector<Value> bases;
  if (!view || !isa<BaseMemRefType>(view.getType()) ||
      !collectUnderlyingMemRefs(view, bases, nullptr, nullptr,
                                ViewTraversal::Contained))
    return {};
  return bases;
}
} // namespace

bool hasUnresolvedRead(Operation *op) {
  auto effects = getEffectsRecursively(op);
  return !effects || llvm::any_of(*effects, [](const auto &effect) {
    return isa<MemoryEffects::Read>(effect.getEffect()) &&
           readBases(effect.getValue()).empty();
  });
}

bool preservesCopyAxis(memref::CopyOp copy, int64_t axis) {
  auto src = dyn_cast<MemRefType>(copy.getSource().getType());
  auto dst = dyn_cast<MemRefType>(copy.getTarget().getType());
  if (!src || !dst || axis < 0 || axis >= src.getRank() ||
      src.getShape() != dst.getShape() || !supportsSlabExchange(copy, src))
    return false;
  auto sub = copy.getTarget().getDefiningOp<memref::SubViewOp>();
  if (!sub)
    return supportsSlabExchange(copy, dst);
  auto parent = sub.getSourceType();
  if (parent.getRank() != dst.getRank() ||
      !supportsSlabExchange(copy, parent) ||
      parent.getDimSize(axis) != src.getDimSize(axis))
    return false;
  // Strided interiors (e.g. inserted zeros) still preserve ownership
  // when the partition coordinate is unchanged. Check bounds without
  // multiplying strides by possibly large extents.
  if (sub.getStaticOffsets()[axis] || sub.getStaticStrides()[axis] != 1 ||
      !getStaticViewLayout(copy.getTarget()))
    return false;
  for (auto [offset, size, stride, extent] :
       llvm::zip_equal(sub.getStaticOffsets(), sub.getStaticSizes(),
                       sub.getStaticStrides(), parent.getShape()))
    if (stride <= 0 || offset < 0 || offset >= extent || size <= 0 ||
        size - 1 > (extent - 1 - offset) / stride)
      return false;
  return true;
}

// A dense reshape may regroup trailing dimensions without changing the
// origin or width of any row. A different leading dimension is not enough.
bool sameCopyAxis(Value base, Value view, int64_t axis) {
  if (view == base)
    return true;
  auto a = getStaticViewLayout(base), b = getStaticViewLayout(view);
  return axis == 0 && a && b && !a->shape.empty() && !b->shape.empty() &&
         a->base == base && b->base == base && a->offset == b->offset &&
         a->shape.front() == b->shape.front() &&
         a->strides.front() == b->strides.front() &&
         cast<MemRefType>(view.getType()).getLayout().isIdentity();
}

static SmallVector<memref::CopyOp, 2> assemblyAt(memref::CopyOp copy,
                                                 Value base) {
  auto last = copy;
  while (true) {
    Operation *next = last->getNextNode();
    while (next && isMemoryEffectFree(next))
      next = next->getNextNode();
    auto part = dyn_cast_or_null<memref::CopyOp>(next);
    if (!part || uniqueBufferBase(part.getTarget()) != base)
      break;
    last = part;
  }
  auto parts = coveringCopies(last, base);
  if (parts.size() < 2 || !llvm::is_contained(parts, copy))
    return {};
  for (auto part : parts) {
    auto src = uniqueBufferBase(part.getSource());
    if (!src || src == base || !part.getTarget().hasOneUse())
      return {};
  }
  return parts;
}

// Padding can be initialized before a copy into a subview. Check every use
// of the allocation, including views formed earlier. Later writes might
// publish inherited bytes. An escaping or indirect use keeps the copy on
// all nodes, as does a copy in a loop or conditional region.
bool hasPrivateCopyReaders(memref::CopyOp copy, Operation *scope,
                           function_ref<bool(Operation *, Value)> readOnly,
                           CopyPath *projection) {
  auto *parent = copy->getParentOp();
  if (parent != scope &&
      !(isa<DisjointOp>(parent) && parent->getParentOp() == scope))
    return false;
  Value src = copy.getSource(), dst = copy.getTarget();
  auto interior = dst.getDefiningOp<memref::SubViewOp>();
  Value base = interior ? interior.getSource() : dst;
  Value source = projection ? uniqueBufferBase(src) : src;
  if (source == base || (interior && !dst.hasOneUse()) ||
      !isPrivateAllocation(base, scope) ||
      !isPrivateAllocation(source, scope) || !isSameOrSafeViewOf(src, source))
    return false;
  if (projection && interior) {
    projection->assembly = assemblyAt(copy, base);
    // A constant SSA offset can establish coverage without proving the
    // static disjointness required to keep a partial copy local.
    for (auto part : projection->assembly)
      if (part != copy && !disjointStaticSubviews(dst, part.getTarget()))
        return false;
  }
  bool consumed = false;
  SmallVector<Value> views{base};
  while (!views.empty()) {
    Value view = views.pop_back_val();
    for (Operation *user : view.getUsers()) {
      if (user == copy || user == interior)
        continue;
      auto *at = copy->getBlock()->findAncestorOpInBlock(*user);
      if (!at)
        return false;
      if (isa<memref::DeallocOp>(user)) {
        if (at->isBeforeInBlock(copy))
          return false;
        continue;
      }
      // Task formation introduces a separate binding for each reader.
      // Follow views even when they were formed before the copy.
      if (projection && at == user && isContainedView(user)) {
        if (llvm::any_of(projection->assembly, [&](memref::CopyOp part) {
              return user == part.getTarget().getDefiningOp();
            }))
          continue;
        views.push_back(user->getResult(0));
        continue;
      }
      // An assembled field can itself be staged. Require the second copy
      // to be a direct read of the completed field. Its own readers and
      // padding are checked separately, with the same owner cuts.
      if (projection && !projection->assembly.empty() && view == base &&
          at == user && isa<memref::CopyOp>(user) &&
          cast<memref::CopyOp>(user).getSource() == base &&
          projection->assembly.front()->isBeforeInBlock(user)) {
        if (projection->forward)
          return false;
        projection->forward = cast<memref::CopyOp>(user);
        consumed = true;
        continue;
      }
      if (at->isBeforeInBlock(copy) && !at->getNumResults())
        continue;
      if (!readOnly(at, view))
        return false;
      consumed = true;
    }
  }
  return consumed;
}

bool hasEntryCopyReaders(memref::CopyOp copy, Operation *scope,
                         function_ref<bool(Operation *, Value)> readOnly) {
  auto arg = dyn_cast<BlockArgument>(copy.getSource());
  auto *parent = copy->getParentOp();
  if (!arg || arg.getOwner() != &scope->getRegion(0).front() ||
      (parent != scope &&
       !(isa<DisjointOp>(parent) && parent->getParentOp() == scope)) ||
      hasCurrentEntryPromise(arg, copy))
    return false;
  auto type = dyn_cast<MemRefType>(arg.getType());
  if (!type || type.getMemorySpace() ||
      !supportsSlabExchange(
          copy, MemRefType::get(type.getShape(), type.getElementType())))
    return false;

  // Follow the copied version, never the original entry descriptor. A
  // later serial observer must keep its local contents, so only another
  // private staging copy or a task reader may consume this version.
  bool consumed = false;
  SmallVector<memref::CopyOp> pending{copy};
  DenseSet<Value> seen;
  while (!pending.empty()) {
    auto part = pending.pop_back_val();
    Value base = uniqueBufferBase(part.getTarget());
    if (!base || !seen.insert(base).second ||
        !isPrivateAllocation(base, scope) ||
        !isSameOrSafeViewOf(part.getTarget(), base) ||
        !hasUniformDistributionDomain(part))
      return false;
    SmallVector<Value> views{base};
    while (!views.empty()) {
      Value view = views.pop_back_val();
      for (Operation *user : view.getUsers()) {
        if (user == part ||
            isa<memref::DeallocOp, memref::DimOp, memref::RankOp>(user))
          continue;
        auto *at = part->getBlock()->findAncestorOpInBlock(*user);
        if (!at)
          return false;
        // Slicing can introduce new views between placement and import.
        // Earlier views may also have users after this copy.
        if (at == user && isContainedView(user)) {
          views.push_back(user->getResult(0));
          continue;
        }
        if (at->isBeforeInBlock(part) &&
            (!at->getNumResults() || isa<TaskOp>(at)))
          continue;
        if (auto next = dyn_cast<memref::CopyOp>(user);
            next && at == user && next.getSource() == view) {
          pending.push_back(next);
          continue;
        }
        if (!readOnly(at, view))
          return false;
        consumed = true;
      }
    }
  }
  return consumed;
}

void ScheduleObservations::add(Operation *op, Value view,
                               BufferObservation::Kind kind) {
  if (view && !isa<BaseMemRefType>(view.getType()))
    view = {};
  auto record = [&](Value observed, Value base) {
    unsigned id = observations.size();
    observations.push_back({kind, op, observed, base});
    if (!base)
      unknown.push_back(id);
    else if (isFreshAllocation(base))
      byBase[base].push_back(id);
    else
      external.push_back(id);
  };
  if (kind != BufferObservation::Read && kind != BufferObservation::Task)
    return record(view, uniqueBufferBase(view));
  // A select or branch can observe any alternative. A failed trace must
  // still reach every possibly overlapping output through the unknown bucket.
  auto bases = readBases(view);
  if (bases.empty())
    return record(view, {});
  for (Value base : bases)
    record(bases.size() == 1 ? view : base, base);
}

LogicalResult ScheduleObservations::collectTask(TaskOp task) {
  if (failed(importTaskRegions(task, regions, accesses)))
    return failure();
  auto &info = tasks.try_emplace(task, makeTaskInfo(task)).first->second;
  auto devices = scope->getParentOfType<ModuleOp>()->getAttrOfType<ArrayAttr>(
      kTargetDevicesAttrName);
  auto node = llvm::find(devices, task.getTarget());
  if (node == devices.end())
    return task.emitError(
        "task target device not found in dhir.target_devices");
  info.node = node - devices.begin();
  if (devices.size() > 1 && !info.capturedWrites.empty())
    return task.emitError("task writes a buffer of type ")
           << info.capturedWrites.front().getType()
           << " that is not one of its outputs, so the other nodes would not "
              "receive it";
  info.actualBuffer.clear();
  for (auto [i, r] : llvm::enumerate(regions[task])) {
    info.actualBuffer.push_back(r.logical);
    info.floors.push_back(requestedDelivery(task, i));
  }
  if (info.touchesUnknownMemory)
    add(task, {}, BufferObservation::Task);
  llvm::SetVector<Value> views;
  views.insert(info.memoryReads.begin(), info.memoryReads.end());
  for (Value out : info.writes)
    if (!llvm::is_contained(info.fullyWritten, out))
      views.insert(out);
  for (Value view : views)
    add(task, view, BufferObservation::Task);
  return success();
}

ScheduleObservations::ScheduleObservations(
    ScheduleOp schedule, const DenseSet<Value> &unescapedGlobals)
    : scope(schedule), aliases(schedule), unescapedGlobals(unescapedGlobals) {
  // Sparse constant propagation may materialize constants. Finish this before
  // indexing any operation or recording SSA bindings for the schedule.
  if (schedule
          .walk([](TaskOp task) {
            return task->getParentOfType<scf::ForOp>() ? WalkResult::interrupt()
                                                       : WalkResult::advance();
          })
          .wasInterrupted())
    available.emplace(schedule);
  aliases.addAnalysisImplementation(
      ScheduleAllocationAliasAnalysis(schedule, &unescapedGlobals));
}
LogicalResult ScheduleObservations::import(ArrayRef<Operation *> roots,
                                           const ScalarDeliveryPlan &scalars) {
  auto visit = [&](Operation *op) {
    if (auto task = dyn_cast<TaskOp>(op)) {
      if (failed(collectTask(task)))
        return WalkResult::interrupt();
      return WalkResult::skip();
    }
    if (isa<dhir::YieldOp, AllDisjointOp>(op))
      return WalkResult::advance();
    if (auto observation = dyn_cast<ObserveOp>(op)) {
      for (Value buffer : observation.getBuffers())
        add(op, buffer, BufferObservation::Read);
      return WalkResult::skip();
    }
    if (scalars.rootLoads.contains(op)) {
      // Still a real demand at the snapshot point, including for the
      // backward elision analysis. Peers only receive the loaded scalar.
      add(op, getAccessOperands(op)->buffer, BufferObservation::RootRead);
      return WalkResult::skip();
    }
    if (op->hasTrait<OpTrait::ReturnLike>())
      for (Value v : op->getOperands())
        if (isa<BaseMemRefType>(v.getType()))
          add(op, v, BufferObservation::Escape);
    auto memory = dyn_cast<MemoryEffectOpInterface>(op);
    if (isa<CallOpInterface>(op) ||
        (!memory && !op->hasTrait<OpTrait::HasRecursiveMemoryEffects>())) {
      add(op, {}, BufferObservation::Opaque);
    } else if (memory) {
      SmallVector<MemoryEffects::EffectInstance> effects;
      memory.getEffects(effects);
      for (auto &effect : effects) {
        auto *kind = effect.getEffect();
        if (isa<MemoryEffects::Allocate>(kind))
          continue;
        add(op, effect.getValue(),
            isa<MemoryEffects::Read>(kind)    ? BufferObservation::Read
            : isa<MemoryEffects::Write>(kind) ? BufferObservation::Write
            : isa<MemoryEffects::Free>(kind)  ? BufferObservation::Release
                                              : BufferObservation::Opaque);
      }
    }
    return WalkResult::advance();
  };
  for (auto *op : roots)
    if (op->walk<WalkOrder::PreOrder>(visit).wasInterrupted())
      return failure();
  return success();
}

void ScheduleObservations::forPotentialUses(
    Value base, function_ref<void(const BufferObservation &)> inspect) const {
  if (!base) {
    for (const auto &use : observations)
      inspect(use);
  } else {
    auto visit = [&](ArrayRef<unsigned> ids) {
      for (unsigned id : ids)
        inspect(observations[id]);
    };
    visit(unknown);
    if (isFreshAllocation(base)) {
      auto found = byBase.find(base);
      if (found != byBase.end())
        visit(found->second);
    } else
      visit(external);
  }
}

// Only the completion of a rectangular write can end a reaching version.
// Use the last owner as the deadline so reads in the replacing computation
// itself still see the old version. No write in a conditional arm qualifies
// as an unconditional replacement in its enclosing block.
void ScheduleObservations::indexReplacements(const DependencyGraph &graph) {
  for (const auto &use : observations)
    if (use.kind == BufferObservation::Write && use.base &&
        use.view == use.base)
      if (Operation *domain = fullStoreDomain(use.op))
        replacements[use.base].push_back(domain);
  for (const auto &leader : graph.tasks) {
    auto group = graph.shards(leader);
    if (&leader != &group.front())
      continue;
    for (auto [i, base] : llvm::enumerate(leader.actualBuffer)) {
      auto &first = regions.find(leader.op)->second[i];
      if (first.reduction() || uniqueBufferBase(base) != base)
        continue;
      OpFoldResult end;
      bool complete = true;
      for (const auto &member : group) {
        auto &r = regions.find(member.op)->second[i];
        if (r.logical != base || r.axis != first.axis ||
            !llvm::is_contained(member.fullyWritten, r.written) ||
            (r.whole() ? group.size() != 1
                       : (end ? !equalIndexExpressions(end, r.start).isProven()
                              : getConstantIntValue(r.start) != 0))) {
          complete = false;
          break;
        }
        end = r.end;
      }
      if (complete &&
          (first.whole() || matchesDimension(end, base, first.axis)))
        replacements[base].push_back(group.back().op);
    }
  }
}

Operation *ScheduleObservations::replacement(Operation *producer,
                                             Value base) const {
  auto it = replacements.find(base);
  if (it == replacements.end())
    return nullptr;
  // A fill following a loop discharges the exit even for zero trips. Never
  // move a replacement inside a nested control region up to its parent.
  for (Operation *at = producer; at; at = nearestEnclosingSerialLoop(at)) {
    Operation *next = nullptr;
    for (Operation *end : it->second)
      if (end->getBlock() == at->getBlock() && at->isBeforeInBlock(end) &&
          (!next || end->isBeforeInBlock(next)))
        next = end;
    if (next)
      return next;
  }
  return nullptr;
}

Operation *
ScheduleObservations::ownerSuccessor(const TaskOpInfo &producer, unsigned slot,
                                     const DependencyGraph &graph) const {
  auto group = graph.shards(producer);
  size_t next = producer.group + group.size();
  if (next >= graph.tasks.size() || producer.op->getParentOp() != scope ||
      graph.guardedGroups.contains(producer.emissionGroup))
    return nullptr;
  const auto &later = graph.tasks[next];
  auto peers = graph.shards(later);
  // A run cannot span a serial effect or a control boundary. Require all
  // owners, even empty ones, to agree on the descriptor and both cuts.
  if (later.emissionGroup != producer.emissionGroup ||
      group.size() != peers.size() ||
      later.op->getBlock() != producer.op->getBlock())
    return nullptr;
  Value base = producer.actualBuffer[slot];
  if (!base || uniqueBufferBase(base) != base)
    return nullptr;
  auto match = llvm::find(later.actualBuffer, base);
  if (match == later.actualBuffer.end())
    return nullptr;
  unsigned j = match - later.actualBuffer.begin();
  for (const auto &member : group) {
    auto *peer = graph.owner(later, cast<TaskOp>(member.op).getTarget());
    if (!peer)
      return nullptr;
    auto &a = regions.find(member.op)->second[slot];
    auto &b = regions.find(peer->op)->second[j];
    if (a.axis < 0 || a.axis != b.axis || a.logical != base ||
        b.logical != base ||
        !equalIndexExpressions(a.start, b.start).isProven() ||
        !equalIndexExpressions(a.end, b.end).isProven())
      return nullptr;
  }
  return peers.back().op;
}

OutputDemand ScheduleObservations::demand(Operation *producer, Value output,
                                          const DependencyGraph &graph,
                                          const EntryInputs *entries,
                                          const VerifiedSchedule *copies,
                                          bool traceLocal) {
  OutputDemand result;
  // Only a delivery to a different node can overwrite storage with a
  // different alias topology. Local conflicts still constrain motion.
  auto devices = scope->getParentOfType<ModuleOp>()->getAttrOfType<ArrayAttr>(
      kTargetDevicesAttrName);
  bool hasPeers = !devices || devices.size() != 1;
  auto bases = readBases(output);
  if (bases.empty())
    bases.push_back({});
  Value base;
  Operation *loop = nearestEnclosingSerialLoop(producer);
  const auto &writer = graph.tasks[graph.position.find(producer)->second];
  PlacedRegion owned{output, -1, {}, {}, writer.node};
  std::optional<unsigned> slot;
  for (auto [i, region] : llvm::enumerate(regions.find(producer)->second))
    if (region.written == output && region.axis >= 0) {
      slot = i;
      if (!region.sliced())
        owned = {region.logical, region.axis, region.start, region.end,
                 writer.node};
    }
  Operation *kill = nullptr;
  bool freshInLoop = false;
  auto inspect = [&](const BufferObservation &use) {
    if (kill) {
      Operation *at = kill->getBlock()->findAncestorOpInBlock(*use.op);
      if (at && kill->isBeforeInBlock(at))
        return;
      if (kill->getBlock() == producer->getBlock() &&
          (!at || at->isBeforeInBlock(producer)))
        return;
    }
    if (!use.view && base && isPrivateAllocation(base, scope) &&
        (use.kind == BufferObservation::Opaque ||
         use.kind == BufferObservation::Read))
      return;
    bool task = use.kind == BufferObservation::Task;
    if (task && !loop &&
        graph.tasks[graph.position.find(use.op)->second].group == writer.group)
      return;
    if (precedesVersion(producer, use.op) ||
        inMutuallyExclusiveRankAgreedBranch(producer, use.op, scope,
                                            graph.guards))
      return;
    if (disjointStorage(aliases, base, use.base).isProven() ||
        (base && use.base && base != use.base &&
         graph.guards.provesDisjoint(producer, output, use.view)))
      return;
    if (task && !writer.node &&
        !graph.tasks[graph.position.find(use.op)->second].node &&
        graph.shards(writer).size() == 1 && !writer.shardGroup)
      return;
    bool inside = loop && loop->isAncestor(use.op);
    if (!task && inside)
      result.serialConflictInLoop = true;
    // A release or serial store prevents motion, but demands no old bytes.
    if (use.kind == BufferObservation::Release ||
        use.kind == BufferObservation::Write)
      return;
    if (use.kind == BufferObservation::RootRead ||
        (copies && copies->copyOnRoot(use.op))) {
      result.rootReader = true;
      return;
    }
    // Project the read, never erase it. Every reaching writer (including
    // the source of inherited cells) must supply each copied slab. Competing
    // serial readers and explicit delivery floors remain separate demands.
    if (copies && use.kind == BufferObservation::Read && base == use.base)
      if (auto *copy = copies->ownerCopy(use.op)) {
        for (const auto &peer : graph.shards(graph.tasks[copy->group])) {
          // A reader's cuts describe the copy operands, not the reader's
          // output storage. Compare the actual source view with each
          // reaching writer, preserving remote demand for shifted subviews.
          auto &part = regions.find(peer.op)->second[copy->slot];
          auto required = delivery(
              owned, {use.view, part.axis, part.start, part.end, peer.node});
          if (required > result.readers) {
            result.witness = use.op;
            result.readers = required;
          }
        }
        return;
      }
    // A peer reading a distinct entry descriptor receives a private root
    // snapshot. Assemble the root before taking it. A send into that other
    // descriptor on every rank would clobber rank-local storage.
    if (task && base && use.base && base != use.base && !writer.shardGroup &&
        !loop && isa<BlockArgument>(base) && isa<BlockArgument>(use.base)) {
      result.rootReader = true;
      return;
    }
    // An unnamed effect observes the completed value on all ranks. A
    // concrete read of a second descriptor additionally needs alias proof.
    if (hasPeers && use.kind != BufferObservation::Escape && use.view &&
        use.kind != BufferObservation::Opaque && (!base || base != use.base)) {
      if (depGraphDebugEnabled())
        llvm::errs() << "[alias] unresolved output " << base << " read through "
                     << use.view << " at " << use.op->getLoc() << "\n";
      result.unresolvedAlias = true;
    }
    if (task) {
      const auto &reader = graph.tasks[graph.position.find(use.op)->second];
      // Even a same-node reader can need entry bytes outside its previous
      // owner's interval. A snapshot copies the entire logical descriptor
      // from root, so assemble any reaching updates before taking it.
      if (entries && base && use.base == base && reader.group != writer.group &&
          llvm::is_contained(entries->find(use.op)->second, base))
        result.rootReader = true;
      // Trace the endpoints of an inner-axis edge once on each local
      // owner during replay. Other owners check peer demand below.
      if (traceLocal && slot && !loop && base && base == use.base &&
          reader.node == writer.node && graph.shards(writer).size() > 1 &&
          (regions.find(producer)->second[*slot].axis > 0 ||
           llvm::any_of(regions.find(reader.op)->second,
                        [](const ShardRegion &r) { return r.axis > 0; })) &&
          containsStaticRegion(owned, {use.view})) {
        auto &r = regions.find(producer)->second[*slot];
        llvm::errs() << "[owner-read] group=" << writer.group
                     << " version=" << writer.repId << " out=" << *slot
                     << " node=" << writer.node << " axis=" << r.axis
                     << " owned=[" << getConstantIntValue(r.start).value_or(-1)
                     << "," << getConstantIntValue(r.end).value_or(-1)
                     << ") reader=" << reader.group
                     << " view=" << use.view.getType() << " from "
                     << producer->getLoc() << " to " << use.op->getLoc()
                     << "\n";
      }
      // Ordered, disjoint group intervals were checked at import. A view
      // proved inside the reader's owner cannot read another owner's cells.
      if (slot && !loop && base && base == use.base && use.view &&
          reader.node != writer.node) {
        auto *peer = graph.owner(writer, cast<TaskOp>(reader.op).getTarget());
        if (peer) {
          auto &part = regions.find(peer->op)->second[*slot];
          if (shardOwnsView(part, use.view) ||
              (part.axis >= 0 && matchesShardSlice(part, use.view)))
            return;
        }
      }
      auto required = delivery(owned, {use.view, -1, {}, {}, reader.node},
                               inside && !freshInLoop ? loop : nullptr);
      if (required > result.readers) {
        result.witness = use.op;
        result.readers = required;
      }
    }
    if (!task && use.kind != BufferObservation::Escape && !result.serialReader)
      result.serialReader = use.op;
    if (loop && !inside && use.kind != BufferObservation::Escape) {
      bool root =
          task && !graph.tasks[graph.position.find(use.op)->second].node;
      result.rootReader |= root;
      result.afterLoop |= !root;
    }
  };
  for (Value alternative : bases) {
    base = alternative;
    kill = slot ? ownerSuccessor(writer, *slot, graph) : nullptr;
    if (!kill)
      kill = replacement(graph.shards(writer).back().op, base);
    freshInLoop = loop && isFreshAllocation(base) &&
                  loop->isAncestor(base.getDefiningOp()) &&
                  isPrivateAllocation(base, loop);
    forPotentialUses(base, inspect);
  }
  return result;
}

bool ScheduleObservations::loopInvariant(Value base, Operation *loop,
                                         const ScheduleGuards &guards) {
  auto conflicts = [&](Value other) {
    return !other || !guards.provesSeparated(aliases, loop, base, other);
  };
  // A task that fully replaces its outputs may have no read observations.
  // Its writes still prevent hoisting a snapshot past the loop header.
  for (const auto &[op, info] : tasks) {
    if (!loop->isAncestor(op))
      continue;
    if (info.touchesUnknownMemory || llvm::any_of(info.writes, conflicts) ||
        llvm::any_of(info.actualBuffer, conflicts) ||
        llvm::any_of(info.capturedWrites, conflicts) ||
        llvm::any_of(info.reduceTargets, conflicts))
      return false;
  }
  for (const auto &use : observations) {
    if (loop->isAncestor(use.op) &&
        (use.kind == BufferObservation::Opaque ||
         ((use.kind == BufferObservation::Write ||
           use.kind == BufferObservation::Release) &&
          conflicts(use.view))))
      return false;
  }
  return true;
}

bool ScheduleObservations::replicatedEntry(TaskOp task, Value base,
                                           ArrayRef<Value> reads,
                                           const ScheduleGuards &guards) {
  auto arg = dyn_cast<BlockArgument>(base);
  if (!arg || arg.getOwner() != &scope.getBody().front() || reads.empty() ||
      !hasReplicatedEntryPromise(arg))
    return false;
  auto *loop = nearestEnclosingSerialLoop(task);
  auto conflicts = [&](Value other) {
    return !other || (!guards.provesSeparated(aliases, task, base, other) &&
                      !llvm::all_of(reads, [&](Value view) {
                        return disjointStaticSubviews(view, other, loop);
                      }));
  };
  auto reaches = [&](Operation *op) {
    return !precedesVersion(op, task) &&
           !inMutuallyExclusiveRankAgreedBranch(task, op, scope, guards);
  };
  // Fully overwriting tasks can have no read observations. Check every
  // writer, including this task when it can reach itself on a backedge.
  for (const auto &[op, writer] : tasks) {
    if ((op == task && !loop) || !reaches(op))
      continue;
    if (writer.touchesUnknownMemory || llvm::any_of(writer.writes, conflicts) ||
        llvm::any_of(writer.capturedWrites, conflicts) ||
        llvm::any_of(writer.reduceTargets, conflicts))
      return false;
  }
  for (const auto &use : observations)
    if ((use.kind == BufferObservation::Opaque ||
         ((use.kind == BufferObservation::Write ||
           use.kind == BufferObservation::Release) &&
          conflicts(use.view))) &&
        reaches(use.op))
      return false;
  return true;
}

FailureOr<SmallVector<Value>>
ScheduleObservations::entryInputs(const TaskOpInfo &info,
                                  const ScheduleGuards &guards) {
  auto task = cast<TaskOp>(info.op);
  auto devices = scope->getParentOfType<ModuleOp>()->getAttrOfType<ArrayAttr>(
      kTargetDevicesAttrName);
  if (task.getTarget() == devices[0])
    return SmallVector<Value>();
  llvm::MapVector<Value, SmallVector<Value>> inputs;
  bool untraced = false;
  auto observe = [&](Value view) {
    auto bases = readBases(view);
    if (bases.empty()) {
      // A reinterpretation can reach outside the packed source. Never
      // silently execute a peer read on its unsynchronized local descriptor.
      if (!collectUnderlyingMemRefs(view, bases) ||
          llvm::any_of(bases, [&](Value v) { return isa<BlockArgument>(v); }))
        untraced = true;
      return;
    }
    for (Value base : bases)
      if (auto arg = dyn_cast<BlockArgument>(base);
          arg && arg.getOwner() == &scope.getBody().front())
        inputs[arg].push_back(view);
  };
  for (Value read : info.entryReads)
    observe(read);
  // Transport observes the old bytes of any hole, including an untaken
  // store with no explicit load. A declared output alone is not a kill.
  for (auto [i, output] : llvm::enumerate(info.writes)) {
    if (llvm::is_contained(info.fullyWritten, output))
      continue;
    if (task.getOutputPartitionDimsAttr() &&
        cast<MemRefType>(output.getType()).getRank() == 1) {
      auto *region = &regions.find(task)->second[i];
      if (region->axis == 0 &&
          task.getBody()
              .walk([&](memref::StoreOp store) {
                auto *band = store->getParentOp();
                if (band->getParentOp() != task ||
                    resolveTaskOperand(task, store.getMemRef()) != output ||
                    (!isa<scf::ForOp>(band) &&
                     !(isa<scf::ParallelOp>(band) &&
                       cast<scf::ParallelOp>(band).getNumLoops() == 1)))
                  return WalkResult::advance();
                auto delta = getShardDisplacement(store, *region, output);
                return succeeded(delta) && *delta == 0 ? WalkResult::interrupt()
                                                       : WalkResult::advance();
              })
              .wasInterrupted())
        continue;
    }
    observe(output);
  }
  if (untraced)
    return task.emitOpError(
        "cannot trace peer access to contained entry storage");
  // Direct output delivery already accounts for every later observer
  // (including same-owner reads). Only a complete preceding assignment
  // can replace the entry value. Never infer coverage from an ID.
  auto supplied = [&](Value base, ArrayRef<Value> reads) {
    DenseMap<Value, int64_t> prefix;
    SmallVector<Value> written;
    for (Operation *p = task->getPrevNode(); p; p = p->getPrevNode()) {
      auto producer = dyn_cast<TaskOp>(p);
      if (!producer) {
        if (!isMemoryEffectFree(p) &&
            !isa<memref::LoadOp, affine::AffineLoadOp>(p))
          break;
        continue;
      }
      for (auto [i, out] : llvm::enumerate(producer.getOutputs())) {
        if (uniqueBufferBase(out) != base) {
          if (!guards.provesSeparated(aliases, task, out, base))
            return false;
          continue;
        }
        auto part = producer->getAttrOfType<BoolAttr>("partitioned");
        if (!producer.getOutputPartitionDimsAttr() && out == base && part &&
            !part.getValue())
          return true;
        // An absolute interval and a rebased view can describe the same
        // cells. Only its own peer may rely on the earlier local binding,
        // and every read (including transport holes) must be covered.
        const auto &region = regions.find(producer)->second[i];
        if (producer.getTarget() == task.getTarget() && region.axis >= 0 &&
            region.logical == base && llvm::all_of(reads, [&](Value view) {
              return shardOwnsView(region, view);
            }))
          return true;
        // An axis task may use a subview as its logical field and write
        // only an interval of that view. Only a verified rebased slice
        // represents the entire transferred operand in that case.
        if (out.getDefiningOp<memref::SubViewOp>() &&
            (region.whole() || region.sliced()) &&
            (!producer.getOutputPartitionDimsAttr() ||
             producer.getTarget() == task.getTarget()))
          written.push_back(out);
      }
    }
    if (written.empty())
      return false;
    if (llvm::all_of(reads, [&](Value view) {
          return llvm::any_of(written, [&](Value out) {
            return isSameOrSafeViewOf(view, out) ||
                   shardRegionContains(out, view).isProven();
          });
        }))
      return true;
    // A complete set of adjacent slabs can also supply a whole read.
    for (Value out : llvm::reverse(written)) {
      auto slab = getSlabRegion(out, 0);
      if (!slab)
        continue;
      auto count = getConstantIntValue(slab->extent);
      auto &end = prefix[slab->base];
      if (!count || *count < 0 || getConstantIntValue(slab->offset) != end ||
          llvm::AddOverflow(end, *count, end))
        continue;
      if (end == cast<MemRefType>(slab->base.getType()).getDimSize(0) &&
          llvm::all_of(reads, [&](Value view) {
            return isSameOrSafeViewOf(view, slab->base);
          }))
        return true;
    }
    return false;
  };
  SmallVector<Value> result;
  for (const auto &item : inputs)
    if (!replicatedEntry(task, item.first, item.second, guards) &&
        !supplied(item.first, item.second))
      result.push_back(item.first);
  return result;
}

} // namespace mlir::dhir

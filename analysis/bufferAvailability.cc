#include "analysis/bufferAvailability.h"

#include "analysis/accessProof.h"
#include "analysis/bodyWrites.h"
#include "analysis/bufferValidity.h"
#include "analysis/collectiveControl.h"
#include "analysis/depGraph.h"
#include "analysis/shardRegion.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace mlir::dhir {
bool hasReplicatedEntryPromise(BlockArgument arg) {
  if (!arg || !arg.getOwner()->isEntryBlock())
    return false;
  auto *scope = arg.getOwner()->getParentOp();
  Attribute promise;
  unsigned i = arg.getArgNumber();
  if (auto func = dyn_cast<func::FuncOp>(scope))
    promise = func.getArgAttr(i, "dhir.replicated");
  else if (auto schedule = dyn_cast<ScheduleOp>(scope)) {
    auto input = cast<DictionaryAttr>(schedule.getInputs()[i]);
    if (auto attrs = dyn_cast_or_null<DictionaryAttr>(input.get("attrs")))
      promise = attrs.get("dhir.replicated");
  }
  return isa_and_nonnull<UnitAttr>(promise);
}

bool hasCurrentEntryPromise(BlockArgument arg, Operation *read) {
  if (!hasReplicatedEntryPromise(arg))
    return false;
  // Task formation may wrap the same entry sequence in a disjointness
  // guard. Check both the prefix before the guard and the selected arm.
  if (arg.getOwner() != read->getBlock()) {
    auto guard = dyn_cast<DisjointOp>(read->getParentOp());
    if (!guard || read->getParentRegion() != &guard.getDistributed() ||
        !hasCurrentEntryPromise(arg, guard))
      return false;
  }
  for (auto *op = read->getPrevNode(); op; op = op->getPrevNode()) {
    if (isMemoryEffectFree(op))
      continue;
    // In particular, initializing a private destination before padding
    // cannot modify the caller's buffer. Unknown effects end the proof.
    auto effects = getEffectsRecursively(op);
    if (!effects)
      return false;
    for (auto &effect : *effects) {
      if (isa<MemoryEffects::Allocate, MemoryEffects::Read>(effect.getEffect()))
        continue;
      Value value = effect.getValue();
      if (!value || !isa<MemRefType>(value.getType()) ||
          !isFreshAllocation(uniqueBufferBase(value)))
        return false;
    }
  }
  return true;
}

// A sequence of adjacent slabs can replace a whole field without a prior
// initializer. Walk back from the upper edge in a single block. Only pure
// operations may intervene, and every copy must read distinct storage from
// the destination, so all source facts still hold at the final copy.
SmallVector<memref::CopyOp, 2> coveringCopies(memref::CopyOp last, Value base) {
  auto type = cast<MemRefType>(base.getType());
  for (int64_t axis = 0; axis < type.getRank(); ++axis) {
    int64_t end = type.getDimSize(axis);
    SmallVector<memref::CopyOp, 2> parts;
    Operation *op = last;
    while (end > 0) {
      auto copy = dyn_cast_or_null<memref::CopyOp>(op);
      if (!copy)
        break;
      auto slab = getSlabRegion(copy.getTarget(), axis);
      if (!slab || slab->base != base)
        break;
      auto start = getConstantIntValue(slab->offset);
      auto size = getConstantIntValue(slab->extent);
      if (!start || !size || *start < 0 || *start >= end ||
          *size != end - *start)
        break;
      parts.push_back(copy);
      end = *start;
      if (!end)
        return parts;
      do {
        op = op->getPrevNode();
      } while (op && isMemoryEffectFree(op));
    }
  }
  return {};
}

namespace {
// Start at a covering store. Inspect its nest only once, even for multiple
// stores. Argument agreement alone cannot establish a loaded payload.
bool replicatedFill(scf::ForOp loop, Value target) {
  if (!definedOutsideScope(target, loop))
    return false;
  auto result = loop.walk([&](Operation *op) {
    if (auto store = dyn_cast<memref::StoreOp>(op)) {
      if (store.getMemRef() != target || fullStoreDomain(op) != loop)
        return WalkResult::interrupt();
    } else if (!isa<scf::ForOp>(op) &&
               (op->getNumRegions() || !isMemoryEffectFree(op)))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  return !result.wasInterrupted() && hasUniformDistributionDomain(loop) &&
         hasSupportedScalarSources(loop, PayloadPlacement::EveryNode);
}

} // namespace

class BufferAvailability::Analysis {
  // Must facts intersect separately. Both a replicated initializer and a
  // planned producer supply a reader across a join. Only an actual replicated
  // initializer can license execution without the planner. Defined also
  // includes root-only versions and is the prerequisite for an RMW writer.
  struct Facts {
    unsigned defined, common, supplied;
  };
  DenseMap<Value, Facts> fields;
  // A covering write to a subview can supply that exact SSA view in the
  // current iteration without establishing anything about neighboring cells.
  DenseMap<Value, unsigned> exact;
  DenseMap<Value, SmallVector<unsigned>> byBase;
  ValidityEvents events;
  DataFlowSolver solver{DataFlowConfig().setInterprocedural(false)};
  bool solved = false;
  unsigned updates = 0;

  void invalidate(Operation *op, Value base) {
    auto it = fields.find(base);
    if (it == fields.end())
      return;
    auto &kills = events[op].invalidate;
    Facts ids = it->second;
    kills.append({ids.defined, ids.common, ids.supplied});
    if (auto views = byBase.find(base); views != byBase.end())
      llvm::append_range(kills, views->second);
  }

  void kill(Operation *op, Value target = {}) {
    SmallVector<Value> bases;
    if (target && isa<MemRefType>(target.getType()) &&
        collectUnderlyingMemRefs(target, bases, nullptr, nullptr,
                                 ViewTraversal::Contained)) {
      for (Value base : bases)
        invalidate(op, base);
      return;
    }
    // All region IDs in this solver belong to fields or their exact views.
    // Avoid materializing that entire set at every opaque operation.
    events[op].invalidateAll = true;
  }

  void copy(memref::CopyOp op, const DenseSet<Operation *> &entryCopies) {
    Value target = op.getTarget(), parent = uniqueBufferBase(target);
    auto it = fields.find(parent);
    if (it == fields.end() || !isSameOrSafeViewOf(target, parent))
      return kill(op, op.getTarget());
    Facts dst = it->second;
    auto &event = events[op];
    SmallVector<memref::CopyOp, 2> parts;
    if (target != parent)
      parts = coveringCopies(op, parent);
    if (parts.empty()) {
      // Without a complete replacement, the untouched complement must
      // already be current. Repeated copy prerequisites intersect.
      if (target != parent)
        for (unsigned id : {dst.defined, dst.common, dst.supplied})
          event.copy.emplace_back(id, id);
      parts.push_back(op);
    }
    for (auto part : parts) {
      Value source = part.getSource(), base = uniqueBufferBase(source);
      if (!base || base == parent || !isSameOrSafeViewOf(source, base))
        return kill(op, target);
      bool uniform = hasUniformDistributionDomain(part);
      // An executed copy witnesses a read on logical zero. It does not
      // imply agreement on the source contents or the selected cells.
      if (isa<BlockArgument>(base) || isDefinedConstantGlobal(base)) {
        event.initialize.push_back(dst.defined);
        auto arg = dyn_cast<BlockArgument>(source);
        if (uniform && (isDefinedConstantGlobal(base) ||
                        (arg && hasCurrentEntryPromise(arg, part)))) {
          event.initialize.append({dst.common, dst.supplied});
        } else {
          event.invalidate.push_back(dst.common);
          if (uniform && entryCopies.contains(part))
            event.initialize.push_back(dst.supplied);
          else
            event.invalidate.push_back(dst.supplied);
        }
      } else if (auto from = fields.find(base); from != fields.end()) {
        event.copy.emplace_back(dst.defined, from->second.defined);
        if (uniform) {
          event.copy.emplace_back(dst.common, from->second.common);
          event.copy.emplace_back(dst.supplied, from->second.supplied);
        } else
          event.invalidate.append({dst.common, dst.supplied});
      } else
        return kill(op, target);
    }
    if (auto views = byBase.find(parent); views != byBase.end())
      llvm::append_range(event.invalidate, views->second);
  }

  void writer(Operation *op, const BufferWriter &writer) {
    SmallVector<unsigned> required;
    for (Value read : writer.reads) {
      SmallVector<Value> bases;
      if (!collectUnderlyingMemRefs(read, bases, nullptr, nullptr,
                                    ViewTraversal::Contained))
        return kill(op);
      for (Value base : bases) {
        if (!isFreshAllocation(base))
          continue;
        auto it = fields.find(base);
        if (it == fields.end())
          return kill(op);
        required.push_back(it->second.defined);
      }
    }
    auto &event = events[op];
    auto supply = [&](unsigned id) {
      if (required.empty())
        event.initialize.push_back(id);
      for (unsigned source : required)
        event.copy.emplace_back(id, source);
    };
    for (Value out : writer.outputs) {
      SmallVector<Value> bases;
      if (!collectUnderlyingMemRefs(out, bases, nullptr, nullptr,
                                    ViewTraversal::Contained))
        return kill(op);
      for (Value base : bases) {
        auto it = fields.find(base);
        if (it == fields.end())
          continue;
        Facts ids = it->second;
        if (!writer.replicated)
          event.invalidate.push_back(ids.common);
        if (out == base) {
          supply(ids.defined);
          supply(ids.supplied);
          if (writer.replicated)
            supply(ids.common);
        } else {
          // A contained update preserves an existing whole-field guarantee
          // only if every new element can also be supplied. Never promote a
          // partial or selected destination to a full initialization.
          if (!required.empty()) {
            for (unsigned id : {ids.defined, ids.supplied}) {
              event.copy.emplace_back(id, id);
              supply(id);
            }
          }
          if (auto id = exact.find(out); id != exact.end())
            supply(id->second);
        }
        if (auto views = byBase.find(base); views != byBase.end())
          for (unsigned id : views->second)
            if (!exact.contains(out) || exact.lookup(out) != id)
              event.invalidate.push_back(id);
      }
    }
  }

public:
  Analysis(Operation *scope, const BufferWriters &writers,
           const DenseSet<Value> &unescaped,
           const DenseSet<Operation *> &entryCopies) {
    // A verified entry guard has only constants before it, and ends the
    // scope. The ordered fallback is not a predecessor of the distributed
    // arm. Analyze that arm as an independent entry with no initial facts.
    if (scope->getNumRegions() == 1 && scope->getRegion(0).hasOneBlock()) {
      auto guards = scope->getRegion(0).front().getOps<DisjointOp>();
      if (!guards.empty())
        scope = *guards.begin();
    }
    scope->walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (isa<TaskOp>(op) || writers.contains(op))
        return WalkResult::skip();
      if (isa<memref::AllocOp, memref::AllocaOp>(op) &&
          cast<MemRefType>(op->getResult(0).getType())
              .getElementType()
              .isIntOrIndexOrFloat()) {
        unsigned id = 3 * fields.size();
        fields.try_emplace(op->getResult(0), Facts{id, id + 1, id + 2});
      }
      return WalkResult::advance();
    });
    if (fields.empty())
      return;
    for (auto &entry : writers)
      for (Value out : entry.second.outputs) {
        Value base = uniqueBufferBase(out);
        if (!base || out == base || !fields.contains(base) ||
            !isSameOrSafeViewOf(out, base))
          continue;
        unsigned id = fields.size() * 3 + exact.size();
        if (exact.try_emplace(out, id).second) {
          byBase[base].push_back(id);
          events[out.getDefiningOp()].invalidate.push_back(id);
        }
      }
    DenseSet<Operation *> checkedFills;
    scope->walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (op == scope || (!writers.contains(op) &&
                          isa<AllDisjointOp, dhir::YieldOp, affine::AffineForOp,
                              scf::ForOp, scf::IfOp, scf::WhileOp>(op)))
        return WalkResult::advance();
      if (auto it = writers.find(op); it != writers.end()) {
        writer(op, it->second);
      } else if (auto cp = dyn_cast<memref::CopyOp>(op)) {
        copy(cp, entryCopies);
      } else if (isa<memref::AllocOp, memref::AllocaOp>(op)) {
        invalidate(op, op->getResult(0));
      } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
        Value target = store.getMemRef();
        kill(op, target);
        if (fields.contains(target)) {
          auto loop = dyn_cast_or_null<scf::ForOp>(fullStoreDomain(store));
          if (loop && checkedFills.insert(loop).second &&
              replicatedFill(loop, target)) {
            Facts ids = fields.lookup(target);
            events[loop].initialize.append(
                {ids.defined, ids.common, ids.supplied});
          }
        }
      } else if (isa<CallOpInterface>(op)) {
        for (auto &item : fields)
          if (!unescaped.contains(item.first))
            invalidate(op, item.first);
      } else if (isa<TaskOp>(op)) {
        kill(op);
      } else if (!isMemoryEffectFree(op)) {
        // A read of an opaque address is not a clobber. Unnamed writes,
        // releases and operations without effect information are clobbers.
        if (auto effects = getEffectsRecursively(op)) {
          for (auto &effect : *effects)
            if (!isa<MemoryEffects::Allocate, MemoryEffects::Read>(
                    effect.getEffect()))
              kill(op, effect.getValue());
        } else
          kill(op);
      }
      return WalkResult::skip();
    });
    solver.load<dataflow::DeadCodeAnalysis>();
    solver.load<dataflow::SparseConstantPropagation>();
    solver.load<BufferValidityAnalysis>(events, ArrayRef<unsigned>(), &updates);
    solved = succeeded(solver.initializeAndRun(scope));
    DHIR_DEPGRAPH_LOG(llvm::errs() << "[validity] updates=" << updates << "\n");
  }

  Availability before(Operation *op, Value base, Value view = {}) {
    if (!base)
      return Availability::Unknown;
    if (isDefinedConstantGlobal(base))
      return Availability::Replicated;
    auto it = fields.find(base);
    if (!solved || it == fields.end())
      return Availability::Unknown;
    auto *state = solver.lookupState<BufferValidityState>(
        solver.getProgramPointBefore(op));
    if (!state)
      return Availability::Unknown;
    if (state->isCurrent(it->second.common))
      return Availability::Replicated;
    if (state->isCurrent(it->second.supplied) ||
        (view && exact.contains(view) && state->isCurrent(exact.lookup(view))))
      return Availability::Scheduled;
    return state->isCurrent(it->second.defined) ? Availability::NodeZero
                                                : Availability::Unknown;
  }
};

BufferAvailability::BufferAvailability(Operation *scope,
                                       const BufferWriters &writers,
                                       const DenseSet<Value> &unescaped,
                                       const DenseSet<Operation *> &entryCopies)
    : analysis(
          std::make_unique<Analysis>(scope, writers, unescaped, entryCopies)) {}
BufferAvailability::~BufferAvailability() = default;
Availability BufferAvailability::before(Operation *op, Value base) const {
  return analysis->before(op, base);
}
bool BufferAvailability::canSupply(Operation *op, Value view,
                                   Value base) const {
  auto status = analysis->before(op, base, view);
  return status == Availability::Replicated ||
         status == Availability::Scheduled;
}
} // namespace mlir::dhir

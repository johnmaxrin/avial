#ifndef DHIR_BUFFER_VALIDITY_H
#define DHIR_BUFFER_VALIDITY_H

#include "bufferDemand.h"
#include <utility>

namespace mlir::dhir {

// Region IDs name client-proven footprints. Initialization and copies describe
// complete replacements. Clients must invalidate every overlapping region for
// which they cannot prove preservation, including possible aliases of targets.
struct ValidityEvent {
  SmallVector<unsigned> initialize, invalidate, write;
  // (target, source) pairs read the incoming state simultaneously. A repeated
  // target requires every source to be current.
  SmallVector<std::pair<unsigned, unsigned>> copy;
  // An unknown clobber kills every must-valid fact, including exact views.
  // It does not discharge pending writes.
  bool invalidateAll = false;
};
using ValidityEvents = DenseMap<Operation *, ValidityEvent>;

class BufferValidityState : public dataflow::AbstractDenseLattice {
  using Regions = llvm::SmallSet<unsigned, 8>;

  // Must-valid facts intersect and may-dirty facts union. The first reachable
  // predecessor establishes the state, including a known empty set.
  ChangeResult merge(const Regions &available, const Regions &modified) {
    bool changed = !ready;
    if (!ready) {
      valid = available;
      ready = true;
    } else {
      SmallVector<unsigned> remove;
      for (unsigned id : valid)
        if (!available.contains(id))
          remove.push_back(id);
      for (unsigned id : remove) {
        valid.erase(id);
        changed = true;
      }
    }
    for (unsigned id : modified)
      changed |= dirty.insert(id).second;
    return changed ? ChangeResult::Change : ChangeResult::NoChange;
  }

public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BufferValidityState)
  using AbstractDenseLattice::AbstractDenseLattice;
  bool ready = false;
  Regions valid, dirty;

  bool isCurrent(unsigned id) const {
    return ready && valid.contains(id) && !dirty.contains(id);
  }
  ChangeResult join(const AbstractDenseLattice &other) override {
    const auto &rhs = static_cast<const BufferValidityState &>(other);
    return rhs.ready ? merge(rhs.valid, rhs.dirty) : ChangeResult::NoChange;
  }
  ChangeResult mergeTransfer(const BufferValidityState &before,
                             const ValidityEvent *event,
                             bool completed = true) {
    if (!event || !before.ready)
      return join(before);
    auto available = before.valid, modified = before.dirty;
    if (completed) {
      auto replace = [&](unsigned id) {
        available.insert(id);
        modified.erase(id);
      };
      for (unsigned id : event->initialize)
        replace(id);
      for (auto [target, source] : event->copy)
        replace(target);
      for (auto [target, source] : event->copy)
        if (!before.isCurrent(source)) {
          available.erase(target);
          modified.insert(target);
        }
    }
    // Kills override replacement even if an alias was discovered later. A
    // source killed by this operation still supplied its pre-operation value.
    if (event->invalidateAll)
      available.clear();
    else
      for (unsigned id : event->invalidate)
        available.erase(id);
    for (unsigned id : event->write)
      modified.insert(id);
    return merge(available, modified);
  }
  void print(llvm::raw_ostream &os) const override {
    os << (ready ? "valid{" : "unknown{");
    for (unsigned id : valid)
      os << id << ',';
    os << "} dirty{";
    for (unsigned id : dirty)
      os << id << ',';
    os << '}';
  }
};

class BufferValidityAnalysis
    : public dataflow::DenseForwardDataFlowAnalysis<BufferValidityState> {
  const ValidityEvents &events;
  unsigned *updates;
  llvm::SmallSet<unsigned, 8> initialValid;
  void transfer(Operation *op, const BufferValidityState &before,
                BufferValidityState *after, bool completed = true) {
    auto found = events.find(op);
    const auto *event = found == events.end() ? nullptr : &found->second;
    auto change = after->mergeTransfer(before, event, completed);
    if (updates && change == ChangeResult::Change)
      ++*updates;
    propagateIfChanged(after, change);
  }

public:
  BufferValidityAnalysis(DataFlowSolver &solver, const ValidityEvents &events,
                         llvm::ArrayRef<unsigned> entryValid = {},
                         unsigned *updates = nullptr)
      : DenseForwardDataFlowAnalysis(solver), events(events), updates(updates) {
    for (unsigned id : entryValid)
      initialValid.insert(id);
  }
  void setToEntryState(BufferValidityState *state) override {
    bool changed =
        !state->ready || state->valid != initialValid || !state->dirty.empty();
    state->ready = true;
    state->valid = initialValid;
    state->dirty.clear();
    propagateIfChanged(state,
                       changed ? ChangeResult::Change : ChangeResult::NoChange);
  }
  LogicalResult visitOperation(Operation *op, const BufferValidityState &before,
                               BufferValidityState *after) override {
    transfer(op, before, after);
    return success();
  }
  void visitCallControlFlowTransfer(CallOpInterface call,
                                    dataflow::CallControlFlowAction,
                                    const BufferValidityState &before,
                                    BufferValidityState *after) override {
    transfer(call, before, after);
  }
  void visitRegionBranchControlFlowTransfer(
      RegionBranchOpInterface branch, std::optional<unsigned> regionFrom,
      std::optional<unsigned> regionTo, const BufferValidityState &before,
      BufferValidityState *after) override {
    // Only a region-to-parent exit completes a whole-region replacement.
    // Entry, backedges and zero-trip bypasses carry no such proof.
    // Conservatively apply possible clobbers on all edges.
    transfer(branch, before, after, regionFrom && !regionTo);
  }
};

} // namespace mlir::dhir
#endif

#ifndef DHIR_BUFFER_VALIDITY_H
#define DHIR_BUFFER_VALIDITY_H

#include "bufferDemand.h"

namespace mlir::dhir {

// Must-valid (intersect) and may-dirty (union) region sets; unknown stays
// distinct from empty.
struct ValidityEvent {
  SmallVector<unsigned> initialize, invalidate, write;
};
using ValidityEvents = DenseMap<Operation *, ValidityEvent>;

class BufferValidityState : public dataflow::AbstractDenseLattice {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BufferValidityState)
  using AbstractDenseLattice::AbstractDenseLattice;
  bool ready = false;
  llvm::SmallSet<unsigned, 8> valid, dirty;

  ChangeResult join(const AbstractDenseLattice &other) override {
    const auto &rhs = static_cast<const BufferValidityState &>(other);
    if (!rhs.ready)
      return ChangeResult::NoChange;
    bool changed = false;
    if (!ready) {
      valid = rhs.valid;
      ready = true;
      changed = true;
    } else {
      SmallVector<unsigned> remove;
      for (unsigned id : valid)
        if (!rhs.valid.contains(id))
          remove.push_back(id);
      for (unsigned id : remove) {
        valid.erase(id);
        changed = true;
      }
    }
    for (unsigned id : rhs.dirty)
      changed |= dirty.insert(id).second;
    return changed ? ChangeResult::Change : ChangeResult::NoChange;
  }
  ChangeResult mergeTransfer(const BufferValidityState &before,
                             const ValidityEvent *event) {
    if (!before.ready)
      return ChangeResult::NoChange;
    auto available = before.valid, modified = before.dirty;
    if (event) {
      for (unsigned id : event->initialize) {
        available.insert(id);
        modified.erase(id);
      }
      for (unsigned id : event->invalidate)
        available.erase(id);
      for (unsigned id : event->write)
        modified.insert(id);
    }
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
  llvm::SmallSet<unsigned, 8> initialValid;
  void transfer(Operation *op, const BufferValidityState &before,
                BufferValidityState *after) {
    auto found = events.find(op);
    propagateIfChanged(
        after, after->mergeTransfer(
                   before, found == events.end() ? nullptr : &found->second));
  }

public:
  BufferValidityAnalysis(DataFlowSolver &solver, const ValidityEvents &events,
                         llvm::ArrayRef<unsigned> entryValid = {})
      : DenseForwardDataFlowAnalysis(solver), events(events) {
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
      RegionBranchOpInterface branch, std::optional<unsigned>,
      std::optional<unsigned>, const BufferValidityState &before,
      BufferValidityState *after) override {
    transfer(branch, before, after);
  }
};

} // namespace mlir::dhir
#endif

#ifndef DHIR_BUFFER_DEMAND_H
#define DHIR_BUFFER_DEMAND_H

#include "mlir/Analysis/DataFlow/ConstantPropagationAnalysis.h"
#include "mlir/Analysis/DataFlow/DeadCodeAnalysis.h"
#include "mlir/Analysis/DataFlow/DenseAnalysis.h"
#include "mlir/Analysis/DataFlowFramework.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallSet.h"

namespace mlir::dhir {

// Client-supplied memory observation IDs. Demand is a may-set joined by union.
using DemandEvents = llvm::DenseMap<Operation *, SmallVector<unsigned>>;

class BufferDemandState : public dataflow::AbstractDenseLattice {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BufferDemandState)
  using AbstractDenseLattice::AbstractDenseLattice;
  bool ready = false;
  llvm::SmallSet<unsigned, 8> uses;

  ChangeResult add(unsigned id) {
    return uses.insert(id).second ? ChangeResult::Change
                                  : ChangeResult::NoChange;
  }
  ChangeResult initialize() {
    if (ready)
      return ChangeResult::NoChange;
    ready = true;
    return ChangeResult::Change;
  }
  ChangeResult meet(const AbstractDenseLattice &other) override {
    const auto &rhs = static_cast<const BufferDemandState &>(other);
    ChangeResult change = rhs.ready ? initialize() : ChangeResult::NoChange;
    for (unsigned id : rhs.uses)
      change |= add(id);
    return change;
  }
  void print(llvm::raw_ostream &os) const override {
    os << (ready ? "demand{" : "uninitialized{");
    for (unsigned id : uses)
      os << id << ',';
    os << '}';
  }
};

class BufferDemandAnalysis
    : public dataflow::DenseBackwardDataFlowAnalysis<BufferDemandState> {
  const DemandEvents &events;
  Operation *root;

  void transfer(Operation *op, const BufferDemandState &after,
                BufferDemandState *before) {
    ChangeResult change = before->meet(after);
    auto found = events.find(op);
    if (found != events.end())
      for (unsigned id : found->second)
        change |= before->add(id);
    propagateIfChanged(before, change);
  }

public:
  BufferDemandAnalysis(DataFlowSolver &solver, SymbolTableCollection &symbols,
                       const DemandEvents &events, Operation *root)
      : DenseBackwardDataFlowAnalysis(solver, symbols), events(events),
        root(root) {}

  LogicalResult initialize(Operation *top) override {
    // Seed root block exits explicitly (ScheduleOp yield is not a
    // RegionBranchTerminatorOpInterface).
    if (top == root)
      for (Region &region : top->getRegions())
        for (Block &block : region)
          if (block.getNumSuccessors() == 0) {
            auto *exit =
                getOrCreate<BufferDemandState>(getProgramPointAfter(&block));
            propagateIfChanged(exit, exit->initialize());
          }
    return DenseBackwardDataFlowAnalysis::initialize(top);
  }
  LogicalResult visitOperation(Operation *op, const BufferDemandState &after,
                               BufferDemandState *before) override {
    transfer(op, after, before);
    return success();
  }
  void setToExitState(BufferDemandState *state) override {
    propagateIfChanged(state, state->initialize());
  }
  void visitCallControlFlowTransfer(CallOpInterface call,
                                    dataflow::CallControlFlowAction,
                                    const BufferDemandState &after,
                                    BufferDemandState *before) override {
    // Calls are summarized conservatively by the client.
    transfer(call, after, before);
  }
  void visitRegionBranchControlFlowTransfer(
      RegionBranchOpInterface branch, RegionBranchPoint, RegionSuccessor,
      const BufferDemandState &after, BufferDemandState *before) override {
    transfer(branch, after, before);
  }
};

} // namespace mlir::dhir
#endif

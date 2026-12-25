#include "analysis/collectiveControl.h"

#include "includes/dhirOps.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MPI/IR/MPI.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::dhir {
namespace {

// Facts are local to one root-to-site path on unchanged IR. In particular,
// induction variables are available only after their loop domain is checked.
// Equality of logical input shapes says nothing about pointers or strides.
class RankAgreement {
  DenseSet<Value> uniform;
  unsigned budget = 4096;
  unsigned depth = 0;

  bool all(ValueRange values) {
    return llvm::all_of(values, [&](Value v) { return prove(v); });
  }

  bool derive(Value v) {
    auto type = dyn_cast<MemRefType>(v.getType());
    if (!type && !v.getType().isIntOrIndex())
      return false;
    Operation *op = v.getDefiningOp();
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      op = arg.getOwner()->getParentOp();
      if (isa<ScheduleOp, func::FuncOp>(op))
        return true;
      if (!isa<scf::ForOp, affine::AffineForOp>(op))
        return false;
    }
    // Common trip domain and initial state establish the zero-trip case.
    // Assuming common iter_args at the header, prove every yielded component
    // common on the backedge. Failed premises abandon the entire query.
    if (isa<scf::ForOp, affine::AffineForOp>(op)) {
      if (!enter(op) || !all(op->getOperands()))
        return false;
      Block &body = op->getRegion(0).front();
      for (Value arg : body.getArguments())
        uniform.insert(arg);
      return all(body.getTerminator()->getOperands());
    }
    if (auto branch = dyn_cast<scf::IfOp>(op)) {
      unsigned i = cast<OpResult>(v).getResultNumber();
      return prove(branch.getCondition()) &&
             prove(branch.thenYield().getOperand(i)) &&
             prove(branch.elseYield().getOperand(i));
    }
    if (auto select = dyn_cast<arith::SelectOp>(op))
      return all(select->getOperands());
    if (type) {
      // These views determine logical coordinates entirely from the source
      // shape, static maps, and explicit dynamic index operands.
      // Uniform reinterpretation operands prove shape agreement only.
      // They confer no containment or alias facts about the source span.
      if (isa<memref::CastOp, memref::ReinterpretCastOp, memref::SubViewOp,
              memref::ExpandShapeOp, memref::CollapseShapeOp,
              memref::TransposeOp>(op))
        return all(op->getOperands());
      if (auto alloc = dyn_cast<memref::AllocOp>(op))
        return all(alloc.getDynamicSizes());
      if (auto alloc = dyn_cast<memref::AllocaOp>(op))
        return all(alloc.getDynamicSizes());
      return isa<memref::GetGlobalOp>(op) && type.hasStaticShape();
    }
    if (isa<AllDisjointOp, arith::ConstantOp>(op))
      return true;
    if (isa<memref::DimOp, affine::AffineApplyOp, affine::AffineMinOp,
            affine::AffineMaxOp>(op))
      return all(op->getOperands());
    // Even an entry load can read a prior schedule's root-only result.
    // Propagating agreement through loads requires a visibility proof.
    // Integer arith operations on defined operands are deterministic. Do not
    // propagate through general pure operations (pointer extraction is pure),
    // floating-point calculations or reads of descriptor offsets/strides.
    if (isa_and_nonnull<arith::ArithDialect>(op->getDialect()) &&
        llvm::all_of(op->getOperandTypes(),
                     [](Type t) { return t.isIntOrIndex(); }))
      return all(op->getOperands());
    return false;
  }

  bool prove(Value v) {
    if (uniform.contains(v))
      return true;
    if (!budget || depth >= 128)
      return false;
    --budget;
    ++depth;
    bool result = derive(v);
    --depth;
    if (result)
      uniform.insert(v);
    return result;
  }

  bool enter(Operation *op) {
    if (isa<ConvergeOp>(op))
      return true; // Inlined by lower-converge.
    if (isa<DisjointOp>(op))
      return true; // Verified entry guard, lowered with a world vote.
    if (auto branch = dyn_cast<scf::IfOp>(op))
      return prove(branch.getCondition());
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (!prove(loop.getLowerBound()) || !prove(loop.getUpperBound()) ||
          !prove(loop.getStep()))
        return false;
      uniform.insert(loop.getInductionVar());
      return true;
    }
    if (auto loop = dyn_cast<affine::AffineForOp>(op)) {
      if (!all(loop.getLowerBoundOperands()) ||
          !all(loop.getUpperBoundOperands()))
        return false;
      uniform.insert(loop.getInductionVar());
      return true;
    }
    if (auto loop = dyn_cast<scf::WhileOp>(op)) {
      // Induction: common initial state, common exit and forwarded arguments,
      // common backedge. A failed premise discards the entire query.
      if (!all(loop.getInits()) ||
          !llvm::all_of(loop.getOperandTypes(),
                        [](Type t) { return t.isIntOrIndex(); }))
        return false;
      for (Value arg : loop.getBeforeBody()->getArguments())
        uniform.insert(arg);
      auto cond = loop.getConditionOp();
      if (!prove(cond.getCondition()) || !all(cond.getArgs()))
        return false;
      for (Value arg : loop.getAfterBody()->getArguments())
        uniform.insert(arg);
      return all(loop.getYieldOp().getOperands());
    }
    return false;
  }

public:
  bool path(Operation *site) {
    SmallVector<Operation *> path;
    for (Operation *op = site; op; op = op->getParentOp()) {
      if (isa<func::FuncOp, ScheduleOp>(op)) {
        if (!op->getRegion(0).hasOneBlock())
          return false;
        return llvm::all_of(llvm::reverse(path),
                            [&](Operation *parent) { return enter(parent); });
      }
      path.push_back(op);
    }
    return false;
  }

  bool candidate(Operation *op) {
    if (!path(isa<scf::ForOp, affine::AffineForOp>(op) ? op
                                                       : op->getParentOp()))
      return false;
    // Dynamic output dimensions can become counts even when they do not
    // occur in loop bounds. Check captured descriptors before mutation too.
    llvm::SetVector<Value> captured;
    captured.insert(op->operand_begin(), op->operand_end());
    for (Region &region : op->getRegions())
      getUsedValuesDefinedAbove(region, captured);
    return llvm::all_of(captured, [&](Value v) {
      return !isa<BaseMemRefType>(v.getType()) || prove(v);
    });
  }

  bool task(TaskOp task) {
    return all(task.getRangeOperands()) && all(task.getOutputs()) &&
           all(task.getActualBuffer());
  }
};
} // namespace

bool hasUniformDistributionDomain(Operation *op) {
  return RankAgreement().candidate(op);
}

LogicalResult verifyCollectiveControl(ScheduleOp schedule) {
  auto result = schedule.walk([&](Operation *op) {
    if (!isa<TaskOp, AllDisjointOp, mpi::Barrier, mpi::CommSplitOp,
             mpi::AllGatherOp, mpi::AllReduceOp, mpi::ReduceScatterBlockOp,
             mpi::InitOp, mpi::FinalizeOp>(op))
      return WalkResult::advance();
    RankAgreement agreement;
    if (!agreement.path(op->getParentOp())) {
      op->emitOpError("cannot prove uniform control flow across MPI ranks");
      return WalkResult::interrupt();
    }
    if (auto task = dyn_cast<TaskOp>(op); task && !agreement.task(task)) {
      op->emitOpError("cannot prove uniform transfer ranges across MPI ranks");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}
} // namespace mlir::dhir

#include "analysis/collectiveControl.h"

#include "analysis/accessDependence.h"
#include "analysis/depGraph.h"
#include "includes/clusterConfig.h"
#include "includes/dhirOps.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MPI/IR/MPI.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::dhir {
bool isDefinedConstantGlobal(Value base) {
  auto get = base ? base.getDefiningOp<memref::GetGlobalOp>() : nullptr;
  if (!get)
    return false;
  auto global = SymbolTable::lookupNearestSymbolFrom<memref::GlobalOp>(
      get, get.getNameAttr());
  return global && global.isPrivate() && global.getConstant() &&
         isa_and_nonnull<ElementsAttr>(global.getInitialValueAttr());
}

namespace {
bool scalarComputation(Operation *op) {
  return op->isRegistered() &&
         isa_and_nonnull<arith::ArithDialect, math::MathDialect>(
             op->getDialect());
}

// A pure operation can still inspect rank-local information (for example,
// a pointer or descriptor stride). Check registered semantics throughout
// nested regions, including the operations computing indices and predicates.
// Region arguments denote the same logical IV, a checked incoming value,
// or a memory input whose availability is a separate obligation.
bool supportedPayloadOp(Operation *op) {
  if (!op->isRegistered())
    return false;
  if (scalarComputation(op))
    return true;
  if (auto execute = dyn_cast<scf::ExecuteRegionOp>(op))
    return execute.getRegion().hasOneBlock();
  return isa<affine::AffineApplyOp, affine::AffineMinOp, affine::AffineMaxOp,
             affine::AffineForOp, affine::AffineParallelOp, affine::AffineIfOp,
             affine::AffineYieldOp, cf::AssertOp, affine::AffineLoadOp,
             affine::AffineStoreOp, scf::ForOp, scf::IfOp, scf::ParallelOp,
             scf::ReduceOp, scf::ReduceReturnOp, scf::YieldOp, scf::WhileOp,
             scf::ConditionOp, memref::LoadOp, memref::StoreOp, memref::CopyOp,
             memref::AllocOp, memref::AllocaOp, memref::DeallocOp,
             memref::GetGlobalOp, memref::DimOp, memref::RankOp, memref::CastOp,
             memref::ReinterpretCastOp, memref::SubViewOp,
             memref::ExpandShapeOp, memref::CollapseShapeOp,
             memref::TransposeOp, linalg::IndexOp, linalg::YieldOp,
             linalg::LinalgOp, dhir::YieldOp>(op);
}

// Facts are local to one root-to-site path on unchanged IR. In particular,
// induction variables are available only after their loop domain is checked.
// Equality of logical input shapes says nothing about pointers or strides.
class RankAgreement {
  // Use a fresh instance for payloads. These facts must never enter a
  // control or transfer-domain proof.
  bool checkingPayload = false;
  bool snapshotSources = false;
  Operation *updateLoop = nullptr;
  const DenseSet<Value> *currentFields = nullptr;
  DenseSet<Value> uniform;
  unsigned budget = 4096;
  unsigned depth = 0;

  bool all(ValueRange values) {
    return llvm::all_of(values, [&](Value v) { return prove(v); });
  }

  bool derive(Value v) {
    auto type = dyn_cast<MemRefType>(v.getType());
    if (!type && !v.getType().isIntOrIndex() &&
        !(checkingPayload && isa<FloatType>(v.getType())))
      return false;
    Operation *op = v.getDefiningOp();
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      op = arg.getOwner()->getParentOp();
      if (isa<ScheduleOp, func::FuncOp>(op))
        return arg.getOwner()->isEntryBlock() &&
               (type || v.getType().isIntOrIndex() ||
                (snapshotSources &&
                 (v.getType().isF32() || v.getType().isF64())));
      if (!isa<scf::ForOp, affine::AffineForOp>(op))
        return false;
      // The induction variable depends only on the common loop domain.
      // Other carried values may legitimately differ on each host.
      if (arg.getArgNumber() == 0)
        return enter(op);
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
      if (isa<memref::CastOp, memref::ViewOp, memref::ReinterpretCastOp,
              memref::SubViewOp,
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
    if (checkingPayload) {
      if (auto access = getAccessOperands(op); access && !access->writes) {
        // A captured load snapshots memory at its definition. Do not
        // discharge it from later tasks or a whole-function writer list.
        if (snapshotSources && canPublishSnapshot(v))
          return true;
        Value base = uniqueBufferBase(access->buffer);
        bool supplied = currentFields && currentFields->contains(base) &&
                        updateLoop->isAncestor(op) &&
                        hasUniformDistributionDomain(op);
        return (supplied || isDefinedConstantGlobal(base)) &&
               isSameOrSafeViewOf(access->buffer, base) &&
               all(op->getOperands());
      }
      if (scalarComputation(op))
        return all(op->getOperands());
    }
    // Even an entry load can read a prior schedule's root-only result.
    // Propagating agreement through loads requires a visibility proof.
    // Integer arith operations on defined operands are deterministic. Do not
    // propagate through general pure operations (pointer extraction is pure),
    // floating-point calculations or reads of descriptor offsets/strides.
    if (op->isRegistered() &&
        isa_and_nonnull<arith::ArithDialect>(op->getDialect()) &&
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

  // Only a top-level snapshot from an entry buffer can be delivered
  // here. The serial load remains an observation for the transfer plan.
  // Its coordinates must be valid independently of any payload delivery.
  static bool canPublishSnapshot(Value v) {
    Operation *op = v.getDefiningOp();
    if (!op || !(v.getType().isF32() || v.getType().isF64() ||
                 v.getType().isSignlessInteger(32) ||
                 v.getType().isSignlessInteger(64)))
      return false;
    auto access = getAccessOperands(op);
    if (!access || access->writes)
      return false;
    auto arg = dyn_cast<BlockArgument>(access->buffer);
    if (!arg || !arg.getOwner()->isEntryBlock() ||
        !isa<ScheduleOp, func::FuncOp>(arg.getOwner()->getParentOp()))
      return false;
    Operation *scope = op->getParentOp();
    if (auto guard = dyn_cast<DisjointOp>(scope)) {
      if (op->getParentRegion() != &guard.getDistributed())
        return false;
      scope = guard->getParentOp();
    }
    return scope == arg.getOwner()->getParentOp() &&
           RankAgreement().all(op->getOperands());
  }

  // Publish a computed scalar at its definition. Its operands can
  // include local entry snapshots, but never address-derived values.
  static bool canPublishExpression(Value v) {
    Operation *op = v.getDefiningOp();
    if (!op || !scalarComputation(op) || op->getNumResults() != 1 ||
        !(v.getType().isF32() || v.getType().isF64() ||
          v.getType().isSignlessInteger(32) ||
          v.getType().isSignlessInteger(64)))
      return false;
    // Structured branches enclosing a task are rebuilt in place. The
    // snapshot stays in its defining arm, under identical participation.
    // Never infer participation from the payload being published.
    Operation *scope = op->getParentOp();
    if (isa<scf::IfOp>(scope)) {
      if (!RankAgreement().path(scope))
        return false;
      while (isa<scf::IfOp>(scope))
        scope = scope->getParentOp();
    }
    if (auto guard = dyn_cast<DisjointOp>(scope)) {
      if (!guard.getDistributed().isAncestor(op->getParentRegion()))
        return false;
      scope = guard->getParentOp();
    }
    RankAgreement sources;
    sources.checkingPayload = sources.snapshotSources = true;
    return isa<ScheduleOp, func::FuncOp>(scope) && sources.prove(v);
  }

  bool payload(Operation *op, DenseSet<Value> *deliveries,
               bool stagedAtRoot = false) {
    checkingPayload = true;
    llvm::SetVector<Value> captured;
    captured.insert(op->operand_begin(), op->operand_end());
    for (Region &region : op->getRegions()) {
      auto walk = region.walk([](Operation *nested) {
        return supportedPayloadOp(nested) ? WalkResult::advance()
                                          : WalkResult::interrupt();
      });
      if (walk.wasInterrupted())
        return false;
      getUsedValuesDefinedAbove(region, captured);
    }
    for (Value v : captured) {
      // Root GPU tasks may take host-computed scalars by value. Operations
      // inside the task still see staged descriptors and were checked above.
      if (stagedAtRoot &&
          (v.getType().isIntOrIndex() || isa<FloatType>(v.getType())))
        continue;
      // Delivery only changes the task mapping. An expression evaluated
      // earlier on a peer cannot use this premise, even if it also captures
      // the very same entry argument directly.
      auto arg = dyn_cast<BlockArgument>(v);
      if (deliveries && arg && (v.getType().isF32() || v.getType().isF64()) &&
          arg.getOwner()->isEntryBlock() &&
          isa<ScheduleOp, func::FuncOp>(arg.getOwner()->getParentOp())) {
        deliveries->insert(v);
        continue;
      }
      if (deliveries && canPublishSnapshot(v)) {
        deliveries->insert(v);
        continue;
      }
      if (!prove(v)) {
        if (!deliveries || !canPublishExpression(v))
          return false;
        deliveries->insert(v);
      }
    }
    return true;
  }

  Value update(Operation *op, Operation *loop, const DenseSet<Value> &current) {
    auto access = getAccessOperands(op);
    if (!access || !access->writes || !loop->isAncestor(op) || !candidate(op))
      return {};
    Value base = uniqueBufferBase(access->buffer);
    if (!current.contains(base) || !isSameOrSafeViewOf(access->buffer, base))
      return {};
    // Establish participation independently, then admit supplied loads in
    // payload expressions only. A preceding serial snapshot is never seeded.
    currentFields = &current;
    updateLoop = loop;
    return payload(op, nullptr) ? base : Value{};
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

Value getReplicatedUpdateTarget(Operation *op, Operation *loop,
                                const DenseSet<Value> &current) {
  return RankAgreement().update(op, loop, current);
}

bool hasSupportedScalarSources(Operation *op, PayloadPlacement placement) {
  DenseSet<Value> deliveries;
  return RankAgreement().payload(
      op, placement == PayloadPlacement::Task ? &deliveries : nullptr,
      placement == PayloadPlacement::RootGPU);
}

FailureOr<ScalarDeliveryPlan> verifyCollectiveControl(ScheduleOp schedule) {
  DenseSet<Value> deliveries;
  auto devices = getTargetDevices(schedule);
  if (failed(devices))
    return failure();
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
    if (auto task = dyn_cast<TaskOp>(op)) {
      // A local CPU task on the authoritative node may use its own local
      // values. A remote task and a staged GPU task cannot rely on them.
      bool root = task.getTarget() == devices->front();
      if ((!root ||
           deviceHasGpus(cast<TargetDeviceSpecAttr>(task.getTarget()))) &&
          !RankAgreement().payload(task, &deliveries, root)) {
        task.emitOpError(
            "cannot establish scalar sources for distributed payload");
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return failure();
  ScalarDeliveryPlan publish;
  for (Value arg : schedule.getBody().front().getArguments())
    if (deliveries.erase(arg))
      publish.arguments.push_back(arg);
  for (Value v : deliveries) {
    if (!v.getDefiningOp())
      return schedule.emitOpError("unmapped entry scalar");
    publish.snapshots.insert(v.getDefiningOp());
    if (getAccessOperands(v.getDefiningOp()) &&
        llvm::all_of(v.getUsers(), [](Operation *user) {
          return isa<TaskOp>(user) || user->getParentOfType<TaskOp>();
        }))
      publish.rootLoads.insert(v.getDefiningOp());
  }
  return publish;
}
} // namespace mlir::dhir

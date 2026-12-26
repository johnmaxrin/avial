#include "conversions/dhirToMPI.h"
#include "conversions/shardSchedule.h"

#include "analysis/depGraph.h"
#include "analysis/ownershipPlan.h"
#include "analysis/accessProof.h"
#include "analysis/bodyWrites.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "analysis/scheduleObservations.h"
#include "analysis/collectiveControl.h"
#include "conversions/gpuStaging.h"
#include "conversions/runtimeMemoryGuards.h"
#include "includes/clusterConfig.h"
#include "includes/dhirDialect.h"
#include "includes/dhirOps.h"
#include "includes/mpiExchange.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MPI/IR/MPI.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/MapVector.h"

#include <algorithm>
#include <string>
#include <vector>

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_CONVERTDHIRTOMPIPASS
#include "dialect/Passes.h.inc"

LogicalResult TaskInputs::prepare(OpBuilder &b, const ClusterValues &cluster,
                                  Value rankNode, const IRMapping &mapping,
                                  ScheduleObservations &inventory,
                                  const ScheduleGuards &guards,
                                  ArrayRef<TaskOpInfo *> level,
                                  const DenseSet<Value> &supplied) {
  if (cluster.numNodes == 1)
    return success();
  for (auto *task : level) {
    if (task->isMemoryOp)
      continue;
    Location loc = task->op->getLoc();
    auto inputs = inventory.entryInputs(*task, guards);
    if (failed(inputs))
      return failure();
    for (Value arg : *inputs) {
      if (supplied.contains(arg) || copies.contains(arg))
        continue;
      if (failed(snapshot(b, loc, cluster, rankNode, mapping, arg)))
        return failure();
    }
  }
  return success();
}

LogicalResult TaskInputs::snapshot(OpBuilder &b, Location loc,
                                   const ClusterValues &cluster, Value rankNode,
                                   const IRMapping &mapping, Value arg,
                                   Value nonempty) {
  Value source = mapping.lookup(arg);
  auto type = dyn_cast<MemRefType>(arg.getType());
  if (!type || type.getMemorySpace())
    return emitError(loc,
                     "expected a ranked host entry buffer for a peer snapshot");
  SmallVector<Value> sizes;
  for (int64_t d = 0; d < type.getRank(); ++d)
    if (type.isDynamicDim(d))
      sizes.push_back(memref::DimOp::create(b, loc, source, d));
  auto packed = MemRefType::get(type.getShape(), type.getElementType());
  Value copy = memref::AllocOp::create(b, loc, packed, sizes);
  // A packed transfer must preserve the type expected by every captured
  // view. A cast may erase stride information, never invent a static stride.
  Value allocation = copy, view = copy;
  if (packed != type) {
    SmallVector<int64_t> strides, packedStrides;
    int64_t offset, packedOffset;
    if (succeeded(type.getStridesAndOffset(strides, offset)) &&
        succeeded(packed.getStridesAndOffset(packedStrides, packedOffset)) &&
        (ShapedType::isDynamic(offset) || offset == packedOffset) &&
        llvm::all_of(llvm::zip_equal(strides, packedStrides),
                     [](auto pair) {
                       auto [actual, dense] = pair;
                       return ShapedType::isDynamic(actual) || actual == dense;
                     }) &&
        memref::CastOp::areCastCompatible(TypeRange{packed}, TypeRange{type})) {
      view = memref::CastOp::create(b, loc, type, copy);
    } else if (auto layout = getStaticViewLayout(arg)) {
      auto storage =
          MemRefType::get({layout->span().second}, type.getElementType());
      allocation = memref::AllocOp::create(b, loc, storage);
      view = memref::ReinterpretCastOp::create(b, loc, type, allocation,
                                               layout->offset, layout->shape,
                                               layout->strides);
    } else {
      return emitError(loc, "cannot preserve entry snapshot layout ") << type;
    }
  }
  {
    OpBuilder::InsertionGuard insertion(b);
    if (nonempty) {
      auto active = scf::IfOp::create(b, loc, nonempty, false);
      b.setInsertionPoint(active.thenYield());
    }
    Value zero = arith::ConstantIntOp::create(b, loc, 0, 32);
    Value root =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, rankNode, zero);
    auto branch = scf::IfOp::create(b, loc, root, false);
    {
      OpBuilder::InsertionGuard insertion(b);
      b.setInsertionPoint(branch.thenYield());
      memref::CopyOp::create(b, loc, source, copy);
    }
    if (failed(emitRegionExchange(b, loc, cluster, {{copy, 0, true}})))
      return failure();
    if (allocation != copy)
      memref::CopyOp::create(b, loc, copy, view);
  }
  if (allocation != copy)
    memref::DeallocOp::create(b, loc, copy);
  copies[arg] = {allocation, view};
  return success();
}

void TaskInputs::bind(OpBuilder &b, const TaskOpInfo &task,
                      IRMapping &local) const {
  if (copies.empty())
    return;
  // Rebuild only projections whose source changed, including both arms
  // of a select. Offsets and predicates keep their original SSA values.
  DenseMap<Value, bool> rebound;
  std::function<bool(Value)> bindView = [&](Value v) {
    if (auto it = rebound.find(v); it != rebound.end())
      return it->second;
    if (auto it = copies.find(v); it != copies.end()) {
      local.map(v, it->second.view);
      return rebound[v] = true;
    }
    bool changed = false;
    if (auto step = v.getDefiningOp<ViewLikeOpInterface>())
      changed = isContainedView(step) && bindView(step.getViewSource());
    else if (auto select = v.getDefiningOp<arith::SelectOp>()) {
      changed = bindView(select.getTrueValue());
      changed |= bindView(select.getFalseValue());
    }
    if (changed)
      b.clone(*v.getDefiningOp(), local);
    return rebound[v] = changed;
  };
  for (Value v :
       llvm::concat<const Value>(task.reads, task.capturedReads, task.writes))
    if (isa<MemRefType>(v.getType()))
      bindView(v);
}

void TaskInputs::invalidate(OpBuilder &b, Location loc,
                            ArrayRef<TaskOpInfo *> level,
                            const ScheduleGuards &guards,
                            AliasAnalysis &aliases) {
  SmallVector<Value> expired;
  for (auto &[base, copy] : copies) {
    for (auto *task : level) {
      auto conflicts = [&](Value out) {
        return !guards.provesSeparated(aliases, task->op, base, out);
      };
      if (task->touchesUnknownMemory || llvm::any_of(task->writes, conflicts) ||
          llvm::any_of(task->capturedWrites, conflicts) ||
          llvm::any_of(task->reduceTargets, conflicts)) {
        memref::DeallocOp::create(b, loc, copy.allocation);
        expired.push_back(base);
        break;
      }
    }
  }
  for (Value base : expired)
    copies.erase(base);
}

void TaskInputs::release(OpBuilder &b, Location loc) const {
  for (auto &item : copies)
    memref::DeallocOp::create(b, loc, item.second.allocation);
}

void cloneTaskBody(OpBuilder &builder, TaskOp task, IRMapping &local,
                   ScalarBindings &bindings) {
  for (auto [arg, value] : bindings.values)
    local.map(arg, value);
  Block &body = task.getBody().front();
  for (BlockArgument arg : body.getArguments())
    local.map(arg, local.lookupOrDefault(task->getOperand(arg.getArgNumber())));
  for (Operation &op : body.without_terminator())
    builder.clone(op, local);
}

// An argument pack and a captured load use the same mapped broadcast.
// Only the owner evaluates a task-only load. Never reload the buffer at a
// consumer or replace the value of an unrelated serial use.
static LogicalResult publishScalars(ScalarBindings &bindings, OpBuilder &b,
                                    Location loc, IRMapping &mapping,
                                    ArrayRef<Value> fields,
                                    Operation *load = nullptr) {
  auto type = MemRefType::get({static_cast<int64_t>(fields.size())},
                              fields.front().getType());
  Value slot = memref::AllocaOp::create(b, loc, type);
  SmallVector<Value> indices;
  for (size_t i = 0; i < fields.size(); ++i)
    indices.push_back(arith::ConstantIndexOp::create(b, loc, i));
  Value zero = arith::ConstantIntOp::create(b, loc, 0, 32);
  Value root = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq,
                                     bindings.rankNode, zero);
  auto branch = scf::IfOp::create(b, loc, root, false);
  {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(branch.thenYield());
    if (load) {
      IRMapping local = mapping;
      Value result = b.clone(*load, local)->getResult(0);
      memref::StoreOp::create(b, loc, result, slot,
                              ValueRange{indices.front()});
    } else {
      for (auto [arg, index] : llvm::zip_equal(fields, indices))
        memref::StoreOp::create(b, loc, mapping.lookup(arg), slot,
                                ValueRange{index});
    }
  }
  if (failed(emitRegionExchange(b, loc, bindings.cluster, {{slot, 0, true}})))
    return failure();
  for (auto [arg, index] : llvm::zip_equal(fields, indices)) {
    Value published = memref::LoadOp::create(b, loc, slot, ValueRange{index});
    if (load)
      mapping.map(arg, published);
    else
      bindings.values.emplace_back(arg, published);
  }
  return success();
}

LogicalResult ScalarBindings::publishArguments(OpBuilder &builder, Location loc,
                                               IRMapping &mapping) {
  llvm::MapVector<Type, SmallVector<Value>> groups;
  for (Value arg : plan.arguments)
    groups[arg.getType()].push_back(arg);
  for (const auto &group : groups)
    if (failed(publishScalars(*this, builder, loc, mapping, group.second)))
      return failure();
  return success();
}

LogicalResult ScalarBindings::cloneSerial(OpBuilder &builder, Operation &op,
                                          IRMapping &mapping) {
  if (!plan.snapshots.contains(&op)) {
    builder.clone(op, mapping);
    return success();
  }
  bool taskOnly = plan.rootLoads.contains(&op);
  if (!taskOnly)
    builder.clone(op, mapping);
  return publishScalars(*this, builder, op.getLoc(), mapping, {op.getResult(0)},
                        taskOnly ? &op : nullptr);
}

namespace {

// Returns the constant string global `name` holding `value`.
static FailureOr<LLVM::GlobalOp>
getOrCreateStringGlobal(ModuleOp module, ConversionPatternRewriter &rewriter,
                        Location loc, StringRef name, StringRef value) {
  auto type = LLVM::LLVMArrayType::get(
      IntegerType::get(rewriter.getContext(), 8), value.size());
  return getOrCreateConstantGlobal(module, rewriter, loc, name, type,
                                   rewriter.getStringAttr(value),
                                   "a constant string of the cluster's "
                                   "topology");
}

static FailureOr<Value>
createRuntimeTopology(ModuleOp module, ConversionPatternRewriter &rewriter,
                      Location loc) {
  auto devicesAttr = module->getAttrOfType<ArrayAttr>(kTargetDevicesAttrName);
  assert(devicesAttr && "ConvertDhirToMPIPass checks for the devices");

  struct NodeInfo {
    std::string nodeIdGlobalName;
    std::string archGlobalName;
    int gpuCount;
    float cost;
  };

  SmallVector<NodeInfo> nodes;

  auto ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext());

  // create LLVM structs to pass on to buildRankNodeMaps - has to mirror
  // RuntimeNode/RuntimeTopology memory layout expected by runtime library
  auto runtimeNodeTy = LLVM::LLVMStructType::getLiteral(
      rewriter.getContext(),
      {ptrTy, ptrTy, rewriter.getI32Type(), rewriter.getF32Type()});
  auto runtimeTopologyTy = LLVM::LLVMStructType::getLiteral(
      rewriter.getContext(), {rewriter.getI32Type(), ptrTy});

  int nodeIdx = 0;

  for (auto deviceAttr : devicesAttr) {
    auto targetSpec = cast<mlir::TargetDeviceSpecAttr>(deviceAttr);
    auto nodeIdAttr = getDeviceAttribute(targetSpec, "node_id");
    auto archAttr = getDeviceAttribute(targetSpec, "arch");
    auto costAttr = getDeviceAttribute(targetSpec, "cost");

    std::string nodeIdTerminated =
        cast<StringAttr>(nodeIdAttr).getValue().str();
    nodeIdTerminated.push_back('\0');

    std::string archTerminated = cast<StringAttr>(archAttr).getValue().str();
    archTerminated.push_back('\0');

    std::string nodeIdGlobalName = "__dhir_node_str_" + std::to_string(nodeIdx);
    std::string archGlobalName = "__dhir_arch_str_" + std::to_string(nodeIdx);
    // Host names and CPU architectures, for the runtime to match ranks to
    // nodes.
    if (failed(getOrCreateStringGlobal(module, rewriter, loc, nodeIdGlobalName,
                                       nodeIdTerminated)) ||
        failed(getOrCreateStringGlobal(module, rewriter, loc, archGlobalName,
                                       archTerminated)))
      return failure();

    NodeInfo info;

    info.nodeIdGlobalName = nodeIdGlobalName;
    info.archGlobalName = archGlobalName;
    // DhirDialect's verifier has checked that it is a signless integer that
    // fits the runtime's i32.
    info.gpuCount = static_cast<int>(
        *getSignlessIntValue(getDeviceAttribute(targetSpec, "gpu_count")));
    info.cost = cast<FloatAttr>(costAttr).getValueAsDouble();

    nodes.push_back(info);
    nodeIdx++;
  }

  // allocate RuntimeNode[] on the stack
  Value numNodes = rewriter.create<LLVM::ConstantOp>(
      loc, rewriter.getI64Type(), rewriter.getI64IntegerAttr(nodes.size()));
  Value nodeArray =
      rewriter.create<LLVM::AllocaOp>(loc, ptrTy, runtimeNodeTy, numNodes);

  Value zeroI64 = rewriter.create<LLVM::ConstantOp>(
      loc, rewriter.getI64Type(), rewriter.getI64IntegerAttr(0));
  Value zeroI32 = rewriter.create<LLVM::ConstantOp>(
      loc, rewriter.getI32Type(), rewriter.getI32IntegerAttr(0));
  Value oneI64 = rewriter.create<LLVM::ConstantOp>(
      loc, rewriter.getI64Type(), rewriter.getI64IntegerAttr(1));
  Value oneI32 = rewriter.create<LLVM::ConstantOp>(
      loc, rewriter.getI32Type(), rewriter.getI32IntegerAttr(1));
  Value twoI32 = rewriter.create<LLVM::ConstantOp>(
      loc, rewriter.getI32Type(), rewriter.getI32IntegerAttr(2));
  Value threeI32 = rewriter.create<LLVM::ConstantOp>(
      loc, rewriter.getI32Type(), rewriter.getI32IntegerAttr(3));

  // populate RuntimeNode entries from collected topology information
  for (size_t i = 0; i < nodes.size(); i++) {
    Value nodeIndex = rewriter.create<LLVM::ConstantOp>(
        loc, rewriter.getI64Type(), rewriter.getI64IntegerAttr(i));
    Value nodePtr = rewriter.create<LLVM::GEPOp>(
        loc, ptrTy, runtimeNodeTy, nodeArray, ValueRange{nodeIndex});
    Value nodeString = rewriter.create<LLVM::AddressOfOp>(
        loc, ptrTy, nodes[i].nodeIdGlobalName);
    Value archString =
        rewriter.create<LLVM::AddressOfOp>(loc, ptrTy, nodes[i].archGlobalName);
    Value nodeIdField = rewriter.create<LLVM::GEPOp>(
        loc, ptrTy, runtimeNodeTy, nodePtr, ValueRange{zeroI64, zeroI32});
    Value archField = rewriter.create<LLVM::GEPOp>(
        loc, ptrTy, runtimeNodeTy, nodePtr, ValueRange{zeroI64, oneI32});
    Value gpuCountField = rewriter.create<LLVM::GEPOp>(
        loc, ptrTy, runtimeNodeTy, nodePtr, ValueRange{zeroI64, twoI32});
    Value costField = rewriter.create<LLVM::GEPOp>(
        loc, ptrTy, runtimeNodeTy, nodePtr, ValueRange{zeroI64, threeI32});

    rewriter.create<LLVM::StoreOp>(loc, nodeString, nodeIdField);
    rewriter.create<LLVM::StoreOp>(loc, archString, archField);
    rewriter.create<LLVM::StoreOp>(
        loc,
        rewriter.create<LLVM::ConstantOp>(
            loc, rewriter.getI32Type(),
            rewriter.getI32IntegerAttr(nodes[i].gpuCount)),
        gpuCountField);
    rewriter.create<LLVM::StoreOp>(loc,
                                   rewriter.create<LLVM::ConstantOp>(
                                       loc, rewriter.getF32Type(),
                                       rewriter.getF32FloatAttr(nodes[i].cost)),
                                   costField);
  }

  // build RuntimeTopology pointing at the node array
  Value topology =
      rewriter.create<LLVM::AllocaOp>(loc, ptrTy, runtimeTopologyTy, oneI64);

  Value numNodesField = rewriter.create<LLVM::GEPOp>(
      loc, ptrTy, runtimeTopologyTy, topology, ValueRange{zeroI64, zeroI32});

  Value nodesField = rewriter.create<LLVM::GEPOp>(
      loc, ptrTy, runtimeTopologyTy, topology, ValueRange{zeroI64, oneI32});

  Value numNodesConst = rewriter.create<LLVM::ConstantOp>(
      loc, rewriter.getI32Type(), rewriter.getI32IntegerAttr(nodes.size()));

  rewriter.create<LLVM::StoreOp>(loc, numNodesConst, numNodesField);
  rewriter.create<LLVM::StoreOp>(loc, nodeArray, nodesField);

  return topology;
}

// The memref.alloc ops that a schedule has beside its tasks, outside any task
// loop, and the pure ops that use them (views, sizes). Emitted at the top of
// the function, all of the schedule's intermediate buffers would exist at once;
// each of these is instead emitted just before the first level, task loop or
// other op that uses it. The deallocations are scheduled in levels already.
//
// memref.alloca ops are not deferred: they stay in the function's entry block,
// as the stack is only released when the function returns and elsewhere they
// would become dynamic allocations.
class DeferredAllocations {
public:
  // Takes `op`, one of the schedule's unscheduled ops, visited in program
  // order, if it is to be emitted later.
  bool take(Operation &op) {
    if (!isa<memref::AllocOp>(op) &&
        !DependencyGraph::usesScheduledResult(op, pending))
      return false;
    pending.insert(&op);
    return true;
  }

  // Emits what `user`, or an op nested in it, needs and is not emitted yet.
  void emitFor(Operation *user, ConversionPatternRewriter &rewriter,
               IRMapping &mapping) {
    if (pending.empty())
      return;
    user->walk([&](Operation *nested) {
      for (Value operand : nested->getOperands()) {
        Operation *def = operand.getDefiningOp();
        if (!def || !pending.erase(def))
          continue;
        emitFor(def, rewriter, mapping);
        rewriter.clone(*def, mapping);
      }
    });
  }

private:
  llvm::DenseSet<Operation *> pending;
};

// Emits the communication after the tasks of `level`: what they wrote goes to
// node 0, or to every node if a later task needs it there.
static LogicalResult emitLevelCommunication(
    ConversionPatternRewriter &rewriter, Location loc,
    const ClusterValues &cluster, ArrayRef<TaskOpInfo *> level,
    const IRMapping &mapping, const VerifiedSchedule &plan,const DependencyGraph &order,
    function_ref<FailureOr<int>(dhir::TaskOp)> resolveNodeIndex) {
  SmallVector<TaskOutputRegion> regions;
  for (const TaskOpInfo *task : level) {
    // Memory ops never communicate.
    if (task->isMemoryOp)
      continue;

    auto taskOp = cast<dhir::TaskOp>(task->op);
    FailureOr<int> node = resolveNodeIndex(taskOp);
    if (failed(node))
      return failure();

    auto partAttr = taskOp->getAttrOfType<BoolAttr>("partitioned");
    bool isPartitioned = !partAttr || partAttr.getValue();
    const auto &writer = order.tasks[order.position.find(taskOp)->second];
    for (auto [index, write] : llvm::enumerate(task->writes)) {
      if (plan.lookup(writer,index).delivery == OutputDelivery::Local)
        continue;
      Value buffer = mapping.lookupOrNull(write);
      if (!buffer)
        return taskOp.emitError("task output buffer not found in mapping");
      if (isPartitioned) {
        FailureOr<Value> region =
            getTaskOutputRegion(rewriter, loc, buffer, taskOp.getOutRanges());
        if (failed(region))
          return failure();
        buffer = *region;
      }
      regions.push_back(
          {buffer, *node, plan.lookup(writer,index).delivery == OutputDelivery::EveryNode});
    }
  }
  return emitRegionExchange(rewriter, loc, cluster, regions);
}

// The branch controls collectives, so every rank votes even when a local
// descriptor is empty or its span cannot be represented. This is emitted
// after any requested MPI initialization and before rank-local work.
static Value agreeOnDisjointness(ConversionPatternRewriter &rewriter,
                                 Location loc, ValueRange buffers,
                                 Value world) {
  SmallVector<std::pair<Value, Value>> pairs;
  for (unsigned i = 0; i < buffers.size(); i += 2)
    pairs.emplace_back(buffers[i], buffers[i + 1]);
  Value valid =
      RuntimeMemoryGuards::buildDisjointOrEmptyCondition(rewriter, loc, pairs);
  auto type = MemRefType::get({1}, rewriter.getI32Type());
  // Allocate in the schedule entry, even for checks in a serial loop. A
  // blocking vote has completed before either slot can be used again.
  Value local, agreed;
  {
    OpBuilder::InsertionGuard insertion(rewriter);
    rewriter.setInsertionPointAfter(world.getDefiningOp());
    local = memref::AllocaOp::create(rewriter, loc, type);
    agreed = memref::AllocaOp::create(rewriter, loc, type);
  }
  Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value vote =
      arith::ExtUIOp::create(rewriter, loc, rewriter.getI32Type(), valid);
  memref::StoreOp::create(rewriter, loc, vote, local, ValueRange{zero});
  mpi::AllReduceOp::create(rewriter, loc, Type(), local, agreed,
                           mpi::MPI_ReductionOpEnum::MPI_MIN, world);
  Value decision =
      memref::LoadOp::create(rewriter, loc, agreed, ValueRange{zero});
  return arith::CmpIOp::create(
      rewriter, loc, arith::CmpIPredicate::ne, decision,
      arith::ConstantIntOp::create(rewriter, loc, 0, 32));
}

struct ConvertScheduleOp : public OpConversionPattern<mlir::dhir::ScheduleOp> {
  bool emitMpiInit, printOwnership;

  ConvertScheduleOp(MLIRContext *ctx, bool emitMpiInit, bool printOwnership)
      : OpConversionPattern(ctx), emitMpiInit(emitMpiInit),
        printOwnership(printOwnership) {}

  LogicalResult
  matchAndRewrite(mlir::dhir::ScheduleOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    auto scalars = verifyCollectiveControl(op);
    if (failed(scalars))
      return failure();
    auto stages = getScheduleStages(op);
    ScheduleObservations observations(op);
    Block *body = &op.getBody().front();
    if (auto guard = dyn_cast_or_null<DisjointOp>(body->getTerminator()->getPrevNode()))
      body = &guard.getDistributed().front();
    SmallVector<Operation *> roots;
    for(Operation &child : body->without_terminator())roots.push_back(&child);
    DependencyGraph order;
    if (failed(observations.import(roots, *scalars)) || failed(order.indexSchedule(op,roots,observations)))
      return failure();
    auto plan=VerifiedSchedule::build(order,op,observations,observations.regions,observations.accesses,printOwnership);
    if(failed(plan))return failure();
    std::vector<DependencyGraph> graphs(stages.size());
    for (auto [stage, graph] : llvm::zip_equal(stages, graphs)) {
      if (stage.advanced)continue;
      if (failed(graph.build(stage, observations)) || failed(graph.schedule(op)))return failure();
      graph.printDiGraph();
    }

    // Now that we have the level vectors. Let's generate code for them!

    auto loc = op.getLoc();
    auto module = op->getParentOfType<mlir::ModuleOp>();

    mlir::IRMapping mapping;

    // The schedule's verifier has checked that `inputs` describes these
    // arguments.
    auto funcType = mlir::FunctionType::get(
        rewriter.getContext(), op.getBody().front().getArgumentTypes(), {});
    auto func = rewriter.create<mlir::func::FuncOp>(loc, op.getScheduleName(),
                                                    funcType);
    // The attributes std-to-dhir kept of the function the schedule came from.
    if (DictionaryAttr funcAttrs = op.getFuncAttrsAttr())
      for (NamedAttribute attr : funcAttrs)
        func->setAttr(attr.getName(), attr.getValue());
    for (auto [index, input] : llvm::enumerate(op.getInputs()))
      if (auto argAttrs = dyn_cast_or_null<DictionaryAttr>(
              cast<DictionaryAttr>(input).get("attrs")))
        func.setArgAttrs(index, argAttrs);

    Block *block = func.addEntryBlock();

    for (const auto &arg :
         llvm::enumerate(op.getRegion().getBlocks().front().getArguments())) {
      mapping.map(arg.value(), block->getArgument(arg.index()));
    }

    rewriter.setInsertionPointToEnd(block);

    // MPI Boilerplate
    auto retVal = mlir::mpi::RetvalType::get(rewriter.getContext());
    if (emitMpiInit)
      rewriter.create<mlir::mpi::InitOp>(loc, retVal);
    auto comm = rewriter.create<mlir::mpi::CommWorldOp>(
        loc, mlir::mpi::CommType::get(rewriter.getContext()));
    auto rank = rewriter.create<mpi::CommRankOp>(loc, rewriter.getI32Type(),
                                                 comm->getResult(0));
    FailureOr<Value> topologyOr = createRuntimeTopology(module, rewriter, loc);
    if (failed(topologyOr))
      return failure();
    Value topology = *topologyOr;

    auto devicesAttr = module->getAttrOfType<ArrayAttr>(kTargetDevicesAttrName);
    int numNodes = devicesAttr.size();

    auto mapType = MemRefType::get({numNodes}, rewriter.getI32Type());

    // rank-node mapping tables, filled in by the runtime; on the stack, so
    // that they are freed when the schedule returns
    Value rankToNodeMap = rewriter.create<memref::AllocaOp>(loc, mapType);
    Value nodeToRankMap = rewriter.create<memref::AllocaOp>(loc, mapType);

    auto ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext());

    // extract aligned pointers so we can pass raw pointers instead of a memref
    // descriptor to the runtime function
    Value rankMapIdxPtr =
        rewriter.create<memref::ExtractAlignedPointerAsIndexOp>(loc,
                                                                rankToNodeMap);
    Value nodeMapIdxPtr =
        rewriter.create<memref::ExtractAlignedPointerAsIndexOp>(loc,
                                                                nodeToRankMap);

    Value rankMapI64 = rewriter.create<arith::IndexCastOp>(
        loc, rewriter.getI64Type(), rankMapIdxPtr);
    Value nodeMapI64 = rewriter.create<arith::IndexCastOp>(
        loc, rewriter.getI64Type(), nodeMapIdxPtr);

    Value rankMapPtr =
        rewriter.create<LLVM::IntToPtrOp>(loc, ptrTy, rankMapI64);
    Value nodeMapPtr =
        rewriter.create<LLVM::IntToPtrOp>(loc, ptrTy, nodeMapI64);

    // libs/runtimeHardwareMapping.cc
    FailureOr<func::FuncOp> runtimeFunc = getOrDeclareRuntimeFunction(
        module, rewriter, loc, "buildRankNodeMaps",
        rewriter.getFunctionType({ptrTy, ptrTy, ptrTy}, {}));
    if (failed(runtimeFunc))
      return failure();

    // emit a call to the runtime function buildRankNodeMaps
    rewriter.create<func::CallOp>(loc, *runtimeFunc,
                                  ValueRange{topology, rankMapPtr, nodeMapPtr});

    Value rankIndex = rewriter.create<arith::IndexCastOp>(
        loc, rewriter.getIndexType(), rank.getResult(0));
    Value rankNode = rewriter.create<memref::LoadOp>(loc, rankToNodeMap,
                                                     ValueRange{rankIndex});

    ClusterValues cluster{module,        comm->getResult(0), rank.getResult(0),
                          nodeToRankMap, nodeMapPtr,         numNodes};

    ScalarBindings bindings{*scalars, cluster, rankNode, {}};
    if (failed(bindings.publishArguments(rewriter, loc, mapping)))
      return failure();

    // we take target device information from the taskOp rather than relying on
    // ordering in the DLTI attributes
    DenseMap<Attribute, int> deviceToIndex;

    for (auto [idx, dev] : llvm::enumerate(devicesAttr))
      deviceToIndex[dev] = idx;

    auto resolveNodeIndex = [&](dhir::TaskOp taskOp) -> FailureOr<int> {
      auto devIt = deviceToIndex.find(taskOp.getTarget());
      if (devIt == deviceToIndex.end())
        return taskOp.emitError(
            "task target device not found in dhir.target_devices");
      return devIt->second;
    };

    DeferredAllocations deferred;
    // Lowers the tasks and memory ops of a stage at the insertion point.
    auto emitLevels = [&](DependencyGraph &graph, TaskInputs *invariants,
                          const DenseSet<Value> &supplied) -> LogicalResult {
      TaskInputs inputs;
      AliasAnalysis aliases(op);
      DHIR_DEPGRAPH_LOG(llvm::errs()
                        << "Size: " << graph.levels.size() << "\n");
      for (const std::vector<size_t> &levelIndices : graph.levels) {
        std::vector<TaskOpInfo *> level = graph.tasksAt(levelIndices);

        // The ops of a level are independent of each other: free buffers before
        // allocating the ones this level is the first to use.
        auto isDealloc = [](TaskOpInfo *task) {
          return isa<memref::DeallocOp>(task->op);
        };
        std::stable_partition(level.begin(), level.end(), isDealloc);
        for (auto task : level) {
          // Outside every rank's scf.if, so that later levels can use it.
          deferred.emitFor(task->op, rewriter, mapping);
          if (isDealloc(task))
            rewriter.clone(*task->op, mapping);
        }

        if (failed(inputs.prepare(rewriter, cluster, rankNode, mapping,
                                  observations, graph.guards, level, supplied)))
          return failure();
        for (auto task : level) {
          if (isDealloc(task))
            continue;

          // Run non-task memory ops unconditionally on every node in scheduled
          // level order.
          if (task->isMemoryOp) {
            if (failed(bindings.cloneSerial(rewriter, *task->op, mapping)))
              return failure();
            continue;
          }

          auto taskOp = cast<dhir::TaskOp>(task->op);
          auto nodeIdxOr = resolveNodeIndex(taskOp);
          if (failed(nodeIdxOr))
            return failure();
          int targetNodeIdx = *nodeIdxOr;

          // Only outputs are communicated: the other nodes would silently keep
          // the old contents.
          if (devicesAttr.size() > 1 && !task->capturedWrites.empty())
            return taskOp.emitError("task writes a buffer of type ")
                   << task->capturedWrites.front().getType()
                   << " that is not one of its outputs, so the other nodes "
                      "would not receive it";

          auto targetNode =
              rewriter.create<arith::ConstantIntOp>(loc, targetNodeIdx, 32);
          Value cond = rewriter.create<arith::CmpIOp>(loc, rewriter.getI1Type(),
                                                      arith::CmpIPredicate::eq,
                                                      rankNode, targetNode);
          const DevicePlan *device =
              plan->device(task->op);
          if (Value hasWork = makeHasWork(rewriter, loc, device, mapping))
            cond = rewriter.create<arith::AndIOp>(loc, cond, hasWork);

          LogicalResult staged = success();
          auto rankIf = rewriter.create<mlir::scf::IfOp>(
              loc, cond, [&](OpBuilder &ifbuilder, Location loc) {
                IRMapping rankMapping = mapping;
                if (targetNodeIdx) {
                  if (invariants)
                    invariants->bind(ifbuilder, *task, rankMapping);
                  inputs.bind(ifbuilder, *task, rankMapping);
                }
                IRMapping host = rankMapping;
                DeviceScope scope;
                if (device) {
                  staged = scope.stage(ifbuilder, loc, *device, rankMapping);
                  if (failed(staged)) {
                    scf::YieldOp::create(ifbuilder, loc);
                    return;
                  }
                }
                cloneTaskBody(ifbuilder, taskOp, rankMapping, bindings);
                if (device)
                  scope.finish(ifbuilder, loc, *device);
                for (Value output : task->writes) {
                  Value from = host.lookup(output), to = mapping.lookup(output);
                  if (from == to)
                    continue;
                  auto part = taskOp->getAttrOfType<BoolAttr>("partitioned");
                  if (!part || part.getValue()) {
                    auto source = getTaskOutputRegion(ifbuilder, loc, from,
                                                      taskOp.getOutRanges());
                    auto dest = getTaskOutputRegion(ifbuilder, loc, to,
                                                    taskOp.getOutRanges());
                    if (failed(source) || failed(dest))
                      continue; // Diagnosed by emitLevelCommunication.
                    from = *source;
                    to = *dest;
                  }
                  memref::CopyOp::create(ifbuilder, loc, from, to);
                }

                ifbuilder.create<mlir::scf::YieldOp>(loc);
              });
          if (failed(staged))
            return failure();
          if (!task->isGPU() && taskOp->getParentOfType<DisjointOp>())
            rankIf->setAttr("dhir.local_cpu_region", rewriter.getUnitAttr());
        }

        inputs.invalidate(rewriter, loc, level, graph.guards, aliases);
        if (failed(emitLevelCommunication(rewriter, loc, cluster, level,
                                          mapping, *plan, order,
                                          resolveNodeIndex)))
          return failure();
      }
      inputs.release(rewriter, loc);
      return success();
    };

    // A stage without a task loop. First its ops without memory effects,
    // memref.alloca ops included; then the levels, which hold the tasks and the
    // ops with memory effects. Allocations and what uses them wait for the
    // first level that needs them. An alloca is in a level only if its size
    // comes from an op that is, and it is outside every rank's scf.if there
    // too.
    auto emitStraightLine = [&](const ScheduleStage &stage,
                                DependencyGraph &graph) -> LogicalResult {
      // A stage without tasks beside task loops: every node runs its ops as
      // they are.
      if (stages.size() > 1 && !stage.hasTasks()) {
        for (Operation *o : stage.ops) {
          deferred.emitFor(o, rewriter, mapping);
          if (failed(bindings.cloneSerial(rewriter, *o, mapping)))
            return failure();
        }
        return success();
      }
      llvm::DenseSet<Operation *> scheduled;
      for (const TaskOpInfo &info : graph.tasks)
        scheduled.insert(info.op);
      for (Operation *o : stage.ops)
        if (!scheduled.contains(o) && !deferred.take(*o) &&
            failed(bindings.cloneSerial(rewriter, *o, mapping)))
          return failure();
      return emitLevels(graph, nullptr, {});
    };

    // A task loop. In each iteration, the ops of its body (subviews, constants,
    // allocations, ...) come before the tasks, except those from the first one
    // with memory effects after the last task on, which come after the last
    // level.
    auto emitTaskLoop = [&](scf::ForOp loop,
                            DependencyGraph &graph) -> LogicalResult {
      // In the loop, a buffer would be another one in each iteration.
      deferred.emitFor(loop, rewriter, mapping);
      TaskInputs invariants;
      DenseSet<Value> supplied;
      Value active;
      for (auto &task : graph.tasks) {
        if (task.isMemoryOp)
          continue;
        auto needed = observations.entryInputs(task, graph.guards);
        if (failed(needed))
          return failure();
        for (Value field : *needed) {
          if (!observations.loopInvariant(field, loop, graph.guards) ||
              !supplied.insert(field).second)
            continue;
          if (!active)
            active = arith::CmpIOp::create(
                rewriter, loc,
                loop.getUnsignedCmp() ? arith::CmpIPredicate::ult
                                      : arith::CmpIPredicate::slt,
                mapping.lookupOrDefault(loop.getLowerBound()),
                mapping.lookupOrDefault(loop.getUpperBound()));
          if (failed(invariants.snapshot(rewriter, loc, cluster, rankNode,
                                         mapping, field, active)))
            return failure();
        }
      }
      auto newLoop =
          scf::ForOp::create(rewriter, loop.getLoc(),
                             mapping.lookupOrDefault(loop.getLowerBound()),
                             mapping.lookupOrDefault(loop.getUpperBound()),
                             mapping.lookupOrDefault(loop.getStep()),
                             ValueRange{}, nullptr, loop.getUnsignedCmp());
      mapping.map(loop.getInductionVar(), newLoop.getInductionVar());

      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(newLoop.getBody()->getTerminator());
      for (Operation &o : loop.getBody()->without_terminator())
        if (!isa<dhir::TaskOp>(o) && !graph.inLoopEpilogue(&o))
          rewriter.clone(o, mapping);
      if (failed(emitLevels(graph, &invariants, supplied)))
        return failure();
      for (Operation &o : loop.getBody()->without_terminator())
        if (graph.inLoopEpilogue(&o))
          rewriter.clone(o, mapping);
      rewriter.setInsertionPointAfter(newLoop);
      invariants.release(rewriter, loc);
      return success();
    };

    {
      OpBuilder::InsertionGuard insertion(rewriter);
      Block &entry = op.getBody().front();
      if (auto check = dyn_cast_or_null<DisjointOp>(
              entry.getTerminator()->getPrevNode())) {
        for (Operation &constant :
             llvm::make_range(entry.begin(), check->getIterator()))
          rewriter.clone(constant, mapping);
        SmallVector<Value> buffers;
        for (Value buffer : check.getBuffers())
          buffers.push_back(mapping.lookup(buffer));
        Value decision = agreeOnDisjointness(rewriter, check.getLoc(), buffers,
                                             cluster.comm);
        auto version =
            scf::IfOp::create(rewriter, loc, decision, /*withElseRegion=*/true);
        rewriter.setInsertionPoint(version.elseYield());
        IRMapping ordered = mapping;
        for (Operation &child : check.getOrdered().front().without_terminator())
          rewriter.clone(child, ordered);
        rewriter.setInsertionPoint(version.thenYield());
      }
      for (auto [stage, graph] : llvm::zip_equal(stages, graphs)) {
        if (stage.advanced) {
          for (Operation *member : stage.ops)
            deferred.emitFor(member, rewriter, mapping);
          if (failed(emitShardSchedule(op, stage, observations,*plan,order, rewriter,
                                       mapping, cluster, rankNode,
                                       printOwnership, bindings)))
            return failure();
        } else if (failed(stage.taskLoop ? emitTaskLoop(stage.taskLoop, graph)
                                         : emitStraightLine(stage, graph)))
          return failure();
      }
    }

    // Both cloned source votes and graph votes now use the mapped descriptors
    // and the schedule's communicator. Keep each at its original control site.
    {
      OpBuilder::InsertionGuard insertion(rewriter);
      func.walk([&](AllDisjointOp check) {
        rewriter.setInsertionPoint(check);
        Value decision = agreeOnDisjointness(rewriter, check.getLoc(),
                                             check.getBuffers(), cluster.comm);
        rewriter.replaceOp(check, decision);
      });
    }

    // The final barrier. The results do not need it, but without it a rank that
    // only sends could run any number of calls ahead of node 0's, which would
    // have to buffer its messages.
    rewriter.create<mpi::Barrier>(loc, retVal, comm->getResult(0));
    rewriter.create<func::ReturnOp>(loc);
    rewriter.eraseOp(op);

    return success();
  }
};

// Report call sites while MPI operands still have their memref types.
// A site inside a loop or a guard does not imply a fixed execution count.
static void reportCommunication(ModuleOp module) {
  module.walk([](Operation *op) {
    StringRef name = op->getName().getStringRef();
    if (auto call = dyn_cast<func::CallOp>(op)) {
      name = call.getCallee();
      if (!name.starts_with("dhir_comm_") ||
          name == "dhir_comm_check_contiguous")
        return;
    } else if (!isa<mpi::SendOp, mpi::RecvOp, mpi::Barrier, mpi::AllReduceOp,
                    mpi::AllGatherOp, mpi::ReduceScatterBlockOp>(op))
      return;
    auto &os = llvm::errs();
    os << "[comm] " << name << " elements=";
    if (isa<mpi::Barrier>(op))
      os << 0;
    else if (auto type = dyn_cast<MemRefType>(op->getOperand(0).getType());
             type && type.hasStaticShape())
      os << type.getNumElements();
    else
      os << "unknown";
    if (op->getParentOfType<scf::ForOp>() ||
        op->getParentOfType<scf::WhileOp>())
      os << " repeated";
    if (op->getParentOfType<scf::IfOp>())
      os << " conditional";
    os << "\n";
  });
}

struct ConvertDhirToMPIPass
    : public mlir::dhir::impl::ConvertDhirToMPIPassBase<ConvertDhirToMPIPass> {
  using ConvertDhirToMPIPassBase::ConvertDhirToMPIPassBase;

  void runOnOperation() override {
    mlir::MLIRContext *context = &getContext();

    ModuleOp module = getOperation();

    ConversionTarget target(getContext());
    target.addLegalDialect<mlir::scf::SCFDialect>();
    target.addLegalDialect<mlir::memref::MemRefDialect>();
    target.addLegalDialect<mlir::arith::ArithDialect>();
    target.addLegalDialect<mlir::LLVM::LLVMDialect>();
    target.addLegalDialect<mlir::func::FuncDialect>();
    target.addLegalDialect<mlir::mpi::MPIDialect>();
    target.addLegalDialect<mlir::affine::AffineDialect>();
    target.addLegalDialect<mlir::omp::OpenMPDialect>();
    target.addLegalDialect<mlir::gpu::GPUDialect>();
    target.addLegalDialect<mlir::math::MathDialect>();
    target.addLegalDialect<mlir::cf::ControlFlowDialect>();

    // From an LLVM descriptor (getIdentityLayoutView in gpuStaging.cc).
    target.addLegalOp<UnrealizedConversionCastOp>();

    target.addIllegalOp<dhir::ScheduleOp, dhir::AllDisjointOp>();

    // Only dhir.schedule is lowered, so a DHIR op outside one would be left
    // behind.
    auto reportOutsideSchedule = [](Operation *op) {
      if (isa<dhir::ScheduleOp>(op))
        return WalkResult::skip();
      if (!isa_and_nonnull<dhir::DhirDialect>(op->getDialect()))
        return WalkResult::advance();
      mlir::emitError(op->getLoc())
          << "'" << op->getName()
          << "' is not in a dhir.schedule, which is all convert-dhir-to-mpi "
             "lowers (run convert-std-to-dhir first)";
      return WalkResult::interrupt();
    };
    WalkResult outsideSchedule =
        module.walk<WalkOrder::PreOrder>(reportOutsideSchedule);
    if (outsideSchedule.wasInterrupted())
      return signalPassFailure();

    // ConvertScheduleOp reads the cluster's devices from the module, which
    // dhir-attach-topology puts there; DhirDialect's verifier has checked them.
    WalkResult topology = module.walk([](dhir::ScheduleOp schedule) {
      if (schedule->getParentOfType<ModuleOp>()->hasAttr(
              kTargetDevicesAttrName))
        return WalkResult::advance();
      mlir::emitError(schedule.getLoc())
          << "lowering to MPI needs the cluster's devices in "
          << kTargetDevicesAttrName
          << " on the module (run dhir-attach-topology first)";
      return WalkResult::interrupt();
    });
    if (topology.wasInterrupted())
      return signalPassFailure();

    // A task loop is rebuilt without iter_args, so loop-carried values would be
    // left referring to the erased loop.
    WalkResult carried = module.walk([](dhir::ScheduleOp schedule) {
      for (const ScheduleStage &stage : getScheduleStages(schedule)) {
        scf::ForOp taskLoop = stage.taskLoop;
        if (!taskLoop || taskLoop.getNumRegionIterArgs() == 0)
          continue;
        // The recursive CPU emitter maps every iter_arg, result and yield.
        // The direct task-loop emitter only maps the induction variable.
        if (!taskLoop
                 .walk([](TaskOp task) {
                   return task->hasAttr("shardGroup") ? WalkResult::advance()
                                                      : WalkResult::interrupt();
                 })
                 .wasInterrupted())
          continue;
        taskLoop.emitOpError()
            << "is the task loop of a dhir.schedule and carries values "
               "(iter_args), which convert-dhir-to-mpi does not support";
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (carried.wasInterrupted())
      return signalPassFailure();

    // Each schedule becomes a function of its name, which must therefore be
    // the name of no other schedule or symbol.
    llvm::StringMap<dhir::ScheduleOp> scheduleNames;
    WalkResult nameClash = module.walk([&](dhir::ScheduleOp schedule) {
      StringRef name = schedule.getScheduleName();
      auto [it, inserted] = scheduleNames.try_emplace(name, schedule);
      if (!inserted) {
        InFlightDiagnostic diag = mlir::emitError(schedule.getLoc())
                                  << "another dhir.schedule is named '" << name
                                  << "', so they would lower to two functions "
                                     "of one name";
        diag.attachNote(it->second.getLoc()) << "the other schedule";
        return WalkResult::interrupt();
      }
      if (Operation *symbol = SymbolTable::lookupSymbolIn(module, name)) {
        InFlightDiagnostic diag =
            mlir::emitError(schedule.getLoc())
            << "dhir.schedule '" << name
            << "' would lower to a function of the name of an existing '"
            << symbol->getName() << "'";
        diag.attachNote(symbol->getLoc()) << "the existing symbol";
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (nameClash.wasInterrupted())
      return signalPassFailure();

    RewritePatternSet patterns(context);
    patterns.add<ConvertScheduleOp>(context, emitMpiInit, printOwnership);

    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      return signalPassFailure();
    }
    if (commReport)
      reportCommunication(module);
  }
};

} // namespace
} // namespace dhir
} // namespace mlir

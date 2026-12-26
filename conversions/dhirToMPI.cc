#include "conversions/dhirToMPI.h"
#include "conversions/emitSchedule.h"

#include "analysis/depGraph.h"
#include "analysis/ownershipPlan.h"
#include "analysis/accessProof.h"
#include "analysis/bodyWrites.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "analysis/scheduleObservations.h"
#include "analysis/collectiveControl.h"
#include "mlir/IR/Verifier.h"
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
    if (failed(emitRegionExchange(b, loc, cluster, {copy, 0, true})))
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

void TaskInputs::release(OpBuilder &b, Location loc, Value field) {
  memref::DeallocOp::create(b, loc, copies.find(field)->second.allocation);
  copies.erase(field);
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
  if (failed(emitRegionExchange(b, loc, bindings.cluster, {slot, 0, true})))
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
  const DenseSet<Value> &unescapedGlobals;

  ConvertScheduleOp(MLIRContext *ctx, bool emitMpiInit, bool printOwnership,
                    const DenseSet<Value> &unescapedGlobals)
      : OpConversionPattern(ctx), emitMpiInit(emitMpiInit),
        printOwnership(printOwnership), unescapedGlobals(unescapedGlobals) {}

  LogicalResult
  matchAndRewrite(mlir::dhir::ScheduleOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    auto scalars = verifyCollectiveControl(op);
    if (failed(scalars))
      return failure();
    ScheduleObservations observations(op, unescapedGlobals);
    Block *body = &op.getBody().front();
    if (auto guard =
            dyn_cast_or_null<DisjointOp>(body->getTerminator()->getPrevNode()))
      body = &guard.getDistributed().front();
    SmallVector<Operation *> roots;
    for (Operation &child : body->without_terminator())
      roots.push_back(&child);
    DependencyGraph order;
    if (failed(observations.import(roots, *scalars)) ||
        failed(order.indexSchedule(op, roots, observations)))
      return failure();
    auto plan =
        VerifiedSchedule::build(order, op, observations, observations.regions,
                                observations.accesses, printOwnership);
    if (failed(plan))
      return failure();
    order.printDiGraph();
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
      if (failed(emitSchedule(*body, observations, *plan, order, rewriter,
                              mapping, cluster, rankNode, printOwnership,
                              bindings)))
        return failure();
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

    // Runtime declarations and globals are shared by all schedules. Commit
    // them together only after the whole replacement module verifies.
    OwningOpRef<ModuleOp> scratch = getOperation().clone();
    ModuleOp module = *scratch;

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
    // Analyze source escapes once. Address extraction for MPI in a previously
    // emitted function must not change the facts for another schedule.
    DenseSet<Value> unescapedGlobals;
    DenseMap<Operation *, bool> privateStorage;
    module.walk([&](memref::GetGlobalOp get) {
      auto global = SymbolTable::lookupNearestSymbolFrom<memref::GlobalOp>(
          get, get.getNameAttr());
      if (!global || global.getConstant() || !global.isPrivate())
        return;
      auto [it, first] = privateStorage.try_emplace(global, false);
      if (first)
        it->second = isUnescapedGlobal(get);
      if (it->second)
        unescapedGlobals.insert(get);
    });
    patterns.add<ConvertScheduleOp>(context, emitMpiInit, printOwnership,
                                    unescapedGlobals);

    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      return signalPassFailure();
    }
    if (failed(verify(module)))
      return signalPassFailure();
    if (commReport)
      reportCommunication(module);
    getOperation().getBodyRegion().takeBody(module.getBodyRegion());
  }
};

} // namespace
} // namespace dhir
} // namespace mlir

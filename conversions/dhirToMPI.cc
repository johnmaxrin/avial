#include "conversions/dhirToMPI.h"

#include "analysis/depGraph.h"
#include "conversions/gpuStaging.h"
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
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Transforms/DialectConversion.h"

#include <algorithm>
#include <string>
#include <vector>

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_CONVERTDHIRTOMPIPASS
#include "dialect/Passes.h.inc"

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
  explicit DeferredAllocations(GpuMemory &gpuMemory) : gpuMemory(gpuMemory) {}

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
        gpuMemory.cloneHostOp(rewriter, *def, mapping);
      }
    });
  }

private:
  GpuMemory &gpuMemory;
  llvm::DenseSet<Operation *> pending;
};

// Whether `list`, one of a task's lists of outputs, has output `index`.
static bool isInList(Attribute list, size_t index) {
  return list && llvm::is_contained(cast<DenseI64ArrayAttr>(list).asArrayRef(),
                                    static_cast<int64_t>(index));
}

// Whether every node gets output `index` of `task`, not only node 0.
static bool goesToAllNodes(dhir::TaskOp task, size_t index) {
  auto broadcast = task->getAttrOfType<BoolAttr>("needBroadcast");
  return (broadcast && broadcast.getValue()) ||
         isInList(task.getBroadcastOutputsAttr(), index);
}

// Emits the communication after the tasks of `level`: what they wrote goes to
// node 0, or to every node if a later task needs it there, and the rows that a
// task sends to single nodes go there. In a task loop (`inLoop`), outputs in
// deferredOutputs wait for emitDeferredCommunication.
static LogicalResult emitLevelCommunication(
    ConversionPatternRewriter &rewriter, Location loc,
    const ClusterValues &cluster, GpuMemory &gpuMemory, Value rankNode,
    ArrayRef<TaskOpInfo *> level, const IRMapping &mapping, bool inLoop,
    function_ref<FailureOr<int>(dhir::TaskOp)> resolveNodeIndex) {
  SmallVector<TaskOutputRegion> regions;
  SmallVector<RowTransfer> rows;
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
    auto waits = [&](size_t index) {
      return inLoop && isInList(taskOp.getDeferredOutputsAttr(), index);
    };

    // The region the task wrote of each of its outputs, in output order. Every
    // one is communicated, except those of which each node has what it needs.
    for (auto [index, write] : llvm::enumerate(task->writes)) {
      if (isInList(taskOp.getLocalOutputsAttr(), index) || waits(index))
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
      regions.push_back({buffer, *node, goesToAllNodes(taskOp, index)});
    }

    auto sendRows =
        cast_or_null<DenseI64ArrayAttr>(Attribute(taskOp.getSendRowsAttr()));
    ArrayRef<int64_t> messages =
        sendRows ? sendRows.asArrayRef() : ArrayRef<int64_t>();
    for (; !messages.empty(); messages = messages.drop_front(4)) {
      int64_t index = messages[0];
      // Every node gets all of the output already.
      if (goesToAllNodes(taskOp, index) && !waits(index) &&
          !isInList(taskOp.getLocalOutputsAttr(), index))
        continue;
      if (messages[1] >= cluster.numNodes)
        return taskOp.emitError("sends rows to node ")
               << messages[1] << ", but the cluster has " << cluster.numNodes
               << " nodes";
      rows.push_back({mapping.lookupOrDefault(taskOp.getActualBuffer()[index]),
                      *node, static_cast<int>(messages[1]), messages[2],
                      messages[3]});
    }
  }
  if (failed(emitRegionExchange(
          rewriter, loc, cluster, regions, [&](const TaskOutputRegion &region) {
            gpuMemory.beforeExchange(rewriter, loc, region.buffer, region.node,
                                     rankNode, region.toAllNodes);
          })))
    return failure();
  return emitRowExchange(rewriter, loc, cluster, rows,
                         [&](const RowTransfer &transfer, Value view) {
                           gpuMemory.beforeSend(rewriter, loc, view,
                                                transfer.from, transfer.to,
                                                rankNode);
                         });
}

// Emits the communication of the outputs that the tasks of `loop`, a task loop,
// have in deferredOutputs, after `newLoop`, which was emitted for it. If the
// loop had no iteration, nobody wrote them, and what the other nodes have may
// be older than what node 0 has.
static LogicalResult emitDeferredCommunication(
    ConversionPatternRewriter &rewriter, Location loc,
    const ClusterValues &cluster, GpuMemory &gpuMemory, Value rankNode,
    scf::ForOp loop, scf::ForOp newLoop, const DependencyGraph &graph,
    const IRMapping &mapping,
    function_ref<FailureOr<int>(dhir::TaskOp)> resolveNodeIndex) {
  struct Deferred {
    dhir::TaskOp task;
    size_t index;
    int node;
  };
  SmallVector<Deferred> outputs;
  for (const std::vector<size_t> &level : graph.levels) {
    for (size_t taskIndex : level) {
      auto task = dyn_cast<dhir::TaskOp>(graph.tasks[taskIndex].op);
      if (!task)
        continue;
      for (size_t index = 0; index < task.getOutputs().size(); ++index) {
        if (!isInList(task.getDeferredOutputsAttr(), index))
          continue;
        Value buffer = task.getActualBuffer()[index];
        if (loop->isAncestor(buffer.getParentRegion()->getParentOp()) ||
            cast<MemRefType>(buffer.getType()).getRank() == 0)
          return task.emitError("has output ")
                 << index
                 << " in 'deferredOutputs', but its 'actualBuffer' has no rows "
                    "or is defined in the loop";
        FailureOr<int> node = resolveNodeIndex(task);
        if (failed(node))
          return failure();
        outputs.push_back({task, index, *node});
      }
    }
  }
  if (outputs.empty() || cluster.numNodes == 1)
    return success();

  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointAfter(newLoop);
  std::optional<int64_t> lb = getConstantIntValue(newLoop.getLowerBound());
  std::optional<int64_t> ub = getConstantIntValue(newLoop.getUpperBound());
  if (!lb || !ub || *lb >= *ub) {
    Value runs = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                                newLoop.getLowerBound(),
                                                newLoop.getUpperBound());
    auto ifOp = rewriter.create<scf::IfOp>(loc, runs, /*withElseRegion=*/false);
    rewriter.setInsertionPoint(ifOp.thenBlock()->getTerminator());
  }

  SmallVector<TaskOutputRegion> regions;
  for (const Deferred &output : outputs) {
    dhir::TaskOp task = output.task;
    ArrayRef<int64_t> range = task.getOutRanges();
    FailureOr<Value> region =
        getRowsOf(rewriter, loc,
                  mapping.lookupOrDefault(task.getActualBuffer()[output.index]),
                  range[0], range[1]);
    if (failed(region))
      return failure();
    regions.push_back(
        {*region, output.node, goesToAllNodes(task, output.index)});
  }
  return emitRegionExchange(
      rewriter, loc, cluster, regions, [&](const TaskOutputRegion &region) {
        gpuMemory.beforeExchange(rewriter, loc, region.buffer, region.node,
                                 rankNode, region.toAllNodes);
      });
}

struct ConvertScheduleOp : public OpConversionPattern<mlir::dhir::ScheduleOp> {
  bool emitMpiInit;

  ConvertScheduleOp(MLIRContext *ctx, bool emitMpiInit = false)
      : OpConversionPattern(ctx), emitMpiInit(emitMpiInit) {}

  LogicalResult
  matchAndRewrite(mlir::dhir::ScheduleOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    // Do the dependence analysis.
    SmallVector<ScheduleStage> stages = getScheduleStages(op);
    std::vector<DependencyGraph> graphs(stages.size());
    for (auto [stage, graph] : llvm::zip_equal(stages, graphs)) {
      if (failed(graph.build(stage)))
        return failure();
      graph.printDiGraph();
      if (failed(graph.schedule(op)))
        return failure();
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

    bool hasGpuTask = llvm::any_of(graphs, [](const DependencyGraph &graph) {
      return llvm::any_of(graph.tasks, [](const TaskOpInfo &task) {
        return !task.isMemoryOp && task.isGPU();
      });
    });
    GpuMemory gpuMemory(module, hasGpuTask, rankNode);
    DeferredAllocations deferred(gpuMemory);
    // Lowers the tasks and memory ops of a stage at the insertion point.
    auto emitLevels = [&](DependencyGraph &graph,
                          bool inLoop) -> LogicalResult {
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
            gpuMemory.cloneHostOp(rewriter, *task->op, mapping);
        }

        for (auto task : level) {
          if (isDealloc(task))
            continue;

          // Run non-task memory ops unconditionally on every node in scheduled
          // level order.
          if (task->isMemoryOp) {
            gpuMemory.cloneHostOp(rewriter, *task->op, mapping);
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
          if (Value hasWork = makeHasWork(rewriter, loc, *task, mapping))
            cond = rewriter.create<arith::AndIOp>(loc, cond, hasWork);

          rewriter.create<mlir::scf::IfOp>(
              loc, cond, [&](OpBuilder &ifbuilder, Location loc) {
                auto emitBody = [&](IRMapping &rankMapping) {
                  Block &taskBlock = task->op->getRegion(0).front();
                  // The body's arguments, if it has any, stand for the task's
                  // inputs and outputs (on a GPU node, for their device
                  // copies).
                  for (BlockArgument arg : taskBlock.getArguments())
                    rankMapping.map(
                        arg, rankMapping.lookupOrDefault(
                                 taskOp->getOperand(arg.getArgNumber())));
                  for (Operation &op : taskBlock)
                    if (!isa<dhir::YieldOp>(op))
                      ifbuilder.clone(op, rankMapping);
                };
                if (task->isGPU()) {
                  gpuMemory.emitGpuTask(ifbuilder, loc, *task, mapping,
                                        emitBody);
                } else {
                  gpuMemory.beforeCpuTask(ifbuilder, loc, *task, mapping);
                  IRMapping rankMapping = mapping;
                  emitBody(rankMapping);
                }
                ifbuilder.create<mlir::scf::YieldOp>(loc);
              });
        }

        if (failed(emitLevelCommunication(rewriter, loc, cluster, gpuMemory,
                                          rankNode, level, mapping, inLoop,
                                          resolveNodeIndex)))
          return failure();
      }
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
          gpuMemory.cloneHostOp(rewriter, *o, mapping);
        }
        return success();
      }
      llvm::DenseSet<Operation *> scheduled;
      for (const TaskOpInfo &info : graph.tasks)
        scheduled.insert(info.op);
      for (Operation *o : stage.ops)
        if (!scheduled.contains(o) && !deferred.take(*o))
          gpuMemory.cloneHostOp(rewriter, *o, mapping);
      return emitLevels(graph, /*inLoop=*/false);
    };

    // A task loop. In each iteration, the ops of its body (subviews, constants,
    // allocations, ...) come before the tasks, except those from the first one
    // with memory effects after the last task on, which come after the last
    // level. After the loop, node 0 or every node gets the outputs that waited
    // for its end.
    auto emitTaskLoop = [&](scf::ForOp loop,
                            DependencyGraph &graph) -> LogicalResult {
      // In the loop, a buffer would be another one in each iteration.
      deferred.emitFor(loop, rewriter, mapping);
      auto newLoop = rewriter.create<scf::ForOp>(
          loc, mapping.lookupOrDefault(loop.getLowerBound()),
          mapping.lookupOrDefault(loop.getUpperBound()),
          mapping.lookupOrDefault(loop.getStep()));
      mapping.map(loop.getInductionVar(), newLoop.getInductionVar());

      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(newLoop.getBody()->getTerminator());
      for (Operation &o : loop.getBody()->without_terminator())
        if (!isa<dhir::TaskOp>(o) && !graph.inLoopEpilogue(&o))
          gpuMemory.cloneHostOp(rewriter, o, mapping);
      if (failed(emitLevels(graph, /*inLoop=*/true)))
        return failure();
      for (Operation &o : loop.getBody()->without_terminator())
        if (graph.inLoopEpilogue(&o))
          gpuMemory.cloneHostOp(rewriter, o, mapping);
      return emitDeferredCommunication(rewriter, loc, cluster, gpuMemory,
                                       rankNode, loop, newLoop, graph, mapping,
                                       resolveNodeIndex);
    };

    for (auto [stage, graph] : llvm::zip_equal(stages, graphs))
      if (failed(stage.taskLoop ? emitTaskLoop(stage.taskLoop, graph)
                                : emitStraightLine(stage, graph)))
        return failure();

    // The caller reads the results, and may change the arguments before the
    // next call.
    if (failed(gpuMemory.finish(rewriter, loc)))
      return failure();

    // The final barrier. The results do not need it, but without it a rank that
    // only sends could run any number of calls ahead of node 0's, which would
    // have to buffer its messages.
    rewriter.create<mpi::Barrier>(loc, retVal, comm->getResult(0));
    rewriter.create<func::ReturnOp>(loc);
    rewriter.eraseOp(op);

    return success();
  }
};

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

    // From an LLVM descriptor (GpuMemory::acquire in gpuStaging.cc).
    target.addLegalOp<UnrealizedConversionCastOp>();

    target.addIllegalOp<dhir::ScheduleOp>();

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
    patterns.add<ConvertScheduleOp>(context, emitMpiInit);

    if (failed(applyPartialConversion(module, target, std::move(patterns))) ||
        failed(mapDeviceCopies(module)))
      signalPassFailure();
  }
};

} // namespace
} // namespace dhir
} // namespace mlir

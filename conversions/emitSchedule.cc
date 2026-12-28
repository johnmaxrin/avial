#include "conversions/emitSchedule.h"
#include "conversions/runtimeMemoryGuards.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "conversions/gpuStaging.h"
#include "conversions/mapGpuTasks.h"
#include "analysis/ownershipPlan.h"
#include "analysis/scheduleObservations.h"
#include "analysis/shardRegion.h"
#include "conversions/reductionLowering.h"
#include "mlir/Dialect/MPI/IR/MPI.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"

using namespace mlir;
using namespace mlir::dhir;
static StringRef ownershipKindName(OutputDelivery delivery) {
  switch (delivery) {
  case OutputDelivery::Local:
    return "RetainOwnedShard";
  case OutputDelivery::NodeZero:
    return "MaterializeOnRoot";
  case OutputDelivery::EveryNode:
    return "MaterializeOnAllRanks";
  }
  llvm_unreachable("unhandled output delivery");
}

static mlir::Value
materializeOpFoldResult(OpFoldResult ofr, ConversionPatternRewriter &rewriter) {
  if (auto val = dyn_cast<mlir::Value>(ofr))
    return val;
  if (auto attr = mlir::dyn_cast<mlir::Attribute>(ofr)) {
    mlir::IntegerAttr intAttr =
        mlir::dyn_cast<mlir::IntegerAttr>(ofr.get<Attribute>());
    return rewriter.create<arith::ConstantIndexOp>(
        rewriter.getUnknownLoc(), intAttr.getValue().getSExtValue());
  }

  llvm_unreachable("Unsupported OpFoldResult kind");
}

// The subview uses the same global coordinates on both ranks. Every rank
// visits these blocking handshakes in the same order.
static void transferSlab(OpBuilder &b, Location loc,
                         const ClusterValues &cluster, Value tag,
                         unsigned source, unsigned destination, Value slab) {
  auto retVal = mpi::RetvalType::get(b.getContext());
  auto rank = [&](unsigned node) {
    Value index = b.create<arith::ConstantIndexOp>(loc, node);
    return b.create<memref::LoadOp>(loc, cluster.nodeToRank, ValueRange{index})
        .getResult();
  };
  Value sender = rank(source), receiver = rank(destination);
  auto isSender = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                          cluster.rank, sender);
  auto ifOp = b.create<scf::IfOp>(loc, TypeRange{}, isSender, true);
  ifOp.getThenBodyBuilder(b.getListener())
      .create<mpi::SendOp>(loc, retVal, slab, tag, receiver, cluster.comm)
      ->setAttr("dhir.strided", b.getUnitAttr());
  OpBuilder eb = ifOp.getElseBodyBuilder(b.getListener());
  auto isReceiver = eb.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                             cluster.rank, receiver);
  auto recv = eb.create<scf::IfOp>(loc, TypeRange{}, isReceiver, false);
  recv.getThenBodyBuilder(eb.getListener())
      .create<mpi::RecvOp>(loc, retVal, slab, tag, sender, cluster.comm)
      ->setAttr("dhir.strided", b.getUnitAttr());
}

static Value mappedIndex(ConversionPatternRewriter &b, IRMapping &mapping,
                         OpFoldResult endpoint) {
  if (auto v = dyn_cast<Value>(endpoint))
    return mapping.lookupOrNull(v);
  return materializeOpFoldResult(endpoint, b);
}

// Use one depth guard per field. If any sender is too narrow to cover its
// neighbor's demand, assemble and refresh the entire field once. A clamped
// transfer would miss rows beyond the immediate neighbor (including when it
// owns no rows at all).
static LogicalResult emitInputExchange(ConversionPatternRewriter &b,
                                       Location loc,
                                       const ClusterValues &cluster,
                                       IRMapping &mapping,
                                       const InputHaloExchange &exchange) {
  Value field = mapping.lookupOrNull(exchange.base);
  if (!field)
    return emitError(loc, "unmapped stencil field");
  SmallVector<Value> starts, ends, sizes;
  Value wide;
  for (auto [node, owner] : llvm::enumerate(exchange.owners)) {
    Value start = mappedIndex(b, mapping, owner.start);
    Value end = mappedIndex(b, mapping, owner.end);
    if (!start || !end)
      return emitError(loc, "unmapped stencil endpoints");
    checkTransferEndpoints(b, loc, field, exchange.axis, start, end);
    Value size = b.create<arith::SubIOp>(loc, end, start);
    starts.push_back(start);
    ends.push_back(end);
    sizes.push_back(size);
    int64_t need = node ? exchange.owners[node - 1].right : 0;
    if (node + 1 < exchange.owners.size())
      need = std::max(need, exchange.owners[node + 1].left);
    auto lo = getConstantIntValue(owner.start),
         hi = getConstantIntValue(owner.end);
    if (!need || (lo && hi && __int128(*hi) - *lo >= need))
      continue;
    Value enough =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::uge, size,
                                b.create<arith::ConstantIndexOp>(loc, need));
    wide =
        wide ? b.create<arith::AndIOp>(loc, wide, enough).getResult() : enough;
  }
  Value tag = b.create<arith::ConstantIntOp>(loc, 0, 32);
  auto send = [&](unsigned from, unsigned to, Value start, Value width) {
    transferSlab(b, loc, cluster, tag, from, to,
                 axisSlab(b, loc, field, exchange.axis, start, width));
  };
  auto exchangeFaces = [&] {
    for (unsigned node = 1; node < exchange.owners.size(); ++node) {
      if (int64_t left = exchange.owners[node].left) {
        Value width = b.create<arith::ConstantIndexOp>(loc, left);
        Value start = b.create<arith::SubIOp>(loc, ends[node - 1], width);
        send(node - 1, node, start, width);
      }
      if (int64_t right = exchange.owners[node - 1].right)
        send(node, node - 1, starts[node],
             b.create<arith::ConstantIndexOp>(loc, right));
    }
  };
  if (!wide) {
    exchangeFaces();
    return success();
  }
  auto guard = b.create<scf::IfOp>(loc, TypeRange{}, wide, true);
  OpBuilder::InsertionGuard insertion(b);
  b.setInsertionPointToStart(guard.thenBlock());
  exchangeFaces();
  b.setInsertionPointToStart(guard.elseBlock());
  for (unsigned node = 1; node < exchange.owners.size(); ++node)
    send(node, 0, starts[node], sizes[node]);
  return emitRegionExchange(b, loc, cluster, {field, 0, true});
}

// Allocate a buffer with the same type and runtime extents as `like`.  Used as
// the receive side of a reduction combine, so it must match element for element
// or the transfer count would disagree with the sender's.
static Value createMirrorBuffer(OpBuilder &builder, Location loc, Value like) {
  auto type = cast<MemRefType>(like.getType());
  if (!type.getLayout().isIdentity())
    return Value();
  SmallVector<Value> dynSizes;
  for (unsigned dim = 0; dim < (unsigned)type.getRank(); ++dim)
    if (type.isDynamicDim(dim))
      dynSizes.push_back(
          builder.create<memref::DimOp>(loc, like, (int64_t)dim));
  return builder.create<memref::AllocOp>(loc, type, dynSizes);
}

// Install the sole seeded partial first, then fold each other logical node
// once. The cluster map resolves physical ranks independently of interval and
// source task order. Publish only after the entire combine has completed.
static LogicalResult emitReductionCompletion(OpBuilder &b, Location loc,
                                             const ClusterValues &cluster,
                                             Value tag,
                                             const ReductionCompletion &plan,
                                             const IRMapping &mapping,
                                             Value destination) {
  auto retVal = mpi::RetvalType::get(b.getContext());
  auto rankFor = [&](unsigned node) -> Value {
    auto index = arith::ConstantIndexOp::create(b, loc, node);
    return memref::LoadOp::create(b, loc, cluster.nodeToRank,
                                  ValueRange{index});
  };
  Value root = rankFor(0);
  Value onRoot = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq,
                                       cluster.rank, root);
  for (auto [node, value] : llvm::enumerate(plan.partials)) {
    Value partial = mapping.lookupOrNull(value);
    if (!partial)
      return emitError(loc, "unmapped reduction partial");
    Value owner = node ? rankFor(node) : root;
    auto receive = scf::IfOp::create(b, loc, TypeRange{}, onRoot, node != 0);
    OpBuilder thenBuilder = receive.getThenBodyBuilder(b.getListener());
    if (!node) {
      memref::CopyOp::create(thenBuilder, loc, partial, destination);
      continue;
    }
    Value incoming = createMirrorBuffer(thenBuilder, loc, partial);
    if (!incoming)
      return emitError(loc, "cannot construct reduction receive buffer");
    mpi::RecvOp::create(thenBuilder, loc, retVal, incoming, tag, owner,
                        cluster.comm)
        ->setAttr("dhir.strided", b.getUnitAttr());
    combineReductionBuffers(thenBuilder, loc, destination, incoming, plan.kind);
    memref::DeallocOp::create(thenBuilder, loc, incoming);
    OpBuilder other = receive.getElseBodyBuilder(b.getListener());
    Value onOwner = arith::CmpIOp::create(other, loc, arith::CmpIPredicate::eq,
                                          cluster.rank, owner);
    auto send = scf::IfOp::create(other, loc, TypeRange{}, onOwner, false);
    auto sender = send.getThenBodyBuilder(b.getListener());
    mpi::SendOp::create(sender, loc, retVal, partial, tag, root, cluster.comm)
        ->setAttr("dhir.strided", b.getUnitAttr());
  }
  return success();
}

static LogicalResult emitRows(OpBuilder &rewriter, Location loc,
                              const ClusterValues &cluster, Value field,
                              SmallVector<Value> &starts, ArrayRef<Value> sizes,
                              Value coordinate) {
  // The runtime consumes a dense prefix relative to the transferred
  // descriptor. A seeded moving interval can begin at a nonzero row.
  Value slab = field;
  Value origin = starts.front();
  if (getConstantIntValue(origin) != 0) {
    Value end =
        arith::AddIOp::create(rewriter, loc, starts.back(), sizes.back());
    Value size = arith::SubIOp::create(rewriter, loc, end, origin);
    slab = axisSlab(rewriter, loc, slab, 0, origin, size);
    for (Value &start : starts)
      start = arith::SubIOp::create(rewriter, loc, start, origin);
  }
  // A conditional store can be skipped everywhere even for an
  // out-of-range column. Use a zero-width view in that case. The
  // selected index and logical extents agree across all participants.
  Value column;
  if (coordinate) {
    Value width = memref::DimOp::create(rewriter, loc, slab, 1);
    Value valid = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ult, coordinate, width);
    Value count = arith::IndexCastUIOp::create(rewriter, loc,
                                               rewriter.getIndexType(), valid);
    // axisSlab resets the offset to zero for an empty slice.
    column = axisSlab(rewriter, loc, slab, 1, coordinate, count);
    auto element = cast<MemRefType>(slab.getType()).getElementType();
    auto type =
        MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic}, element);
    Value rows = memref::DimOp::create(rewriter, loc, slab, 0);
    slab =
        memref::AllocOp::create(rewriter, loc, type, ValueRange{rows, count});
    memref::CopyOp::create(rewriter, loc, column, slab);
  }
  if (failed(emitShardAllgather(rewriter, loc, cluster, slab, starts, sizes)))
    return failure();
  if (column) {
    memref::CopyOp::create(rewriter, loc, slab, column);
    memref::DeallocOp::create(rewriter, loc, slab);
  }
  return success();
}

LogicalResult mlir::dhir::emitSchedule(
    Block &entry, ScheduleObservations &observations,
    const VerifiedSchedule &plan, const DependencyGraph &order,
    ConversionPatternRewriter &rewriter, IRMapping &mapping,
    const ClusterValues &cluster, Value rankNode, bool printOwnership,
    ScalarBindings &bindings) {
  GpuMemory &gpu = bindings.gpu;
  GpuPayloads payloads;
  if (failed(payloads.prepare(order)))
    return failure();
  const auto &regions = observations.regions;
  SmallVector<TaskInputs *> invariants;
  auto broadcast = [&](Location loc, Value v) {
    if (cluster.numNodes > 1)
      gpu.beforeExchange(rewriter, loc, v, 0, rankNode, true);
    return emitRegionExchange(rewriter, loc, cluster, {v, 0, true});
  };
  auto complete = [&](size_t id, unsigned slot, bool strict,
                      bool exit) -> LogicalResult {
    const auto &leader = order.tasks[id];
    auto &action = plan.lookup(leader, slot);
    auto members = order.shards(leader);
    Location loc = leader.op->getLoc();
    auto trace = [&](StringRef name) {
      if (!printOwnership)
        return;
      auto actual = exit ? action.delivery : action.inlineDelivery();
      if (strict && action.broadcastOnAlias)
        actual = OutputDelivery::EveryNode;
      for (auto &task : members) {
        llvm::errs() << "[ownership] repId=" << task.repId << " out#" << slot
                     << " -> " << ownershipKindName(actual) << " ("
                     << action.reason << ")\n";
        llvm::errs() << "[transfer] group=" << leader.group
                     << " version=" << task.repId << " out=" << slot
                     << " guards=" << action.guardDepth
                     << " proposed=" << ownershipKindName(actual) << " reason=";
        if (strict && action.broadcastOnAlias)
          llvm::errs() << "strict-alias";
        else if (action.reader && action.refreshReason == "task-alias")
          llvm::errs() << action.reason;
        else if (!action.refreshReason.empty())
          llvm::errs() << action.refreshReason;
        else
          llvm::errs() << action.reason;
        llvm::errs() << " placement=" << (exit ? "exit" : "inline")
                     << " action=" << name << "\n";
      }
    };
    if (action.exitLoop && !exit) {
      trace("defer");
      return success();
    }
    if (action.local()) {
      trace("retain");
      return success();
    }
    if (exit)
      for (Operation *op : action.rebuild)
        rewriter.clone(*op, mapping);
    bool refresh = action.publishes(strict);
    if (action.exactViews) {
      trace(refresh ? "refresh" : "gather");
      const auto &transfers = strict && action.broadcastOnAlias
                                  ? action.strictTransfers
                                  : action.transfers;
      // Notify the runtime of each actual owner before coalesced MPI. The
      // merged destination is not a single writer's device allocation.
      for (const auto &transfer : transfers)
        for (unsigned i : transfer.sources) {
          const auto &owner = members[i];
          gpu.beforeExchange(rewriter, loc, mapping.lookup(owner.writes[slot]),
                             owner.node, rankNode, refresh);
        }
      return emitPlannedExchange(rewriter, loc, cluster, transfers, mapping);
    }
    Value field = mapping.lookup(leader.actualBuffer[slot]);
    Value tag = arith::ConstantIntOp::create(rewriter, loc, 0, 32);
    // Non-exact assembly includes strided receives, dynamic slabs, and
    // seeded reductions. Make the old complement current and invalidate
    // every byte a host-side combine may change, including on loop exits.
    gpu.write(rewriter, loc, field);
    if (action.reduction) {
      for (Value partial : action.reduction->partials)
        gpu.read(rewriter, loc, mapping.lookup(partial));
      trace(refresh ? "reduce-refresh" : "reduce");
      if (failed(emitReductionCompletion(rewriter, loc, cluster, tag,
                                         *action.reduction, mapping, field)))
        return failure();
    } else {
      SmallVector<Value> starts, sizes;
      if (action.allgather) {
        starts.resize(cluster.numNodes);
        sizes.resize(cluster.numNodes);
      }
      for (const auto &task : members) {
        const auto &r = regions.find(task.op)->second[slot];
        if (!action.allgather && !task.node)
          continue;
        if (!action.allgather && r.sliced() && !exit) {
          transferSlab(rewriter, loc, cluster, tag, task.node, 0,
                       mapping.lookup(r.written));
          continue;
        }
        Value first = mappedIndex(rewriter, mapping, r.start);
        Value last = mappedIndex(rewriter, mapping, r.end);
        if (!first || !last)
          return task.op->emitError("unmapped planned interval");
        Value size = rewriter.createOrFold<arith::SubIOp>(loc, last, first);
        if (action.allgather) {
          starts[task.node] = first;
          sizes[task.node] = size;
        } else {
          Value slab =
              axisSlab(rewriter, loc, field, r.axis, getAsOpFoldResult(first),
                       getAsOpFoldResult(size));
          transferSlab(rewriter, loc, cluster, tag, task.node, 0, slab);
        }
      }
      if (action.allgather) {
        trace(action.column ? "allgather-column" : "allgather");
        return emitRows(rewriter, loc, cluster, field, starts, sizes,
                        action.column ? mapping.lookup(action.column)
                                      : Value());
      }
      trace(refresh ? "refresh" : "gather");
    }
    return refresh ? broadcast(loc, field) : success();
  };

  TaskInputs inputs(gpu);
  auto emitLevel = [&](ArrayRef<size_t> level, bool strict) -> LogicalResult {
    // Validate the original descriptors on every rank before rebinding
    // inputs. The root and peer layouts may differ. A snapshot must not
    // hide a write that feeds a later iteration of a fixed payload.
    Value valid;
    for (size_t id : level) {
      const auto &task = order.tasks[id];
      auto checks = plan.checksFor(task.op);
      if (checks.empty())
        continue;
      auto loc = task.op->getLoc();
      RuntimeMemoryGuards guards(rewriter, loc);
      auto span = [&](EntrySpan region) {
        Value ptr = guards.i64(memref::ExtractAlignedPointerAsIndexOp::create(
            rewriter, loc, mapping.lookup(region.view)));
        auto address = [&](int64_t offset) {
          return guards.add(
              ptr, arith::ConstantIntOp::create(rewriter, loc, offset, 64));
        };
        return std::make_pair(address(region.begin), address(region.end));
      };
      for (const auto &check : checks) {
        auto dest = span(check.store), src = span(check.read);
        Value safe = guards.separated(dest, src);
        if (check.allowCoincidence)
          safe = arith::OrIOp::create(
              rewriter, loc, safe,
              guards.cmp(arith::CmpIPredicate::eq, dest.first, src.first));
        guards.require(safe);
      }
      Value ok = guards.valid;
      if (valid)
        ok = arith::AndIOp::create(rewriter, loc, valid, ok);
      valid = ok;
      if (printOwnership)
        llvm::errs() << "[entry] task=" << id
                     << " checked-linear-accesses=" << checks.size()
                     << " reason=payload-backedge\n";
    }
    if (valid) {
      auto loc = order.tasks[level.front()].op->getLoc();
      Value agreed = agreeOnPredicate(rewriter, loc, valid, cluster.comm);
      cf::AssertOp::create(rewriter, loc, agreed,
                           "overlapping peer bindings carry a dependence");
    }
    const auto &batch = plan.levelInputs(level.front(), strict);
    for (Value field : batch.acquire)
      if (failed(inputs.snapshot(rewriter,
                                 order.tasks[level.front()].op->getLoc(),
                                 cluster, rankNode, mapping, field)))
        return failure();
    // All dynamic cuts are checked before the first owner's access.
    for (size_t id : level) {
      const auto &task = order.tasks[id];
      Location loc = task.op->getLoc();
      for (const ShardRegion &r : regions.find(task.op)->second) {
        if (r.axis < 0 ||
            (isa<Attribute>(r.start) && isa<Attribute>(r.end) &&
             !cast<MemRefType>(r.logical.getType()).isDynamicDim(r.axis)))
          continue;
        Value lo = mappedIndex(rewriter, mapping, r.start);
        Value hi = mappedIndex(rewriter, mapping, r.end);
        if (!lo || !hi)
          return task.op->emitError("unmapped owner interval");
        checkTransferEndpoints(rewriter, loc, mapping.lookup(r.logical), r.axis,
                               lo, hi);
      }
      for (const auto &halo : plan.inputHalos(task.op)) {
        gpu.write(rewriter, loc, mapping.lookup(halo.base));
        if (failed(emitInputExchange(rewriter, loc, cluster, mapping, halo)))
          return failure();
      }
    }
    for (size_t id : level) {
      const auto &task = order.tasks[id];
      auto op = cast<TaskOp>(task.op);
      auto loc = op.getLoc();
      auto *device = plan.device(task.op);
      if (device && device->previous)
        continue; // Already emitted in its producer's rank arm.
      Value node = arith::ConstantIntOp::create(rewriter, loc, task.node, 32);
      Value cond = arith::CmpIOp::create(
          rewriter, loc, arith::CmpIPredicate::eq, rankNode, node);
      if (Value work = makeHasWork(rewriter, loc, device, mapping))
        cond = arith::AndIOp::create(rewriter, loc, cond, work);
      auto branch = scf::IfOp::create(rewriter, loc, cond, false);
      if (!device)
        branch->setAttr("dhir.local_cpu_region", rewriter.getUnitAttr());
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(branch.thenYield());
      DeviceScope scope;
      std::optional<IRMapping> arm;
      if (device && device->next)
        arm.emplace(mapping);
      IRMapping &prepared = arm ? *arm : mapping;
      for (size_t launch = id;;) {
        const auto &task = order.tasks[launch];
        auto op = cast<TaskOp>(task.op);
        auto loc = op.getLoc();
        auto *device = plan.device(task.op);
        if (device)
          for (auto *view : device->setup)
            rewriter.clone(*view, prepared);
        // A plain host payload can only refer to its operands and captures.
        // Staging and peer snapshots may also rebuild projections using
        // external offsets, dimensions and predicates from the full scope.
        IRMapping local;
        const auto *binding = plan.inputsFor(task.op);
        if (device || binding) {
          local = prepared;
        } else {
          auto inherit = [&](Value value) {
            if (Value mapped = prepared.lookupOrNull(value))
              local.map(value, mapped);
          };
          for (Value operand : op->getOperands())
            inherit(operand);
          for (Value capture : task.captures)
            inherit(capture);
        }
        if (binding) {
          for (Value field : binding->copies) {
            Value copy = inputs.lookup(field);
            for (auto *outer : invariants)
              if (!copy)
                copy = outer->lookup(field);
            if (!copy)
              return task.op->emitOpError("missing live snapshot");
            local.map(field, copy);
          }
          for (const auto &step : binding->projections) {
            Value v = step.result;
            auto branch = v.getDefiningOp<scf::IfOp>();
            if (!branch) {
              rewriter.clone(*v.getDefiningOp(), local);
              continue;
            }
            unsigned index = cast<OpResult>(v).getResultNumber();
            auto join = scf::IfOp::create(rewriter, loc, TypeRange{v.getType()},
                                          local.lookup(branch.getCondition()),
                                          /*withElseRegion=*/true);
            for (unsigned arm : {0u, 1u}) {
              OpBuilder::InsertionGuard guard(rewriter);
              rewriter.setInsertionPointToStart(&join->getRegion(arm).front());
              IRMapping path = local;
              for (Operation *def : step.arms[arm])
                rewriter.clone(*def, path);
              auto *yield = branch->getRegion(arm).front().getTerminator();
              scf::YieldOp::create(rewriter, loc,
                                   path.lookup(yield->getOperand(index)));
            }
            local.map(v, join.getResult(0));
          }
        }
        // Only output bindings are needed after device and scalar rebinding.
        const auto &outputs = regions.find(task.op)->second;
        SmallVector<Value, 2> host;
        for (const auto &r : outputs)
          host.push_back(local.lookup(r.written));
        auto emitBody = [&] {
          cloneTaskBody(rewriter, payloads.lookup(op), local, bindings);
        };
        if (device) {
          if (failed(gpu.emitGpuTask(rewriter, loc, *device, scope, local,
                                     emitBody)))
            return failure();
        } else {
          gpu.beforeHostOp(rewriter, *task.op, local);
          emitBody();
        }
        for (auto [r, from] : llvm::zip_equal(outputs, host)) {
          Value to = prepared.lookup(r.written);
          if (from == to)
            continue;
          if (!r.sliced() && r.axis >= 0) {
            Value lo = mappedIndex(rewriter, prepared, r.start);
            Value hi = mappedIndex(rewriter, prepared, r.end);
            Value len = arith::SubIOp::create(rewriter, loc, hi, lo);
            from = axisSlab(rewriter, loc, from, r.axis, lo, len);
            to = axisSlab(rewriter, loc, to, r.axis, lo, len);
          }
          gpu.emitCopy(rewriter, loc, from, to, /*isPart=*/true);
        }
        if (!device || !device->next)
          break;
        launch = *device->next;
      }
    }
    for (Value field : batch.release)
      inputs.release(rewriter, order.tasks[level.back()].op->getLoc(), field);
    for (size_t id : level) {
      const auto &task = order.tasks[id];
      if (task.group != id)
        continue;
      for (unsigned slot = 0; slot < task.writes.size(); ++slot)
        if (failed(complete(id, slot, strict, false)))
          return failure();
    }
    return success();
  };

  std::function<LogicalResult(Block &)> visit =
      [&](Block &block) -> LogicalResult {
    for (auto event : order.blocks.find(&block)->second) {
      auto *op = event.op;
      auto loc = op->getLoc();
      if (event.kind == ScheduleEvent::Serial) {
        if (isa<ObserveOp>(op))
          continue; // Its readers are already supplied.
        if (plan.stageCopy(op)) {
          auto copy = cast<memref::CopyOp>(op);
          auto type = cast<MemRefType>(copy.getSource().getType());
          auto dense = MemRefType::get(type.getShape(), type.getElementType());
          Value packed = memref::AllocOp::create(rewriter, loc, dense);
          if (failed(broadcastInput(rewriter, loc, cluster, rankNode,
                                    mapping.lookup(copy.getSource()), packed,
                                    gpu)))
            return failure();
          gpu.write(rewriter, loc, mapping.lookup(copy.getTarget()));
          memref::CopyOp::create(rewriter, loc, packed,
                                 mapping.lookup(copy.getTarget()));
          memref::DeallocOp::create(rewriter, loc, packed);
          if (printOwnership)
            llvm::errs() << "[ownership] entry snapshot for memref.copy at "
                         << loc << "\n";
          continue;
        }
        if (auto *action = plan.ownerCopy(op)) {
          auto copy = cast<memref::CopyOp>(op);
          for (auto &peer : order.shards(order.tasks[action->group])) {
            auto &part = regions.find(peer.op)->second[action->slot];
            int64_t start = *getConstantIntValue(part.start);
            int64_t size = *getConstantIntValue(part.end) - start;
            if (!size)
              continue;
            auto node =
                arith::ConstantIntOp::create(rewriter, loc, peer.node, 32);
            auto active = arith::CmpIOp::create(
                rewriter, loc, arith::CmpIPredicate::eq, rankNode, node);
            auto branch = scf::IfOp::create(rewriter, loc, active, false);
            OpBuilder::InsertionGuard guard(rewriter);
            rewriter.setInsertionPoint(branch.thenYield());
            auto slice = [&](Value v) {
              return axisSlab(rewriter, loc, mapping.lookup(v), part.axis,
                              rewriter.getIndexAttr(start),
                              rewriter.getIndexAttr(size));
            };
            Value src = action->component || action->readerCuts
                            ? slice(copy.getSource())
                            : mapping.lookup(part.written);
            gpu.emitCopy(rewriter, loc, src, slice(copy.getTarget()),
                         /*isPart=*/true);
            if (printOwnership)
              llvm::errs() << "[ownership] owner-local memref.copy group="
                           << action->group << " out=" << action->slot
                           << " node=" << peer.node << " axis=" << part.axis
                           << " [" << start << "," << start + size << ") at "
                           << loc << "\n";
          }
          continue;
        }
        if (plan.copyOnRoot(op)) {
          auto zero = arith::ConstantIntOp::create(rewriter, loc, 0, 32);
          auto root = arith::CmpIOp::create(
              rewriter, loc, arith::CmpIPredicate::eq, rankNode, zero);
          auto branch = scf::IfOp::create(rewriter, loc, root, false);
          OpBuilder::InsertionGuard guard(rewriter);
          rewriter.setInsertionPoint(branch.thenYield());
          gpu.cloneHostOp(rewriter, *op, mapping);
          if (printOwnership)
            llvm::errs() << "[ownership] private memref.copy on node 0 at "
                         << loc << "\n";
          continue;
        }
        if (failed(bindings.cloneSerial(rewriter, *op, mapping)))
          return failure();
        continue;
      }
      if (event.kind == ScheduleEvent::Level) {
        if (failed(emitLevel(order.levels[event.index], false)))
          return failure();
        continue;
      }
      if (event.kind == ScheduleEvent::Guarded) {
        const auto &check = order.guardedGroups.find(event.index)->second;
        SmallVector<Value> buffers;
        for (auto [a, b] : check.guardPairs)
          buffers.append({mapping.lookup(a), mapping.lookup(b)});
        Value safe =
            AllDisjointOp::create(rewriter, loc, rewriter.getI1Type(), buffers);
        auto branch = scf::IfOp::create(rewriter, loc, safe, true);
        if (printOwnership || depGraphDebugEnabled())
          llvm::errs() << "[depGraph] emitted rank-agreed alias guard around "
                          "parallel emission group ("
                       << check.optimisticLevels.size() << " opt / "
                       << check.conservativeLevels.size() << " cons levels)\n";
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPoint(branch.thenYield());
        for (auto level : check.optimisticLevels)
          if (failed(emitLevel(order.levels[level], false)))
            return failure();
        rewriter.setInsertionPoint(branch.elseYield());
        for (auto &level : check.conservativeLevels)
          if (failed(emitLevel(level, true)))
            return failure();
        continue;
      }
      TaskInputs copies(gpu);
      Value active;
      auto initial = plan.initialPublications(op);
      auto exits = plan.exitsAt(op);
      auto snapshots = plan.snapshotsAt(op);
      if (!initial.empty() || !exits.empty() || !snapshots.empty()) {
        auto loop = cast<scf::ForOp>(op);
        auto cmp = loop.getUnsignedCmp() ? arith::CmpIPredicate::ult
                                         : arith::CmpIPredicate::slt;
        active = arith::CmpIOp::create(rewriter, loc, cmp,
                                       mapping.lookup(loop.getLowerBound()),
                                       mapping.lookup(loop.getUpperBound()));
      }
      for (Value field : snapshots)
        if (failed(copies.snapshot(rewriter, loc, cluster, rankNode, mapping,
                                   field, active)))
          return failure();
      if (!initial.empty()) {
        auto branch = scf::IfOp::create(rewriter, loc, active, false);
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPoint(branch.thenYield());
        for (Value field : initial)
          if (failed(broadcast(loc, mapping.lookup(field))))
            return failure();
        if (printOwnership)
          llvm::errs()
              << "[transfer] placement=preheader action=refresh fields="
              << initial.size() << "\n";
      }
      // Clone the control shell to preserve signedness, result types and
      // attributes. Only its scheduled blocks need reconstruction. This maps
      // iter_args, both while regions and result-producing branches uniformly.
      Operation *shell = rewriter.cloneWithoutRegions(*op, mapping);
      if (!copies.empty())
        invariants.push_back(&copies);
      for (auto [oldRegion, newRegion] :
           llvm::zip_equal(op->getRegions(), shell->getRegions())) {
        if (oldRegion.empty())
          continue;
        auto &src = oldRegion.front();
        SmallVector<Location> locations;
        for (BlockArgument arg : src.getArguments())
          locations.push_back(arg.getLoc());
        auto *dst = rewriter.createBlock(&newRegion, {}, src.getArgumentTypes(),
                                         locations);
        mapping.map(&src, dst);
        mapping.map(src.getArguments(), dst->getArguments());
        rewriter.setInsertionPointToStart(dst);
        if (failed(visit(src)))
          return failure();
        if (isa<scf::ForOp>(op))
          gpu.beforeHostOp(rewriter, *src.getTerminator(), mapping);
        rewriter.clone(*src.getTerminator(), mapping);
      }
      if (!copies.empty())
        invariants.pop_back();
      rewriter.setInsertionPointAfter(shell);
      copies.release(rewriter, loc);
      if (!exits.empty()) {
        auto branch = scf::IfOp::create(rewriter, loc, active, false);
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPoint(branch.thenYield());
        for (auto [id, slot] : exits)
          if (failed(complete(id, slot, false, true)))
            return failure();
      }
    }
    return success();
  };
  return visit(entry);
}

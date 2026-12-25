#include "includes/dhirOps.h"
#include "includes/clusterConfig.h"
#include "analysis/reduction.h"
#include "analysis/accessProof.h"
#include "analysis/shardRegion.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"

using namespace mlir;
using namespace mlir::dhir;

// Both builders give the body one block argument per input (and, for a task,
// one per output after them) and call `bodyBuilder`, if given, with the
// block's arguments, the insertion point at the start of the block.

void mlir::dhir::TaskOp::build(
    OpBuilder &builder, OperationState &state, TaskRefType resType,
    mlir::Attribute target, ::mlir::ValueRange inputs,
    ::mlir::ValueRange outputs, mlir::DenseI64ArrayAttr outRanges,
    mlir::ValueRange actualBuffers, mlir::ValueRange rangeOperands,
    function_ref<void(OpBuilder &, Location, mlir::ValueRange)> bodyBuilder) {
  state.addTypes(resType);
  state.addOperands(inputs);
  state.addOperands(outputs);
  state.addOperands(actualBuffers);
  state.addOperands(rangeOperands);

  Properties &props = state.getOrAddProperties<Properties>();
  props.target = target;
  props.outRanges = outRanges;
  ::llvm::copy(
      ::llvm::ArrayRef<int32_t>({static_cast<int32_t>(inputs.size()),
                                 static_cast<int32_t>(outputs.size()),
                                 static_cast<int32_t>(actualBuffers.size()),
                                 static_cast<int32_t>(rangeOperands.size())}),
      props.operandSegmentSizes.begin());

  Region *region = state.addRegion();
  Block *block = new Block();
  for (Value arg : inputs)
    block->addArgument(arg.getType(), arg.getLoc());
  for (Value arg : outputs)
    block->addArgument(arg.getType(), arg.getLoc());
  region->push_back(block);

  if (bodyBuilder) {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(block);
    bodyBuilder(builder, state.location, block->getArguments());
  }
}

void mlir::dhir::ScheduleOp::build(
    OpBuilder &builder, OperationState &state, ::mlir::ArrayAttr inputs,
    ::mlir::StringAttr schName,
    function_ref<void(OpBuilder &, Location, mlir::ValueRange)> bodyBuilder) {
  Properties &props = state.getOrAddProperties<Properties>();
  props.inputs = inputs;
  props.scheduleName = schName;

  // Each entry of `inputs` is a {name, type} dictionary (see the op's
  // verifier); the builder's callers make them.
  Region *region = state.addRegion();
  Block *block = new Block();
  for (mlir::Attribute attr : inputs) {
    auto dictAttr = mlir::cast<DictionaryAttr>(attr);
    auto typeAttr = mlir::cast<TypeAttr>(dictAttr.get("type"));
    block->addArgument(typeAttr.getValue(), state.location);
  }
  region->push_back(block);

  if (bodyBuilder) {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(block);
    bodyBuilder(builder, state.location, block->getArguments());
  }
}

FailureOr<ShardRegion> mlir::dhir::getShardRegion(TaskOp task, unsigned i) {
  Builder b(task.getContext());
  auto range = task.getRangeOperands();
  auto endpoint = [&](int n) -> OpFoldResult {
    if (range.empty())
      return b.getIndexAttr(task.getOutRanges()[n]);
    return range[n];
  };
  ShardRegion r{
      task.getActualBuffer()[i], task.getOutputs()[i],
      task->getAttrOfType<DenseI64ArrayAttr>("outputPartitionDims")[i],
      endpoint(0), endpoint(1)};
  auto mismatch = [&](StringRef why) -> FailureOr<ShardRegion> {
    return task.emitOpError()
           << "region mismatch for output " << i << ": " << why;
  };
  auto type = cast<MemRefType>(r.logical.getType());
  auto fullExtent = [&](OpFoldResult size, int64_t d) {
    if (!type.isDynamicDim(d))
      return getConstantIntValue(size) == type.getDimSize(d);
    auto v = dyn_cast<Value>(size);
    auto dim = v ? v.getDefiningOp<memref::DimOp>() : nullptr;
    return dim && dim.getSource() == r.logical && dim.getConstantIndex() == d;
  };
  if (r.axis < 0) {
    auto alloc = r.written.getDefiningOp<memref::AllocOp>();
    if (!alloc || !type.getLayout().isIdentity())
      return mismatch("expected private reduction allocation");
    unsigned n = 0;
    for (int64_t d = 0; d < type.getRank(); ++d)
      if (type.isDynamicDim(d) && !fullExtent(alloc.getDynamicSizes()[n++], d))
        return mismatch("private reduction extent differs from destination");
    return r;
  }
  auto lo = getConstantIntValue(r.start), hi = getConstantIntValue(r.end);
  if ((lo && *lo < 0) || (hi && (*hi < 0 || (lo && *lo > *hi))))
    return mismatch("invalid endpoints");
  if (!r.sliced()) {
    // Absolute-IV shards use the whole logical operand, even when it is
    // itself a subview. A changed interval must still match the body.
    if (task->hasAttr("shardGroup")) {
      for (Operation &op : task.getBody().front()) {
        Value start, end;
        if (auto loop = dyn_cast<scf::ForOp>(op)) {
          start = loop.getLowerBound();
          end = loop.getUpperBound();
        } else if (auto loop = dyn_cast<scf::ParallelOp>(op)) {
          start = loop.getLowerBound().front();
          end = loop.getUpperBound().front();
        } else
          continue;
        if (!op.walk([&](memref::StoreOp store) {
                 return store.getMemRef() == r.written ? WalkResult::interrupt()
                                                       : WalkResult::advance();
               }).wasInterrupted())
          continue; // e.g. private reduction initialization
        if (equalIndexExpressions(start, r.start).isProven() &&
            equalIndexExpressions(end, r.end).isProven())
          continue;
        // An input slice can make the loop local while the output is
        // addressed by adding the shard origin to the induction variable.
        auto span = end.getDefiningOp<arith::SubIOp>();
        if (getConstantIntValue(start) != 0 ||
            (!(lo && hi && getConstantIntValue(end) == *hi - *lo) &&
             !(span && equalIndexExpressions(span.getLhs(), r.end).isProven() &&
               equalIndexExpressions(span.getRhs(), r.start).isProven())))
          return mismatch("absolute loop bounds differ from transfer");
        Value iv = op.getRegion(0).front().getArgument(0);
        if (op.walk([&](memref::StoreOp store) {
                if (store.getMemRef() != r.written)
                  return WalkResult::advance();
                auto add =
                    store.getIndices()[r.axis].getDefiningOp<arith::AddIOp>();
                return add && add.getLhs() == iv &&
                               equalIndexExpressions(add.getRhs(), r.start)
                                   .isProven()
                           ? WalkResult::advance()
                           : WalkResult::interrupt();
              }).wasInterrupted())
          return mismatch("missing global index on whole output");
        break;
      }
    }
    return r;
  }
  auto view = r.written.getDefiningOp<memref::SubViewOp>();
  if (!view || view.getSource() != r.logical)
    return mismatch("slice does not use actualBuffer");
  auto offsets = view.getMixedOffsets(), sizes = view.getMixedSizes();
  auto strides = view.getMixedStrides();
  for (int64_t d = 0; d < type.getRank(); ++d) {
    if (getConstantIntValue(strides[d]) != 1)
      return mismatch("non-unit shard stride");
    if (d != r.axis) {
      if (getConstantIntValue(offsets[d]) != 0 || !fullExtent(sizes[d], d))
        return mismatch("incomplete cross-section");
      continue;
    }
    if (lo ? getConstantIntValue(offsets[d]) != lo
           : !equalIndexExpressions(offsets[d], r.start).isProven())
      return mismatch("slice origin differs from transfer");
    if (lo && hi && getConstantIntValue(sizes[d]) == *hi - *lo)
      continue;
    auto size = dyn_cast<Value>(sizes[d]);
    auto sub = size ? size.getDefiningOp<arith::SubIOp>() : nullptr;
    if (!sub || !equalIndexExpressions(sub.getLhs(), r.end).isProven() ||
        !equalIndexExpressions(sub.getRhs(), r.start).isProven())
      return mismatch("slice extent differs from transfer");
  }
  return r;
}

// The final operand segment is metadata. Body arguments remain inputs
// followed by outputs, including for shards with runtime endpoints.
static LogicalResult verifyShard(TaskOp task) {
  auto range = task.getRangeOperands();
  auto axes = task->getAttrOfType<DenseI64ArrayAttr>("outputPartitionDims");
  auto partial = task->getAttrOfType<DenseI64ArrayAttr>("partialReduce");
  auto kinds = task->getAttrOfType<ArrayAttr>("partialReduceKinds");
  auto outputs = task.getOutputs();
  auto bases = task.getActualBuffer();
  bool stencil = task->hasAttr("stencil");
  if (!range.empty()) {
    if (range.size() != 2)
      return task.emitOpError("requires zero or two range operands");
    if (task.getOutRanges()[0] || task.getOutRanges()[1])
      return task.emitOpError("runtime endpoints require outRanges = [0, 0]");
    if (!axes)
      return task.emitOpError("runtime endpoints require outputPartitionDims");
  }
  if (auto id = task->getAttr("shardGroup")) {
    auto group = getSignlessIntValue(id);
    if (!group || *group < 0 || !axes || !task->hasAttr("repId"))
      return task.emitOpError("shardGroup requires a nonnegative id, repId and "
                              "outputPartitionDims");
  }
  if (!stencil && (task->hasAttr("haloLeft") || task->hasAttr("haloRight") ||
                   task->hasAttr("stencilPartitionDim")))
    return task.emitOpError("halo metadata requires stencil");
  if (!axes) {
    if (partial || kinds || stencil || task->hasAttr("deferSync"))
      return task.emitOpError("shard metadata requires outputPartitionDims");
    return success();
  }
  if (auto flag = task->getAttrOfType<BoolAttr>("partitioned");
      flag && !flag.getValue())
    return task.emitOpError("whole outputs cannot have shard metadata");
  if (outputs.empty() || outputs.size() != axes.asArrayRef().size() ||
      bases.size() != outputs.size())
    return task.emitOpError(
        "requires one partition dimension and actualBuffer per shard output");
  if (bool(partial) != bool(kinds) ||
      (partial &&
       (partial.empty() || partial.asArrayRef().size() != kinds.size())))
    return task.emitOpError("partialReduce and partialReduceKinds must have "
                            "matching nonempty descriptor lists");
  if (partial) {
    for (auto [i, index] : llvm::enumerate(partial.asArrayRef())) {
      if (index < 0 || static_cast<size_t>(index) >= outputs.size() ||
          llvm::is_contained(partial.asArrayRef().take_front(i), index))
        return task.emitOpError("invalid or duplicate partialReduce output");
      auto kind = dyn_cast<StringAttr>(kinds[i]);
      if (!kind || (kind.getValue() != "legacy_sum" &&
                    !parseReductionKind(kind.getValue())))
        return task.emitOpError("unknown partialReduceKinds descriptor entry");
      auto type = cast<MemRefType>(outputs[index].getType());
      if (type != bases[index].getType() || outputs[index] == bases[index] ||
          (kind.getValue() != "legacy_sum" &&
           !type.getElementType().isSignlessInteger()))
        return task.emitOpError(
            "incompatible reduction buffers or element type");
    }
  }
  if (stencil)
    for (StringRef name : {"haloLeft", "haloRight", "stencilPartitionDim"})
      if (getSignlessIntValue(task->getAttr(name)).value_or(-1) < 0)
        return task.emitOpError() << "stencil needs a non-negative " << name;
  for (auto [i, axis] : llvm::enumerate(axes.asArrayRef())) {
    if (partial && llvm::is_contained(partial.asArrayRef(), i)) {
      if (axis != -1 || stencil)
        return task.emitOpError(
            "partial reductions require axis -1 and no stencil");
      continue;
    }
    auto base = cast<MemRefType>(bases[i].getType());
    auto output = cast<MemRefType>(outputs[i].getType());
    if (axis < 0 || axis >= base.getRank() ||
        output.getRank() != base.getRank() ||
        output.getElementType() != base.getElementType())
      return task.emitOpError(
          "invalid output partition dimension or base type");
    if (stencil &&
        getSignlessIntValue(task->getAttr("stencilPartitionDim")) != axis)
      return task.emitOpError(
          "stencil dimension differs from the output partition dimension");
    if (range.empty() && !base.isDynamicDim(axis) &&
        task.getOutRanges()[1] > base.getDimSize(axis))
      return task.emitOpError("outRanges exceed the shard base");
  }
  for (unsigned i = 0; i < outputs.size(); ++i)
    if (failed(getShardRegion(task, i)))
      return failure();
  return success();
}

LogicalResult mlir::dhir::TaskOp::verify() {
  if (!isa<TargetDeviceSpecAttr>(getTarget()))
    return emitOpError() << "needs a #dlti.target_device_spec 'target', not "
                         << getTarget();

  ArrayRef<int64_t> outRanges = getOutRanges();
  if (outRanges.size() != 2 || outRanges[0] < 0 ||
      outRanges[0] > outRanges[1]) {
    InFlightDiagnostic diag = emitOpError()
                              << "needs 'outRanges' = [start, end] with 0 <= "
                                 "start <= end, not [";
    llvm::interleaveComma(outRanges, diag);
    return diag << "]";
  }

  for (Value output : getOutputs())
    if (!isa<MemRefType>(output.getType()))
      return emitOpError() << "has an output of type " << output.getType()
                           << ", which is not a memref";
  for (Value buffer : getActualBuffer())
    if (!isa<MemRefType>(buffer.getType()))
      return emitOpError() << "has an 'actualBuffer' of type "
                           << buffer.getType() << ", which is not a memref";

  if (failed(verifyShard(*this)))
    return failure();

  Block &body = getBody().front();
  if (body.getNumArguments() != 0) {
    auto operands =
        llvm::to_vector(llvm::concat<Value>(getInputs(), getOutputs()));
    if (body.getNumArguments() != operands.size())
      return emitOpError() << "has " << body.getNumArguments()
                           << " body arguments; expected none or one per "
                              "input and output ("
                           << operands.size() << ")";
    for (auto [index, arg, operand] :
         llvm::enumerate(body.getArguments(), operands))
      if (arg.getType() != operand.getType())
        return emitOpError()
               << "body argument " << index << " has type " << arg.getType()
               << " but the input or output it stands for has type "
               << operand.getType();
  }

  // Lists of outputs, each once, by index.
  for (auto [name, attr] :
       {std::pair<StringRef, Attribute>{"localOutputs", getLocalOutputsAttr()},
        {"broadcastOutputs", getBroadcastOutputsAttr()},
        {"overwrittenOutputs", getOverwrittenOutputsAttr()}}) {
    if (!attr)
      continue;
    ArrayRef<int64_t> indices = cast<DenseI64ArrayAttr>(attr).asArrayRef();
    for (auto [i, index] : llvm::enumerate(indices)) {
      if (index < 0 || index >= static_cast<int64_t>(getOutputs().size()))
        return emitOpError() << "'" << name << "' entry " << index
                             << " is not the index of one of its "
                             << getOutputs().size() << " outputs";
      if (llvm::is_contained(indices.take_front(i), index))
        return emitOpError()
               << "'" << name << "' has output " << index << " twice";
    }
  }

  auto localOutputs =
      cast_or_null<DenseI64ArrayAttr>(Attribute(getLocalOutputsAttr()));
  auto broadcastOutputs =
      cast_or_null<DenseI64ArrayAttr>(Attribute(getBroadcastOutputsAttr()));
  if (localOutputs && broadcastOutputs)
    for (int64_t index : localOutputs.asArrayRef())
      if (llvm::is_contained(broadcastOutputs.asArrayRef(), index))
        return emitOpError() << "has output " << index
                             << " in both 'localOutputs' and "
                                "'broadcastOutputs'";

  // Read with getSignlessIntValue by the passes.
  if (Attribute repId = (*this)->getAttr("repId"))
    if (!getSignlessIntValue(repId))
      return emitOpError() << "needs a signless integer or index 'repId', not "
                           << repId;
  return success();
}

LogicalResult mlir::dhir::ScheduleOp::verify() {
  if (getScheduleName().empty())
    return emitOpError("needs a non-empty 'scheduleName'");
  Block &body = getBody().front();
  ArrayAttr inputs = getInputs();
  if (inputs.size() != body.getNumArguments())
    return emitOpError() << "has " << inputs.size()
                         << " entries in 'inputs' but its body has "
                         << body.getNumArguments() << " arguments";
  for (auto [index, attr, arg] : llvm::enumerate(inputs, body.getArguments())) {
    auto entryError = [&, index = index]() {
      return emitOpError() << "'inputs' entry " << index << " ";
    };
    auto dict = dyn_cast<DictionaryAttr>(attr);
    if (!dict)
      return entryError() << "is not a dictionary";
    for (NamedAttribute field : dict)
      if (!llvm::is_contained({"name", "type", "attrs"},
                              field.getName().getValue()))
        return entryError()
               << "has an unknown key '" << field.getName().getValue()
               << "' (expected 'type' and, optionally, 'name' and 'attrs')";
    auto type = dyn_cast_or_null<TypeAttr>(dict.get("type"));
    if (!type)
      return entryError() << "needs a type attribute 'type'";
    if (Attribute name = dict.get("name"); name && !isa<StringAttr>(name))
      return entryError() << "has a 'name' that is not a string";
    if (Attribute attrs = dict.get("attrs");
        attrs && !isa<DictionaryAttr>(attrs))
      return entryError() << "has 'attrs' that are not a dictionary";
    if (type.getValue() != arg.getType())
      return entryError() << "has type " << type.getValue()
                          << " but the body's argument " << index
                          << " has type " << arg.getType();
  }
  return success();
}

LogicalResult DisjointOp::verify() {
  if (getBuffers().empty() || getBuffers().size() % 2)
    return emitOpError("requires one or more pairs of memrefs");
  for (Value arg : getBuffers()) {
    auto blockArg = dyn_cast<BlockArgument>(arg);
    if (!blockArg || blockArg.getOwner() != getOperation()->getBlock() ||
        !supportsRuntimeDisjointLayout(arg))
      return emitOpError("requires ranked, strided host buffer arguments with "
                         "byte-sized elements");
  }
  Block *entry = getOperation()->getBlock();
  if (!isa<ScheduleOp, func::FuncOp>((*this)->getParentOp()) ||
      getOperation()->getNextNode() != entry->getTerminator())
    return emitOpError(
        "must be the final operation before the entry terminator");
  for (Operation &op :
       llvm::make_range(entry->begin(), getOperation()->getIterator()))
    if (!op.hasTrait<OpTrait::ConstantLike>())
      return emitOpError("only constants may precede the entry guard");
  for (Region &region : getOperation()->getRegions())
    if (region.front().getNumArguments() != 0)
      return emitOpError("guarded regions cannot have block arguments");
  if (getOrdered()
          .walk([](Operation *op) {
            return (isa_and_nonnull<DhirDialect>(op->getDialect()) &&
                    !isa<YieldOp>(op)) ||
                           op->getName().getDialectNamespace() == "mpi"
                       ? WalkResult::interrupt()
                       : WalkResult::advance();
          })
          .wasInterrupted())
    return emitOpError("fallback cannot contain DHIR or MPI operations");
  return success();
}

#define GET_OP_CLASSES
#include "dialect/Ops.cpp.inc"

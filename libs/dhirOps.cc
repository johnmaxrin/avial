#include "includes/dhirOps.h"
#include "includes/clusterConfig.h"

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
    mlir::ValueRange actualBuffers,
    function_ref<void(OpBuilder &, Location, mlir::ValueRange)> bodyBuilder) {
  state.addTypes(resType);
  state.addOperands(inputs);
  state.addOperands(outputs);
  state.addOperands(actualBuffers);

  Properties &props = state.getOrAddProperties<Properties>();
  props.target = target;
  props.outRanges = outRanges;
  ::llvm::copy(
      ::llvm::ArrayRef<int32_t>({static_cast<int32_t>(inputs.size()),
                                 static_cast<int32_t>(outputs.size()),
                                 static_cast<int32_t>(actualBuffers.size())}),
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
        {"deferredOutputs", getDeferredOutputsAttr()},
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

  auto deferredOutputs =
      cast_or_null<DenseI64ArrayAttr>(Attribute(getDeferredOutputsAttr()));
  auto sendRows = cast_or_null<DenseI64ArrayAttr>(Attribute(getSendRowsAttr()));
  if (deferredOutputs || sendRows) {
    StringRef name = deferredOutputs ? "deferredOutputs" : "sendRows";
    auto partitioned = cast_or_null<BoolAttr>(Attribute(getPartitionedAttr()));
    if (partitioned && !partitioned.getValue())
      return emitOpError() << "has '" << name
                           << "', which name rows of its 'outRanges', but is "
                              "not partitioned";
    if (getActualBuffer().size() != getOutputs().size())
      return emitOpError()
             << "has '" << name
             << "', which need one 'actualBuffer' for each of its "
             << getOutputs().size() << " outputs, not "
             << getActualBuffer().size();
  }
  if (localOutputs && deferredOutputs)
    for (int64_t index : localOutputs.asArrayRef())
      if (llvm::is_contained(deferredOutputs.asArrayRef(), index))
        return emitOpError() << "has output " << index
                             << " in both 'localOutputs' and "
                                "'deferredOutputs'";
  if (sendRows) {
    ArrayRef<int64_t> messages = sendRows.asArrayRef();
    if (messages.size() % 4 != 0)
      return emitOpError() << "needs four numbers for each message of "
                              "'sendRows': output, node, first row, end";
    for (; !messages.empty(); messages = messages.drop_front(4)) {
      if (messages[0] < 0 ||
          messages[0] >= static_cast<int64_t>(getOutputs().size()))
        return emitOpError() << "'sendRows' entry " << messages[0]
                             << " is not the index of one of its "
                             << getOutputs().size() << " outputs";
      if (messages[1] < 0)
        return emitOpError()
               << "'sendRows' names a node " << messages[1] << " below 0";
      if (messages[2] < outRanges[0] || messages[2] > messages[3] ||
          messages[3] > outRanges[1])
        return emitOpError()
               << "'sendRows' has the rows [" << messages[2] << ", "
               << messages[3] << "), which are not in 'outRanges' ["
               << outRanges[0] << ", " << outRanges[1] << ")";
    }
  }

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

#define GET_OP_CLASSES
#include "dialect/Ops.cpp.inc"

#include "includes/dhirOps.h"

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
    mlir::DenseI64ArrayAttr inpRanges, ::mlir::ValueRange outputs,
    mlir::DenseI64ArrayAttr outRanges, mlir::ValueRange actualBuffers,
    function_ref<void(OpBuilder &, Location, mlir::ValueRange)> bodyBuilder) {
  state.addTypes(resType);
  state.addOperands(inputs);
  state.addOperands(outputs);
  state.addOperands(actualBuffers);

  Properties &props = state.getOrAddProperties<Properties>();
  props.target = target;
  props.inpRanges = inpRanges;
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
      if (field.getName() != "name" && field.getName() != "type")
        return entryError()
               << "has an unknown key '" << field.getName().getValue()
               << "' (expected 'type' and, optionally, 'name')";
    auto type = dyn_cast_or_null<TypeAttr>(dict.get("type"));
    if (!type)
      return entryError() << "needs a type attribute 'type'";
    if (Attribute name = dict.get("name"); name && !isa<StringAttr>(name))
      return entryError() << "has a 'name' that is not a string";
    if (type.getValue() != arg.getType())
      return entryError() << "has type " << type.getValue()
                          << " but the body's argument " << index
                          << " has type " << arg.getType();
  }
  return success();
}

#define GET_OP_CLASSES
#include "dialect/Ops.cpp.inc"

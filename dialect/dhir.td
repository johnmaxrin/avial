
include "mlir/IR/DialectBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/BuiltinAttributes.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def DhirDialect : Dialect {
    let summary = "Tasks of a program and the cluster devices they run on";
    let description = [{
      DHIR describes a program as tasks (`dhir.task`), each bound to one
      device of the cluster that the `dhir.target_devices` module attribute
      lists, inside a schedule (`dhir.schedule`, made from a function by
      convert-std-to-dhir). `dhir.replicate` and `dhir.converge` mark work to
      be partitioned into tasks. convert-dhir-to-mpi lowers a schedule to a
      function that every MPI rank runs.
    }];
    let name = "dhir";
    let cppNamespace = "mlir::dhir";
    let useDefaultTypePrinterParser = 1;
    // Checks the dhir.target_devices module attribute (see includes/clusterConfig.h).
    let hasOperationAttrVerify = 1;
}

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

class DhirDialectType<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<DhirDialect, name, traits> {
  let mnemonic = typeMnemonic;
}

def TaskRef : DhirDialectType<"TaskRef", "taskref"> {
  let summary = "The result of a dhir.task";
  let description = [{
    A handle that names a task. Nothing reads it; a task's dependences come
    from the buffers it reads and writes.
  }];
}

//===----------------------------------------------------------------------===//
// Ops
//===----------------------------------------------------------------------===//

// `attr`, stored as whatever attribute the IR gives. With the storage type of
// `attr` itself, MLIR drops a value of another type that is written in the op's
// attribute dictionary, without an error, and an optional attribute then reads
// as absent. This way the value is kept and the verifier rejects it.
class VerifiedAttr<Attr attr> : Attr<attr.predicate, attr.summary> {
  let returnType = "::mlir::Attribute";
  let convertFromStorage = "$_self";
}

// Intentionally effectful. Each evaluation is a collective, including when
// all local spans are empty or its SSA result is unused.
def AllDisjointOp : Op<DhirDialect, "all_disjoint"> {
  let summary = "Collective byte-span disjointness predicate";
  let description = [{
    Consecutive operands are pairs of host descriptors. The result is true
    on every rank exactly when every pair passes the checked span predicate
    of dhir.if_disjoint on every rank of MPI_COMM_WORLD. This operation may
    appear in uniform control flow inside a collective entry. A branch on
    its result establishes the indicated facts only in the true arm and
    only for the live descriptors supplied to the check.
  }];
  let arguments = (ins Variadic<AnyMemRef>:$buffers);
  let results = (outs I1:$agreed);
  let hasVerifier = 1;
}

def DisjointOp : Op<DhirDialect, "if_disjoint",
    [AffineScope, SingleBlockImplicitTerminator<"YieldOp">]> {
  let summary = "All ranks have disjoint byte spans for each argument pair";
  let description = [{
    Consecutive pairs of ranked host buffers must all be disjoint. Empty
    spans are disjoint. Invalid layouts and overflow vote false. Lowering
    takes the minimum of all local votes on MPI_COMM_WORLD. Only the
    distributed region may contain tasks. The ordered fallback executes
    the original loops on each rank. Each region preserves the function's
    affine scope for symbols such as a trip count loaded from memory.
  }];
  let arguments = (ins Variadic<AnyMemRef>:$buffers);
  let regions = (region SizedRegion<1>:$distributed, SizedRegion<1>:$ordered);
  let hasVerifier = 1;
}

def TaskOp : Op<DhirDialect, "task", [AttrSizedOperandSegments, SingleBlockImplicitTerminator<"YieldOp">]>
{
  let summary = "Work that runs on one device of the cluster";
  let description = [{
    The body runs on the node `target` names (a `#dlti.target_device_spec`
    from `dhir.target_devices`), on its GPU if the node has one. `inputs` are
    the values the body reads and `outputs` the memrefs it writes; the other
    nodes receive the region `outRanges` = [start, end) of them, one range
    that all the outputs share: rows of dimension 0 of the buffer, unless the
    output is a memref.subview, which is then the region. `actualBuffer` lists
    the memrefs the outputs are views of. Direct tasks transfer the
    outputs themselves.

    For an advanced shard, outputPartitionDims identifies each output axis.
    The corresponding actualBuffer is the logical destination for assembly
    or reduction. Moving a transfer needs a fresh proof on the scheduled
    tasks. The obsolete deferSync property is accepted only for old
    checkpoints and has no scheduling effect.
    A pair of index operands gives runtime [start, end) in the base buffer.
    With that pair, outRanges must be [0, 0] and is only a placeholder.

    The body may have no arguments, using the values defined above it, or one
    argument per input and output, in that order and of the same types, which
    stand for them.

    Optional attributes:
    - `name`: a label for diagnostics.
    - `needBroadcast`: true if every node needs the outputs; false, the
      default, if only node 0 does. The next two make exceptions for some; no
      output is in both.
    - `broadcastOutputs`: outputs that every node needs whatever
      `needBroadcast` says, each once, as indices into `outputs`.
    - `localOutputs`: indices into `outputs` with no immediate publication
      requirement. Actual reads and observable exits still require delivery.
    - `partitioned`: false if the other nodes receive all of each output, and
      `outRanges` is not read; true, the default, if they receive only the
      region `outRanges` gives.
    - `overwrittenOutputs`: the outputs of which the task writes every element
      and reads none first, each once, as indices into `outputs`. On a GPU,
      their contents are not copied to the device before the task.
    The discardable attribute `repId`, a signless integer, numbers the
    replication the task came from. Direct tasks require independent memory
    accesses to run in parallel, regardless of their IDs. Advanced tasks use
    the ID to propose a group whose intervals and owners are checked.
  }];
  let arguments = (
                   ins AnyAttr : $target,
                   Variadic<AnyType>: $inputs,
                   Variadic<AnyType>: $outputs,
                   DenseI64ArrayAttr:$outRanges,
                   Variadic<AnyType>: $actualBuffer,
                   Variadic<Index>: $rangeOperands,
                   OptionalAttr<VerifiedAttr<DenseI64ArrayAttr>>:$outputPartitionDims,
                   OptionalAttr<VerifiedAttr<I64Attr>>:$shardGroup,
                   OptionalAttr<VerifiedAttr<DenseI64ArrayAttr>>:$partialReduce,
                   OptionalAttr<VerifiedAttr<ArrayAttr>>:$partialReduceKinds,
                   OptionalAttr<VerifiedAttr<UnitAttr>>:$stencil,
                   OptionalAttr<VerifiedAttr<I64Attr>>:$stencilPartitionDim,
                   OptionalAttr<VerifiedAttr<I64Attr>>:$haloLeft,
                   OptionalAttr<VerifiedAttr<I64Attr>>:$haloRight,
                   // Preserve the positional bytecode slot for old tasks.
                   OptionalAttr<VerifiedAttr<UnitAttr>>:$deferSync,
                   OptionalAttr<VerifiedAttr<StrAttr>>:$name,
                   OptionalAttr<VerifiedAttr<BoolAttr>>:$needBroadcast,
                   OptionalAttr<VerifiedAttr<BoolAttr>>:$partitioned,
                   OptionalAttr<VerifiedAttr<DenseI64ArrayAttr>>:$localOutputs,
                   OptionalAttr<VerifiedAttr<DenseI64ArrayAttr>>:$broadcastOutputs,
                   OptionalAttr<VerifiedAttr<DenseI64ArrayAttr>>:$overwrittenOutputs
                   );
  let hasVerifier = 1;

  let results = (outs TaskRef : $result);
  let regions = (region SizedRegion<1> : $body);

  let builders = [
    OpBuilder<(ins "TaskRefType":$taskref, "mlir::Attribute":$target, "ValueRange":$inputs, "ValueRange":$outputs, "mlir::DenseI64ArrayAttr":$outRanges, "ValueRange": $actualBuffer, "ValueRange":$rangeOperands,
      CArg<"function_ref<void(OpBuilder &, Location, ValueRange)>",
           "nullptr">)>
  ];

}


// AutomaticAllocationScope: a function's memref.alloca ops end up in the
// schedule, which then stands for the function's stack frame.
def ScheduleOp : Op<DhirDialect, "schedule", [AutomaticAllocationScope,
    IsolatedFromAbove, SingleBlockImplicitTerminator<"YieldOp">]>
{
  let summary = "A function's body, to be run as tasks across the cluster";
  let description = [{
    Made by convert-std-to-dhir from a `func.func`: `scheduleName` is the
    function's name, and `inputs` describes its arguments: one dictionary per
    block argument, with the argument's `type` (which must be the block
    argument's type) and, optionally, its `name` (a string) and its argument
    attributes `attrs` (a dictionary, such as {llvm.noalias}). `funcAttrs`
    holds the function's other attributes, such as its `sym_visibility` and
    `llvm.emit_c_interface`.
    All ranks of MPI_COMM_WORLD collectively enter the schedule with the
    same integer and index arguments and logical memref extents. Addresses,
    descriptor offsets and strides, and alias relationships are local. A
    load by itself does not prove agreement, including at schedule entry.
    Distributed reads of entry memrefs use the contents of logical node
    zero. A ranked memref argument with the unit attribute dhir.replicated
    in its attrs dictionary promises identical initialized logical elements
    at entry. A possible write through any alias invalidates that promise.
    Serial reads continue to use local storage.
    A task may directly capture f32 and f64 arguments. Before remote
    execution, the lowering distributes those inputs from logical node
    zero. Supported scalar loads captured by tasks are delivered at their
    original load sites. Scalar delivery applies only to task uses and
    cannot justify collective participation or transfer sizes.
    convert-dhir-to-mpi turns it back into a function of that name, with
    those attributes, so the name must not be that of another symbol of the
    module.
  }];
  let regions = (region SizedRegion<1> : $body); 

  let arguments = (ins ArrayAttr:$inputs, StrAttr:$scheduleName,
                       OptionalAttr<DictionaryAttr>:$funcAttrs);
  let hasVerifier = 1;

  let builders = [
    OpBuilder<(ins  "::mlir::ArrayAttr":$inputs,"::mlir::StringAttr":$scheduleName, 
      CArg<"function_ref<void(OpBuilder &, Location, ValueRange)>",
           "nullptr">)>
  ];

}

def ReplicateOp : Op<DhirDialect, "replicate", [AttrSizedOperandSegments, SingleBlockImplicitTerminator<"YieldOp">]>
{
  let summary = "A loop to be partitioned across the cluster's devices";
  let description = [{
    dhir-lower-replicate splits the loop in its body into one task per
    device, by the devices' costs. `reads` and `writes` are the buffers the
    loop reads and writes, in the order it first accesses them.

    A unit `dhir.partition_axes` selects per-output partition axes and floor
    rounding for runtime cuts. The legacy unit `dhir.cpu_shard` has the same
    interpretation. Each output needs an independently checked store axis or
    a verified private reduction. The unit `dhir.node_zero` restricts a row
    partition to logical node zero. These three markers are mutually exclusive.
    A unit `dhir.infer_delivery` waives immediate root publication. In all
    cases `forceBroadcast` requires publication on every node.

    For row partitions the loop's iterations must be independent. Each may
    write only the row its loop index picks. The first subscript must be that
    index alone, and the buffer must have the corresponding row on every
    iteration, whether or not that iteration writes it. Each device then sends the rows of its own
    iterations. dhir-lower-replicate rejects a loop that surely breaks these
    rules, but it cannot always tell that iterations are independent.

    The loop's step must be constant. Its bounds need not be, but then each
    device works out its rows when the program runs, and the loop may use only
    the row that its index picks of the buffers it writes. The rows are then
    limited to those the buffer has, so the loop may run past its ends if a
    condition keeps the body off the buffer there.

    `replicateID` identifies the source replication in a schedule. One
    without it is given a new ID.
  }];
  let arguments = (ins
                   Variadic<AnyType>: $reads,
                   Variadic<AnyType>: $writes );

  let regions = (region SizedRegion<1> : $body); 
}

def ConvergeOp : Op<DhirDialect, "converge", [AttrSizedOperandSegments, SingleBlockImplicitTerminator<"YieldOp">]>
{
  let summary = "Stages with per-destination exit requirements";
  let description = [{
    dhir-lower-converge inlines the body. A unit `dhir.observe_exit` requires
    all ranks to see the reaching writes to every destination at exit. A
    boolean array specifies that same requirement per write operand. False
    leaves delivery to actual readers, caller visibility and explicit task
    requirements. Inlining preserves the selected deadlines with dhir.observe.
    Legacy regions without the marker retain their highest-repId direct-task
    broadcast convention. The ownership plan determines delivery for axis
    partitions inside loops.
    `reads` and `writes` are as in `dhir.replicate`.
  }];
  let arguments = (ins
                   Variadic<AnyType>: $reads,
                   Variadic<AnyType>: $writes
                    );

  let hasVerifier = 1;
  let regions = (region SizedRegion<1> : $body); 
}


// Intentionally effectful. A result-free memory read alone could be deleted
// by canonicalization before the planner imported its observation deadline.
def ObserveOp : Op<DhirDialect, "observe"> {
  let summary = "Require all ranks to see the reaching writes at this point";
  let description = [{
    Each operand imposes a serial read on every rank at this location. The
    schedule planner satisfies the observation and consumes the marker. It
    never implies a load of an unwritten element or a new write to storage.
  }];
  let arguments = (ins Variadic<AnyMemRef>:$buffers);
  let hasVerifier = 1;
}

def YieldOp : Op<DhirDialect, "yield", [Pure, ReturnLike, Terminator,
    ParentOneOf<["TaskOp", "ScheduleOp", "ReplicateOp", "ConvergeOp", "DisjointOp"]>]>
{
  let summary = "Terminates the body of a DHIR op";
}



// End of Ops


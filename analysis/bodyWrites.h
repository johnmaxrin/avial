// Which buffers a memref may point into, and which ones the body of an op
// writes.
#pragma once

#include "mlir/IR/Region.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace dhir {

class TaskOp;
struct TaskOpInfo;

// Recompute the actual task boundary effects from the current SSA revision.
// A full write discharges holes only. Reads before it still need a seed.
void collectTaskReads(TaskOp task, TaskOpInfo &info);

// Only reads through this particular operand need its initial contents on a
// separately staged device binding. Views built in the body inherit it.
bool needsInitialContents(const TaskOpInfo &info, Value binding);

// Freshness concerns the origin of the storage. Privacy additionally requires
// that every descriptor derived from it stays inside the given boundary.
bool isFreshAllocation(Value base);
DenseSet<Value> unescapedGlobalBindings(Operation *symbolTable);
bool isPrivateAllocation(Value base, Operation *bound);

// A returned descriptor makes the final version observable by the caller,
// without exposing it to unnamed readers before the return. Unknown covers
// both nonlocal storage and uses that may capture an address or descriptor.
enum class AllocationEscape { Private, Returned, Unknown };
AllocationEscape classifyAllocationEscape(Value base, Operation *bound);

// Storage follows the underlying allocation even across reinterpretation.
// Contained requires every path to stay within the named logical elements.
enum class ViewTraversal { Storage, Contained };

// The buffers a memref value may point into. Views are traced to their
// source, and arith.select, scf.if results and the base buffer of
// memref.extract_strided_metadata to every value they may forward. A mutable
// global is named by its first memref.get_global in the function or schedule; a
// memref.get_global of a constant one stands for itself, so two of them give
// two bases. With `within`, values defined outside that region are not traced
// further, and every memref.get_global in it stands for itself. Returns false
// if a source cannot be traced (e.g. a call or loop result), which it stores in
// *untraced if given: the value may then alias any buffer, and `bases` holds
// the sources that could be traced.
bool collectUnderlyingMemRefs(mlir::Value val,
                              llvm::SmallVectorImpl<mlir::Value> &bases,
                              mlir::Region *within = nullptr,
                              mlir::Value *untraced = nullptr,
                              ViewTraversal views = ViewTraversal::Storage);

// The memrefs defined outside `body` that the ops in it may write, as `body`
// names them (a view taken outside is not traced to its source), each once and
// in a deterministic order. An op whose effects are unknown, such as a call,
// may write every memref it takes. A write that cannot be traced may go to any
// memref `body` uses, and to memory `body` cannot name (then *writesUnknown is
// set, e.g. a linalg op's own operands): one through a memref of unknown
// source, through a value that is not a memref (an !llvm.ptr), by an op without
// effects that takes a pointer, or one on no particular value (writes unknown
// memory). cf.assert, vector.print and gpu.printf declare such a write only to
// stay in place, and write no buffer.
llvm::SetVector<mlir::Value> collectBodyWrites(mlir::Region &body,
                                               bool *writesUnknown = nullptr);

} // namespace dhir
} // namespace mlir

// Which linalg ops are split over the nodes, and which nodes need what they
// write.
#pragma once

#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

#include <memory>

namespace mlir {
namespace dhir {

// The dimension of `opd` that the loop dim `dp` of `op` picks alone, or -1.
int64_t getOperandSliceDim(linalg::LinalgOp op, OpOperand &opd, int64_t dp);

// The loop dim along which `op` is split if it is split over the nodes, or -1
// if it cannot be: it is then a single unpartitioned task. For an op on
// tensors, the one it will have once it is bufferized.
int64_t chooseParallelDim(linalg::LinalgOp op);

// Whether convert-linalg-to-dhir may turn the op into tasks; the others run on
// every rank as non-task ops. LinalgDistribution decides which of these ops do
// become tasks; those in a loop always do.
bool becomesLinalgTasks(linalg::LinalgOp op);

// The op whose body LinalgDistribution searches for the readers of what
// `producer` writes: its function or schedule. Only ops in there can use the
// same values.
Operation *linalgDistributionScope(Operation *producer);

// Whether `op`, or each of its tiles along `parallelDim` (-1 for none), writes
// every element of its output `init` and reads none of them: the payload does
// not use the output's value, nor the buffer by itself, and the iterations
// cover the output.
bool overwritesInit(linalg::LinalgOp op, OpOperand &init, int64_t parallelDim);

// The dimension of the rows that `copy` is made of: the outermost one of more
// than one element, or the last one; -1 if the copy has no dimensions, or their
// sizes are not known.
int64_t getCopyRowDim(memref::CopyOp copy);

// How the linalg ops of a function are distributed, and which nodes need what
// they write. Decided once, before any of the ops is converted.
class LinalgDistribution {
public:
  // Which nodes need all of what an op wrote. Each includes the one before it:
  // the needs of several readers are combined with std::max.
  enum class Need { None, NodeZero, EveryNode };

  // `devices`: the cluster's, which decide each node's share of a split op.
  // `callWork`: the work that a CPU node does in the time of a message without
  // contents; 0 for free communication, so that every op is split that can be.
  static FailureOr<std::unique_ptr<LinalgDistribution>>
  get(Operation *scope, ArrayRef<TargetDeviceSpecAttr> devices,
      int64_t callWork);
  ~LinalgDistribution();

  // Whether the op becomes tasks; otherwise every node runs it, or, if it is in
  // the body of another linalg op, whatever runs that one.
  bool becomesTasks(linalg::LinalgOp op) const;

  // The others take only ops that become tasks.

  // The loop dim over which the op is split, or -1.
  int64_t parallelDim(linalg::LinalgOp op) const;
  // The memrefs that `op` writes, and which nodes need all of what it writes to
  // each.
  ArrayRef<Value> outputs(linalg::LinalgOp op) const;
  ArrayRef<Need> needs(linalg::LinalgOp op) const;

  // A memref.copy that would run in full on every node, although each node uses
  // only some rows of what it writes: those of getCopyRowDim, `rows` having
  // the first one of each node and the one after its last.
  struct PartialCopy {
    memref::CopyOp copy;
    SmallVector<int64_t> rows;
  };
  ArrayRef<PartialCopy> partialCopies() const;

private:
  class Analysis;
  explicit LinalgDistribution(std::unique_ptr<Analysis> analysis);

  std::unique_ptr<Analysis> analysis;
};

} // namespace dhir
} // namespace mlir

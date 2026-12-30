#pragma once

#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include <memory>

namespace mlir::memref {
class CopyOp;
}

namespace mlir::dhir {

// A complete adjacent slab assembly, starting with the last copy.
SmallVector<memref::CopyOp, 2> coveringCopies(memref::CopyOp last, Value base);

// A promise about the initial version. Callers check for clobbers on the
// paths from entry to the read before relying on it.
bool hasReplicatedEntryPromise(BlockArgument arg);
// A direct entry read can rely on the promise only before a possible clobber.
bool hasCurrentEntryPromise(BlockArgument arg, Operation *read);

// Replicated means that all nodes already hold the current contents. Scheduled
// is a conditional fact, usable only by the planner that supplied the writers
// and will discharge their obligations against the final reader placements.
enum class Availability { Unknown, NodeZero, Replicated, Scheduled };

// A producer with known memory effects. On completion each output covers its
// entire view or requires the old view. The client supplies all reads,
// including old outputs and in-place inputs. Only an unconditional local
// initializer with common inputs can supply replicated contents directly.
struct BufferWriter {
  SmallVector<Value> reads, outputs;
  bool replicated = false;
};
using BufferWriters = DenseMap<Operation *, BufferWriter>;

class BufferAvailability {
  class Analysis;
  std::unique_ptr<Analysis> analysis;

public:
  explicit BufferAvailability(
      Operation *scope, const BufferWriters &writers = BufferWriters(),
      const DenseSet<Value> &unescaped = DenseSet<Value>(),
      const DenseSet<Operation *> &entryCopies = {});
  ~BufferAvailability();
  // One immutable scope. A view must select the same logical coordinates on
  // participating nodes, independently established by RankAgreement.
  Availability before(Operation *op, Value base) const;
  bool canSupply(Operation *op, Value view, Value base) const;
};
} // namespace mlir::dhir

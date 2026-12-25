// Declares dhir-lower-replicate; see dialect/passes.td.
#pragma once

#include "mlir/Pass/Pass.h"

namespace mlir {
class RewritePatternSet;
namespace dhir {

void addShardLowering(RewritePatternSet &patterns, bool histogram,
                      bool profitability, bool print);

#define GEN_PASS_DECL_LOWERREPLICATEOPPASS
#include "dialect/Passes.h.inc"

} // namespace dhir
} // namespace mlir

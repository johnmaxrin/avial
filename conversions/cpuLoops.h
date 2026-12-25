#pragma once

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>

namespace mlir::dhir {

void selectCpuLoops(func::FuncOp func, int64_t &repId);
SmallVector<scf::ForOp> collectScfSiblings(func::FuncOp func);
void wrapScfSibling(scf::ForOp loop, int64_t &repId);
bool splitCpuOutputs(func::FuncOp func);

} // namespace mlir::dhir

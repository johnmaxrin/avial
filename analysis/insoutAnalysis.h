#pragma once
// Ins/outs analysis: which memrefs an op reads (ins) and writes (outs).
//   - getInsandOut(op): every memref from outside op that an op inside it
//     declares to read or write (MemoryEffectOpInterface), as far as it can be
//     traced. Used by --affine-to-dhir to build the operands of
//     dhir.replicate/converge.
//   - InsOutsAnalysis(scheduleOp): only the schedule's block arguments that
//     are used by memref.load/store inside it.

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/SetVector.h"

#include "analysis/bodyWrites.h"

#include "includes/dhirOps.h"
#include "includes/dhirDialect.h"

struct InsOutsAnalysis {
  llvm::SetVector<mlir::Value> ins;
  llvm::SetVector<mlir::Value> outs;

  InsOutsAnalysis(mlir::Operation *op) {
    if (auto schOp = mlir::dyn_cast<mlir::dhir::ScheduleOp>(op)) {
      if (mlir::Block *block = &schOp.getRegion().front()) {
        llvm::SmallVector<mlir::Value> schArgs(
            block->args_begin(), block->args_end()); // Global Objects
        schOp.walk([&](mlir::Operation *nestedOp) {
          if (auto load = mlir::dyn_cast<mlir::memref::LoadOp>(nestedOp))
            collect(nestedOp, schArgs, ins);

          else if (auto store = mlir::dyn_cast<mlir::memref::StoreOp>(nestedOp))
            collect(nestedOp, schArgs, outs);
        });
      } else
        llvm::errs() << "InsOuts Analysis Error: Empty Region!\n";
    } else
      llvm::errs() << "Use InsOuts Analysis with ScheduleOp!\n";
  }

  void collect(mlir::Operation *op, llvm::ArrayRef<mlir::Value> schArgs,
               llvm::SetVector<mlir::Value> &vec) {
    for (auto operand : op->getOperands()) {
      for (auto arg : schArgs) {
        if (operand == arg)
          vec.insert(arg);
      }
    }
  }

  void print(llvm::raw_ostream &os) const {
    os << "=== Ins (block args used in loads) ===\n";
    for (auto v : ins) {
      v.print(os);
      os << "\n";
    }

    os << "=== Outs (block args used in stores) ===\n";
    for (auto v : outs) {
      v.print(os);
      os << "\n";
    }
  }

  // Returns the memrefs read (result[0]) and written (result[1]) inside op,
  // each in order of first access. The order becomes the operand order of the
  // ops built from the result, so it must be deterministic.
  static llvm::SmallVector<llvm::SmallVector<mlir::Value>>
  getInsandOut(mlir::Operation *op) {
    llvm::SmallVector<llvm::SmallVector<mlir::Value>> result(2);
    // SetVector keeps walk order. A hash set would order values by pointer,
    // which changes from run to run and makes the emitted IR nondeterministic.
    llvm::SetVector<mlir::Value> insSet;
    llvm::SetVector<mlir::Value> outsSet;

    // A buffer that `op` allocates itself is not listed, nor is a global it
    // names itself (affine-to-dhir leaves only constant ones in a loop). One it
    // accesses through a view it makes is listed under the name that `op` takes
    // it by: the result must be usable as operands of an op around `op`.
    auto insert = [&](mlir::Value memref, llvm::SetVector<mlir::Value> &set) {
      llvm::SmallVector<mlir::Value> bases;
      collectUnderlyingMemRefs(memref, bases, &op->getRegion(0));
      for (mlir::Value base : bases)
        if (!op->isAncestor(base.getParentRegion()->getParentOp()))
          set.insert(base);
    };
    op->walk([&](mlir::MemoryEffectOpInterface nestedOp) {
      llvm::SmallVector<mlir::MemoryEffects::EffectInstance> effects;
      nestedOp.getEffects(effects);
      for (const mlir::MemoryEffects::EffectInstance &effect : effects) {
        mlir::Value value = effect.getValue();
        if (!value || !mlir::isa<mlir::BaseMemRefType>(value.getType()))
          continue;
        if (mlir::isa<mlir::MemoryEffects::Read>(effect.getEffect()))
          insert(value, insSet);
        else if (mlir::isa<mlir::MemoryEffects::Write>(effect.getEffect()))
          insert(value, outsSet);
      }
    });

    // A memref that is both read and written is reported only as a write.
    insSet.remove_if([&](mlir::Value v) { return outsSet.contains(v); });

    result[0].assign(insSet.begin(), insSet.end());
    result[1].assign(outsSet.begin(), outsSet.end());
    return result;
  }
};

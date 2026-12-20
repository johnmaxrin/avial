#pragma once

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"

#include "includes/dhirOps.h"

// The buffers a memref value may point into. Views are traced to their
// source, and arith.select, scf.if results and the base buffer of
// memref.extract_strided_metadata to every value they may forward. With
// `within`, values defined outside that region are not traced further. Returns
// false if a source cannot be traced (e.g. a call or loop result), which it
// stores in *untraced if given: the value may then alias any buffer.
inline bool collectUnderlyingMemRefs(mlir::Value val,
                                     llvm::SmallVectorImpl<mlir::Value> &bases,
                                     mlir::Region *within = nullptr,
                                     mlir::Value *untraced = nullptr) {
  auto fail = [&](mlir::Value v) {
    if (untraced)
      *untraced = v;
    return false;
  };
  llvm::SmallVector<mlir::Value> worklist{val};
  llvm::DenseSet<mlir::Value> visited;
  while (!worklist.empty()) {
    mlir::Value v = worklist.pop_back_val();
    if (!visited.insert(v).second)
      continue;
    if (within && !within->isAncestor(v.getParentRegion())) {
      bases.push_back(v);
      continue;
    }
    mlir::Operation *defOp = v.getDefiningOp();
    if (!defOp) {
      // A schedule or function argument; region arguments (loop iter_args)
      // may carry any buffer. A dhir.task body's argument stands for the
      // task's input or output of its index.
      mlir::Operation *owner = v.getParentRegion()->getParentOp();
      auto task = mlir::dyn_cast<mlir::dhir::TaskOp>(owner);
      unsigned index = mlir::cast<mlir::BlockArgument>(v).getArgNumber();
      if (mlir::isa<mlir::dhir::ScheduleOp, mlir::func::FuncOp>(owner))
        bases.push_back(v);
      else if (task &&
               index < task.getInputs().size() + task.getOutputs().size())
        worklist.push_back(task->getOperand(index));
      else
        return fail(v);
      continue;
    }
    if (auto view = mlir::dyn_cast<mlir::ViewLikeOpInterface>(defOp)) {
      worklist.push_back(view.getViewSource());
      continue;
    }
    if (auto meta =
            mlir::dyn_cast<mlir::memref::ExtractStridedMetadataOp>(defOp)) {
      worklist.push_back(meta.getSource());
      continue;
    }
    if (auto select = mlir::dyn_cast<mlir::arith::SelectOp>(defOp)) {
      worklist.push_back(select.getTrueValue());
      worklist.push_back(select.getFalseValue());
      continue;
    }
    if (auto ifOp = mlir::dyn_cast<mlir::scf::IfOp>(defOp)) {
      unsigned idx = mlir::cast<mlir::OpResult>(v).getResultNumber();
      if (ifOp.getElseRegion().empty())
        return fail(v);
      worklist.push_back(ifOp.thenYield().getOperand(idx));
      worklist.push_back(ifOp.elseYield().getOperand(idx));
      continue;
    }
    // A fresh buffer (alloc, alloca) or a global is its own base.
    auto effects = mlir::dyn_cast<mlir::MemoryEffectOpInterface>(defOp);
    if (mlir::isa<mlir::memref::GetGlobalOp>(defOp) ||
        (effects &&
         effects.getEffectOnValue<mlir::MemoryEffects::Allocate>(v))) {
      bases.push_back(v);
      continue;
    }
    return fail(v);
  }
  return true;
}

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
inline llvm::SetVector<mlir::Value>
collectBodyWrites(mlir::Region &body, bool *writesUnknown = nullptr) {
  llvm::SetVector<mlir::Value> captured, writes;
  mlir::getUsedValuesDefinedAbove(body, captured);
  captured.remove_if([](mlir::Value v) {
    return !mlir::isa<mlir::BaseMemRefType>(v.getType());
  });
  // A dhir.task's body may use its inputs and outputs through its arguments.
  if (auto task = mlir::dyn_cast<mlir::dhir::TaskOp>(body.getParentOp()))
    for (mlir::BlockArgument arg : body.front().getArguments())
      if (!arg.use_empty() && mlir::isa<mlir::BaseMemRefType>(arg.getType()))
        captured.insert(task->getOperand(arg.getArgNumber()));
  bool anyUnknown = false;
  auto untraceable = [&]() {
    anyUnknown = true;
    writes.insert(captured.begin(), captured.end());
  };

  body.walk([&](mlir::Operation *op) {
    llvm::SmallVector<mlir::Value> written;
    bool writesUnknown = false;
    if (auto effects = mlir::dyn_cast<mlir::MemoryEffectOpInterface>(op)) {
      llvm::SmallVector<mlir::MemoryEffects::EffectInstance> instances;
      effects.getEffects(instances);
      for (const mlir::MemoryEffects::EffectInstance &effect : instances) {
        if (!mlir::isa<mlir::MemoryEffects::Write>(effect.getEffect()))
          continue;
        mlir::Value value = effect.getValue();
        if (value && mlir::isa<mlir::BaseMemRefType>(value.getType()))
          written.push_back(value);
        else if (value || !mlir::isa<mlir::cf::AssertOp, mlir::vector::PrintOp,
                                     mlir::gpu::PrintfOp>(op))
          writesUnknown = true;
      }
    } else if (!op->hasTrait<mlir::OpTrait::HasRecursiveMemoryEffects>()) {
      for (mlir::Value operand : op->getOperands()) {
        if (mlir::isa<mlir::BaseMemRefType>(operand.getType()))
          written.push_back(operand);
        else if (mlir::isa<mlir::LLVM::LLVMPointerType>(operand.getType()))
          writesUnknown = true;
      }
    }
    if (writesUnknown) {
      untraceable();
      return;
    }
    for (mlir::Value value : written) {
      llvm::SmallVector<mlir::Value> bases;
      if (!collectUnderlyingMemRefs(value, bases, &body)) {
        untraceable();
        continue;
      }
      // The other bases are buffers of the body itself.
      for (mlir::Value base : bases)
        if (captured.contains(base))
          writes.insert(base);
    }
  });
  if (writesUnknown)
    *writesUnknown = anyUnknown;
  return writes;
}

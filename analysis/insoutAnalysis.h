#pragma once

// Create a new analysis for getting the ins and outs of a task;
// We will only worry about the global objects for now;
// We will only worry about the loads and stores ops for now;

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/BuiltinOps.h"

#include "includes/dhirOps.h"
#include "includes/dhirDialect.h"

#include "llvm/ADT/SetVector.h"

struct InsOutsAnalysis
{
    // Create a function that will return all reads and writes inside a
    // certain Op. Say Affine.for
    // If a memref is in both read and write, it only appears in write
    // Returns: result[0] = reads (ins), result[1] = writes (outs)
    static llvm::SmallVector<llvm::SmallVector<mlir::Value>> getInsandOut(mlir::Operation *op)
    {
        llvm::SmallVector<llvm::SmallVector<mlir::Value>> result(2);
        llvm::SetVector<mlir::Value> insSet;
        llvm::SetVector<mlir::Value> outsSet;

        // Walk through all nested operations
        op->walk([&](mlir::Operation *nestedOp)
                 {
      // Check for affine load operations (reads)
      if (auto affineLoad = mlir::dyn_cast<mlir::affine::AffineLoadOp>(nestedOp)) {
        insSet.insert(affineLoad.getMemRef());
      }
      // Check for affine store operations (writes)
      else if (auto affineStore = mlir::dyn_cast<mlir::affine::AffineStoreOp>(nestedOp)) {
        outsSet.insert(affineStore.getMemRef());
      }
      // Check for memref load operations (reads)
      else if (auto memrefLoad = mlir::dyn_cast<mlir::memref::LoadOp>(nestedOp)) {
        insSet.insert(memrefLoad.getMemRef());
      }
      // Check for memref store operations (writes)
      else if (auto memrefStore = mlir::dyn_cast<mlir::memref::StoreOp>(nestedOp)) {
        outsSet.insert(memrefStore.getMemRef());
      } });

        // If a memref is in both read and write, keep it only in write
        // Remove from insSet any memref that is also in outsSet
        llvm::SmallVector<mlir::Value> toRemove;
        for (auto val : insSet)
        {
            if (outsSet.contains(val))
            {
                toRemove.push_back(val);
            }
        }

        for (auto val : toRemove)
        {
            insSet.remove(val);
        }

        // Convert sets to vectors
        result[0].assign(insSet.begin(), insSet.end());
        result[1].assign(outsSet.begin(), outsSet.end());

        return result;
    }
};

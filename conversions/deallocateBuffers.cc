#include "conversions/deallocateBuffers.h"

#include "analysis/bodyWrites.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/MapVector.h"

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_DEALLOCATEBUFFERSPASS
#include "dialect/Passes.h.inc"

namespace {

/// The arguments of `func` whose buffers `value` may be, or a view of: an
/// arith.select or scf.if picks one of several. `*nothingElse`, if given, says
/// whether it can only be one of them: false if it may be a buffer the function
/// allocates, a global, or a value that cannot be traced (a call or loop
/// result), which may be any buffer.
static SmallVector<BlockArgument>
getFunctionArgumentRoots(Value value, func::FuncOp func,
                         bool *nothingElse = nullptr) {
  SmallVector<Value> bases;
  bool traced = collectUnderlyingMemRefs(value, bases);
  SmallVector<BlockArgument> args;
  for (Value base : bases)
    if (auto arg = dyn_cast<BlockArgument>(base);
        arg && arg.getOwner() == &func.getBody().front())
      args.push_back(arg);
  if (nothingElse)
    *nothingElse = traced && args.size() == bases.size();
  return args;
}

struct DeallocateBuffersPass
    : public impl::DeallocateBuffersPassBase<DeallocateBuffersPass> {
  // The passes of bufferization::buildBufferDeallocationPipeline before and
  // after its ownership-based-buffer-deallocation, as of LLVM 23.1
  // (BufferizationPipelines.cpp): re-sync when bumping LLVM. runOnOperation
  // runs `prepare` and ownership-based deallocation on each function that has
  // no memref.dealloc, and `finish` on the module. `prepare` is kept off the
  // other functions: its expand-realloc, which emits no dealloc, would leak the
  // buffer a memref.realloc replaces in a function that frees its own buffers.
  DeallocateBuffersPass()
      : prepare(func::FuncOp::getOperationName()),
        finish(ModuleOp::getOperationName()) {
    memref::ExpandReallocPassOptions expandReallocOptions;
    expandReallocOptions.emitDeallocs = false;
    prepare.addPass(memref::createExpandReallocPass(expandReallocOptions));
    prepare.addPass(createCanonicalizerPass());
    finish.addPass(createCanonicalizerPass());
    finish.addPass(bufferization::createBufferDeallocationSimplificationPass());
    finish.addPass(bufferization::createLowerDeallocationsPass());
    finish.addPass(createCSEPass());
    finish.addPass(createCanonicalizerPass());
  }
  DeallocateBuffersPass(const DeallocateBuffersPass &other)
      : DeallocateBuffersPassBase(other), prepare(other.prepare),
        finish(other.finish) {}

  void getDependentDialects(DialectRegistry &registry) const override {
    DeallocateBuffersPassBase::getDependentDialects(registry);
    prepare.getDependentDialects(registry);
    finish.getDependentDialects(registry);
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();

    // buffer-deallocation-pipeline assumes the caller owns a buffer a call
    // returns, but a declared function's may be a view of an argument or
    // memory it keeps: freeing it would be an invalid free.
    WalkResult external = module.walk([](func::CallOp call) {
      auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
          call, call.getCalleeAttr());
      if (!callee || !callee.isDeclaration() ||
          llvm::none_of(call.getResultTypes(), llvm::IsaPred<BaseMemRefType>))
        return WalkResult::advance();
      call.emitOpError()
          << "takes a buffer from the declared function '" << callee.getName()
          << "', which dhir-bufferize cannot free without knowing whether the "
             "caller owns it; pass it through a memref argument instead";
      return WalkResult::interrupt();
    });
    if (external.wasInterrupted())
      return signalPassFailure();

    // ownership-based-buffer-deallocation rejects memref.dealloc, so a
    // function that already frees buffers is left to free its own. For every
    // function, the arguments it frees, each with what frees it: a
    // memref.dealloc (only in a function left alone), or a call that passes it
    // to a function that frees it. What may free any of several buffers counts
    // as freeing each argument among them; one that cannot be traced (a call or
    // loop result) counts only for the arguments it visibly may be, as taking
    // it for every argument would reject functions that free none.
    SmallVector<func::FuncOp> functions, processed;
    DenseMap<Operation *, llvm::MapVector<unsigned, Operation *>> freedArgs;
    module.walk([&](func::FuncOp func) {
      if (func.isExternal())
        return;
      memref::DeallocOp existing;
      llvm::MapVector<unsigned, Operation *> freed;
      func.walk([&](memref::DeallocOp dealloc) {
        if (!existing)
          existing = dealloc;
        for (BlockArgument arg :
             getFunctionArgumentRoots(dealloc.getMemref(), func))
          freed.insert({arg.getArgNumber(), dealloc});
      });
      functions.push_back(func);
      freedArgs[func] = std::move(freed);
      if (!existing) {
        processed.push_back(func);
        return;
      }
      existing.emitWarning()
          << "'" << func.getName()
          << "' frees its own buffers; dhir-bufferize leaves deallocation in "
             "it to the function";
    });

    // The arguments a call frees: those that its callee frees, which the call
    // passes as `operand`s.
    auto forEachFreedOperand =
        [&](func::CallOp call,
            function_ref<void(unsigned, Value, Operation *)> fn) {
          auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
              call, call.getCalleeAttr());
          auto it = callee ? freedArgs.find(callee) : freedArgs.end();
          if (it == freedArgs.end())
            return;
          // A copy: `fn` may add to the callee's own list (recursion).
          SmallVector<std::pair<unsigned, Operation *>> freed(
              it->second.begin(), it->second.end());
          for (auto [index, freer] : freed)
            if (index < call.getNumOperands())
              fn(index, call.getOperand(index), freer);
        };

    // A function that passes an argument to one that frees it frees it too,
    // through any number of calls. That holds for a processed function as
    // well: ownership-based deallocation leaves its arguments to the callee.
    for (bool changed = true; changed;) {
      changed = false;
      for (func::FuncOp func : functions) {
        func.walk([&](func::CallOp call) {
          forEachFreedOperand(call, [&](unsigned, Value operand, Operation *) {
            for (BlockArgument arg : getFunctionArgumentRoots(operand, func))
              changed |=
                  freedArgs[func].insert({arg.getArgNumber(), call}).second;
          });
        });
      }
    }

    // A processed function frees a buffer it owns after its last use, a call
    // included, since a callee never owns its arguments. It owns the buffers it
    // allocates or gets from a call, and none of its own arguments, so passing
    // on what can only be arguments is fine. An operand that may also be
    // another buffer (one side of an arith.select, or a value that cannot be
    // traced) is an error: when it is that buffer, it is freed twice.
    bool doubleFree = false;
    for (func::FuncOp func : processed) {
      func.walk([&](func::CallOp call) {
        bool reported = false;
        forEachFreedOperand(call, [&](unsigned index, Value operand,
                                      Operation *freer) {
          bool onlyArguments;
          getFunctionArgumentRoots(operand, func, &onlyArguments);
          if (reported || onlyArguments)
            return;
          InFlightDiagnostic diag = call.emitOpError();
          diag << "passes a buffer to '" << call.getCallee()
               << "', which frees its argument #" << index
               << ", but dhir-bufferize frees the buffers of '"
               << func.getName()
               << "' after their last use, a call included, so the buffer "
                  "would be freed twice: free it in one of the two functions";
          if (auto through = dyn_cast<func::CallOp>(freer))
            diag.attachNote(freer->getLoc())
                << "freed by its call to '" << through.getCallee() << "'";
          else
            diag.attachNote(freer->getLoc()) << "freed here";
          reported = doubleFree = true;
        });
      });
    }
    if (doubleFree)
      return signalPassFailure();

    SymbolTableCollection symbolTables;
    for (func::FuncOp func : processed) {
      if (failed(runPipeline(prepare, func)) ||
          failed(bufferization::deallocateBuffersOwnershipBased(
              func, bufferization::DeallocationOptions(), symbolTables)))
        return signalPassFailure();
    }

    if (failed(runPipeline(finish, module)))
      signalPassFailure();
  }

  OpPassManager prepare, finish;
};

} // namespace
} // namespace dhir
} // namespace mlir

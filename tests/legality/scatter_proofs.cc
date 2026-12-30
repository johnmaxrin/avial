#include "analysis/integerScatterAnalysis.h"
#include "analysis/sccDistribution.h"
#include "analysis/shardPartition.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Parser/Parser.h"
#include <string>

using namespace mlir;
using namespace mlir::dhir;

int main() {
  DialectRegistry registry;
  registry.insert<affine::AffineDialect, arith::ArithDialect, func::FuncDialect,
                  memref::MemRefDialect, scf::SCFDialect>();
  registerAccessProofInterfaces(registry);
  MLIRContext context(registry);
  unsigned checks = 0, failures = 0;
  auto expect = [&](bool value, StringRef message) {
    ++checks;
    if (!value) {
      ++failures;
      llvm::errs() << "FAIL: " << message << "\n";
    }
  };
  auto scatter = [&](StringRef extra, bool accepted, StringRef message,
                     bool observe = false, bool poison = false,
                     bool unsignedIV = false) {
    std::string text = R"mlir(module {
      func.func @scatter(%hist: memref<?xi32>, %input: memref<?xi32>,
                         %out: memref<?xi32>, %n: index) {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c4 = arith.constant 4 : index
        scf.for %i = %c0 to %n step %c1 {
          %bin = arith.remui %i, %c4 : index
          %weight = memref.load %input[%i] : memref<?xi32>
          %old = memref.load %hist[%bin] : memref<?xi32>
          %sum = arith.addi %old, %weight )mlir";
    if (poison)
      text += "overflow<nsw> ";
    text += ": i32\n memref.store %sum, %hist[%bin] : memref<?xi32>\n";
    if (observe)
      text += "memref.store %old, %out[%i] : memref<?xi32>\n";
    text += extra.str();
    text += "\n }\n return\n }\n }";
    auto module = parseSourceString<ModuleOp>(text, &context);
    if (!module) {
      expect(false, message);
      return;
    }
    auto fn = module->lookupSymbol<func::FuncOp>("scatter");
    auto loop = *fn.getOps<scf::ForOp>().begin();
    loop.setUnsignedCmp(unsignedIV);
    llvm::SmallPtrSet<Value, 2> histograms{fn.getArgument(0)};
    auto result = analyzeIntegerScatter(loop, histograms);
    expect(result.proof.isProven() == accepted, message);
    if (accepted)
      expect(!result.runtimeDisjoint.empty(),
             "argument aliases require runtime checks");
  };
  scatter("", true, "computed independent weights");
  scatter("memref.store %weight, %out[%i] : memref<?xi32>", true,
          "ordinary output indexed by IV");
  scatter("%next = arith.addi %c2, %i : index\n"
          "memref.store %weight, %out[%next] : memref<?xi32>",
          true, "symbolic offset output");
  scatter("memref.store %weight, %out[%c0] : memref<?xi32>", false,
          "racy invariant output");
  scatter("%prev = arith.subi %i, %c1 : index\n"
          "%x = memref.load %out[%prev] : memref<?xi32>\n"
          "memref.store %x, %out[%i] : memref<?xi32>",
          false, "ordinary output recurrence");
  scatter("", false, "observed histogram value", true);
  scatter("", false, "overflow poison cannot be reassociated", false, true);
  scatter("", false, "unsigned iteration needs a different tiling rewrite",
          false, false, true);

  // Check every algebra's identity at a narrow width, where signed extrema,
  // unsigned extrema, and modular arithmetic cannot be confused.
  const std::pair<StringRef, uint64_t> identities[] = {
      {"addi", 0},    {"muli", 1},    {"minsi", 127},
      {"minui", 255}, {"maxsi", 128}, {"maxui", 0},
      {"andi", 255},  {"ori", 0},     {"xori", 0}};
  for (auto [name, bits] : identities) {
    auto kind = parseReductionKind(name);
    expect(kind && reductionIdentity(*kind, IntegerType::get(&context, 8))
                           .getValue()
                           .getZExtValue() == bits,
           name);
  }
  expect(!parseReductionKind("saturating_add"),
         "saturation is not modular addition");

  auto stale = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @stale(%h: memref<1xi32>) {
      %i = arith.constant 0 : index
      %one = arith.constant 1 : i32
      %old = memref.load %h[%i] : memref<1xi32>
      memref.store %one, %h[%i] : memref<1xi32>
      %next = arith.maxsi %old, %one : i32
      memref.store %next, %h[%i] : memref<1xi32>
      return
    }
  })mlir",
                                           &context);
  if (!stale)
    return 1;
  memref::StoreOp finalStore;
  stale->walk([&](memref::StoreOp op) { finalStore = op; });
  expect(!matchIntegerReduction(finalStore),
         "intervening effect invalidates an RMW snapshot");

  auto module = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @dependences(%a: memref<?xi32>, %n: index) {
      %one = arith.constant 1 : i32
      affine.for %i = 0 to %n {
        affine.store %one, %a[%i] : memref<?xi32>
        affine.store %one, %a[%i + 1] : memref<?xi32>
      }
      return
    }
  })mlir",
                                            &context);
  if (!module)
    return 1;
  auto fn = module->lookupSymbol<func::FuncOp>("dependences");
  auto loop = *fn.getOps<affine::AffineForOp>().begin();
  SmallVector<Operation *> stores;
  loop.walk([&](affine::AffineStoreOp op) { stores.push_back(op); });
  AliasAnalysis aliases(fn);
  expect(!noForwardDependence(stores[1], stores[0], loop, aliases).isProven(),
         "fission cannot reverse a cross-iteration WAW dependence");
  expect(noForwardDependence(stores[0], stores[1], loop, aliases).isProven(),
         "opposite direction is independent");
  auto integerLoopModule = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @integer_iv(%h: memref<?xi32>, %out: memref<?xi32>, %n: i32) {
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      %bin = arith.constant 0 : index
      scf.for %i = %zero to %n step %one : i32 {
        %index = arith.index_cast %i : i32 to index
        %old = memref.load %h[%bin] : memref<?xi32>
        %next = arith.addi %old, %one : i32
        memref.store %next, %h[%bin] : memref<?xi32>
        memref.store %one, %out[%index] : memref<?xi32>
      }
      return
    }
  })mlir",
                                                       &context);
  if (!integerLoopModule)
    return 1;
  auto integerFn = integerLoopModule->lookupSymbol<func::FuncOp>("integer_iv");
  auto integerLoop = *integerFn.getOps<scf::ForOp>().begin();
  llvm::SmallPtrSet<Value, 2> integerHistograms{integerFn.getArgument(0)};
  expect(
      !analyzeIntegerScatter(integerLoop, integerHistograms).proof.isProven(),
      "integer induction type needs a different tiling rewrite");

  // Select-based min/max and intervening disjoint store recognition.
  auto selMod = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @sel_minmax(%h: memref<?xi32>, %x: i32, %i: index) {
      %a = memref.alloc() : memref<1xi32>
      %old = memref.load %h[%i] : memref<?xi32>
      memref.store %x, %a[%i] : memref<1xi32>
      %c = arith.cmpi slt, %old, %x : i32
      %m = arith.select %c, %old, %x : i32
      memref.store %m, %h[%i] : memref<?xi32>
      memref.dealloc %a : memref<1xi32>
      return
    }
    func.func @sel_eq(%h: memref<?xi32>, %x: i32, %i: index) {
      %old = memref.load %h[%i] : memref<?xi32>
      %c = arith.cmpi eq, %old, %x : i32
      %m = arith.select %c, %old, %x : i32
      memref.store %m, %h[%i] : memref<?xi32>
      return
    }
    func.func @sel_swapped(%h: memref<?xi32>, %x: i32, %i: index) {
      %old = memref.load %h[%i] : memref<?xi32>
      %c = arith.cmpi sgt, %old, %x : i32
      %m = arith.select %c, %x, %old : i32
      memref.store %m, %h[%i] : memref<?xi32>
      return
    }
  })mlir",
                                            &context);
  if (!selMod)
    return 1;
  auto getLastStore = [&](StringRef fnName) {
    memref::StoreOp st;
    selMod->lookupSymbol<func::FuncOp>(fnName).walk(
        [&](memref::StoreOp op) { st = op; });
    return st;
  };
  auto selFn = selMod->lookupSymbol<func::FuncOp>("sel_minmax");
  AliasAnalysis selAA(selFn);
  auto m1 = matchIntegerReduction(getLastStore("sel_minmax"), &selAA);
  expect(m1 && m1->kind == IntegerReductionKind::MinS,
         "select slt with disjoint intervening store matches MinS");
  expect(!matchIntegerReduction(getLastStore("sel_minmax")),
         "without alias analysis intervening store stays rejected");
  expect(!matchIntegerReduction(getLastStore("sel_eq")),
         "eq predicate select is not a reduction combiner");
  auto m2 = matchIntegerReduction(getLastStore("sel_swapped"));
  expect(m2 && m2->kind == IntegerReductionKind::MinS,
         "swapped sgt select matches MinS");

  // Modular linear strided disjointness checks.
  auto stridedMod = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @stride(%n: index) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c3 = arith.constant 3 : index
      %c5 = arith.constant 5 : index
      scf.for %i = %c0 to %n step %c1 {
        %even = arith.muli %i, %c2 : index
        %odd = arith.addi %even, %c1 : index
        %even2 = arith.addi %even, %c2 : index
        %t1 = arith.muli %i, %c3 : index
        %t2 = arith.addi %t1, %c5 : index
        %rev = arith.subi %n, %i : index
      }
      return
    }
  })mlir",
                                                &context);
  if (!stridedMod)
    return 1;
  auto sLoop = *stridedMod->lookupSymbol<func::FuncOp>("stride")
                    .getOps<scf::ForOp>()
                    .begin();
  SmallVector<Value> sv;
  for (Operation &op : sLoop.getBody()->without_terminator())
    sv.push_back(op.getResult(0));
  // sv: 0=even(2i), 1=odd(2i+1), 2=even2(2i+2), 3=t1(3i), 4=t2(3i+5),
  // 5=rev(n-i)
  expect(disjointIterationSlices({sv[0]}, {sv[1]}, sLoop.getInductionVar())
             .isProven(),
         "2*i and 2*i+1 are residue-disjoint");
  expect(!disjointIterationSlices({sv[0]}, {sv[2]}, sLoop.getInductionVar())
              .isProven(),
         "2*i and 2*i+2 collide across iterations");
  expect(disjointIterationSlices({sv[4]}, {sv[4]}, sLoop.getInductionVar())
             .isProven(),
         "3*i+5 is injective mod 2^64");
  expect(!disjointIterationSlices({sLoop.getInductionVar()}, {sv[5]},
                                  sLoop.getInductionVar())
              .isProven(),
         "i and n-i are not disjoint across iterations");

  // The guard keeps every load in bounds, including the wrapped read of
  // element zero by iteration 256. Only the shorter loop is independent.
  auto casts = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @positions(%a: memref<16xindex>) {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %end = arith.constant 16 : index
      scf.for %i = %zero to %end step %one {
        memref.store %zero, %a[%i] : memref<16xindex>
      }
      return
    }
    func.func @casts(%a: memref<257xi32>) {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %end = arith.constant 128 : index
      %inc = arith.constant 1 : i8
      %val = arith.constant 1 : i32
      scf.for %i = %zero to %end step %one {
        %small = arith.index_cast %i : index to i8
        %j = arith.index_cast %small : i8 to index
        %next = arith.addi %small, %inc : i8
        %wide = arith.index_cast %next : i8 to index
        %ok = arith.cmpi sge, %j, %zero : index
        scf.if %ok {
          %old = memref.load %a[%j] : memref<257xi32>
          %sum = arith.addi %old, %val : i32
          memref.store %sum, %a[%i] : memref<257xi32>
        }
      }
      return
    }
  })mlir",
                                           &context);
  if (!casts)
    return 1;
  auto positions = casts->lookupSymbol<func::FuncOp>("positions");
  auto positionLoop = *positions.getOps<scf::ForOp>().begin();
  Value position = positionLoop.getInductionVar();
  auto uses = collectShardIndexUses(position);
  expect(uses && uses->size() == 1, "a single address can be rebased");
  auto store = *positionLoop.getBody()->getOps<memref::StoreOp>().begin();
  store.getValueMutable().set(position);
  expect(
      !collectShardIndexUses(position) && analyzeScfShard(positionLoop),
      "storing the index as data requires a global IV even in a legal shard");

  auto castFn = casts->lookupSymbol<func::FuncOp>("casts");
  auto castLoop = *castFn.getOps<scf::ForOp>().begin();
  expect(analyzeScfShard(castLoop).has_value(), "signed i8 covers [0, 128)");
  auto add = *castLoop.getBody()->getOps<arith::AddIOp>().begin();
  Value widened = (*add->getUsers().begin())->getResult(0);
  expect(!constantIVOffset(widened, castLoop.getInductionVar()),
         "a lossless cast does not make i8 addition lossless");
  OpBuilder builder(castLoop);
  castLoop.getUpperBoundMutable().set(
      arith::ConstantIndexOp::create(builder, castLoop.getLoc(), 257));
  expect(!analyzeScfShard(castLoop), "wrapped load overlaps an earlier write");

  // SCC cyclic-vs-acyclic separation tests.
  auto sccMod = parseSourceString<ModuleOp>(R"mlir(module {
    func.func private @opaque(memref<?x?xf32>)
    func.func @mixed(%a: memref<?x?xf32>, %n: index, %m: index) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %z = arith.constant 0.0 : f32
      %tot = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (f32) {
        %row = scf.for %j = %c0 to %m step %c1 iter_args(%s = %z) -> (f32) {
          %v = memref.load %a[%i, %j] : memref<?x?xf32>
          %ns = arith.addf %s, %v : f32
          scf.yield %ns : f32
        }
        %na = arith.addf %acc, %row : f32
        scf.yield %na : f32
      }
      return
    }
    func.func @pure_parallel(%a: memref<?xf32>, %b: memref<?xf32>, %n: index) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %z = arith.constant 0.0 : f32
      scf.for %i = %c0 to %n step %c1 {
        memref.store %z, %a[%i] : memref<?xf32>
        memref.store %z, %b[%i] : memref<?xf32>
      }
      return
    }
  })mlir",
                                            &context);
  if (!sccMod)
    return 1;
  auto mixedFn = sccMod->lookupSymbol<func::FuncOp>("mixed");
  auto mixedLoop = *mixedFn.getOps<scf::ForOp>().begin();
  auto mixedPlan =
      analyzeSCCDistribution(mixedLoop, /*allowRuntimeDisjoint=*/true);
  expect(mixedPlan.proof.isProven() && mixedPlan.materializedValues.size() == 1,
         "SCC separates nested read-only map from carried fold");
  builder.setInsertionPoint(mixedLoop.getBody()->getTerminator());
  func::CallOp::create(builder, mixedLoop.getLoc(), "opaque", TypeRange{},
                       ValueRange{mixedFn.getArgument(0)});
  expect(!analyzeSCCDistribution(mixedLoop, true).proof.isProven(),
         "SCC cannot hoist later iterations' loads across an opaque call");
  auto parLoop = *sccMod->lookupSymbol<func::FuncOp>("pure_parallel")
                      .getOps<scf::ForOp>()
                      .begin();
  expect(!analyzeSCCDistribution(parLoop, /*allowRuntimeDisjoint=*/true)
              .proof.isProven(),
         "SCC never splits pure parallel work from parallel work");

  auto sccNegMod = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @war_hazard(%a: memref<?xf32>, %n: index) -> f32 {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %z = arith.constant 0.0 : f32
      %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (f32) {
        %cond = arith.cmpf oge, %acc, %z : f32
        %na = scf.if %cond -> (f32) {
          %old = memref.load %a[%i] : memref<?xf32>
          %s = arith.addf %acc, %old : f32
          scf.yield %s : f32
        } else {
          scf.yield %acc : f32
        }
        %iv = arith.index_cast %i : index to i64
        %new = arith.sitofp %iv : i64 to f32
        memref.store %new, %a[%i] : memref<?xf32>
        scf.yield %na : f32
      }
      return %r : f32
    }
    func.func @stride0_layout(%a: memref<?x?xf32, strided<[0, 1]>>, %n: index) -> f32 {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %z = arith.constant 0.0 : f32
      %b = memref.alloc(%n) : memref<?xf32>
      %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (f32) {
        %v = memref.load %a[%i, %c0] : memref<?x?xf32, strided<[0, 1]>>
        memref.store %v, %b[%i] : memref<?xf32>
        %iv = arith.index_cast %i : index to i64
        %new = arith.sitofp %iv : i64 to f32
        %sum = arith.addf %acc, %new : f32
        memref.store %sum, %a[%i, %c0] : memref<?x?xf32, strided<[0, 1]>>
        scf.yield %sum : f32
      }
      memref.dealloc %b : memref<?xf32>
      return %r : f32
    }
  })mlir",
                                               &context);
  if (!sccNegMod)
    return 1;
  auto warLoop = *sccNegMod->lookupSymbol<func::FuncOp>("war_hazard")
                      .getOps<scf::ForOp>()
                      .begin();
  expect(!analyzeSCCDistribution(warLoop, /*allowRuntimeDisjoint=*/true)
              .proof.isProven(),
         "SCC preserves same-iteration WAR hazard from cyclic load to acyclic "
         "store");
  auto stride0Loop = *sccNegMod->lookupSymbol<func::FuncOp>("stride0_layout")
                          .getOps<scf::ForOp>()
                          .begin();
  expect(
      !analyzeSCCDistribution(stride0Loop, /*allowRuntimeDisjoint=*/true)
           .proof.isProven(),
      "SCC refuses logical separation on non-identity strided<[0,1]> layout");

  llvm::outs() << checks - failures << "/" << checks
               << " scatter/dependence checks passed\n";
  return failures ? 1 : 0;
}

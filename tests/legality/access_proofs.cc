#include "analysis/accessProof.h"
#include "analysis/placementDemand.h"
#include "analysis/regionTransfer.h"
#include "analysis/affineBandAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/StringMap.h"

using namespace mlir;
using namespace mlir::dhir;

int main() {
  DialectRegistry registry;
  registry.insert<affine::AffineDialect, arith::ArithDialect, func::FuncDialect,
                  memref::MemRefDialect, scf::SCFDialect>();
  registerAccessProofInterfaces(registry);
  MLIRContext context(registry);
  auto module = parseSourceString<ModuleOp>(R"mlir(
module {
  func.func @queries(%n: index, %m: index, %a: memref<1xindex>,
                     %b: memref<1xindex>, %matrix: memref<?x?xi32>) {
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant {test.name = "four"} 4 : index
    %c5 = arith.constant {test.name = "five"} 5 : index
    %x = arith.addi %n, %c4 {test.name = "x"} : index
    %y = arith.addi %c4, %n {test.name = "y"} : index
    %t = arith.addi %n, %c2 : index
    %z = arith.addi %t, %c2 {test.name = "z"} : index
    %shift1 = arith.shrui %x, %c2 {test.name = "shift1"} : index
    %shift2 = arith.shrui %z, %c2 {test.name = "shift2"} : index
    %different = arith.addi %n, %c5 {test.name = "different"} : index
    %d1 = arith.divui %n, %c2 {test.name = "d1"} : index
    %d2 = arith.divui %n, %c2 {test.name = "d2"} : index
    %before = memref.load %a[%c0] {test.name = "before"} : memref<1xindex>
    memref.store %n, %a[%c0] : memref<1xindex>
    %after = memref.load %a[%c0] {test.name = "after"} : memref<1xindex>
    %small = arith.index_cast %n : index to i8
    %roundtrip = arith.index_cast %small {test.name = "roundtrip"} : i8 to index
    %alloc1 = memref.alloc() {test.name = "alloc1"} : memref<1xindex>
    %alloc2 = memref.alloc() {test.name = "alloc2"} : memref<1xindex>
    %view = memref.cast %a {test.name = "view"} : memref<1xindex> to memref<?xindex>
    %base, %offset, %sizes:2, %strides:2 = memref.extract_strided_metadata %matrix
        : memref<?x?xi32> -> memref<i32>, index, index, index, index, index {test.name = "metadata"}
    memref.dealloc %alloc1 : memref<1xindex>
    memref.dealloc %alloc2 : memref<1xindex>
    return
  }
  func.func @band3(%a: memref<?x?xf32>, %k: index, %m: index, %n: index) {
    %one = arith.constant 1.0 : f32
    affine.for %r = 0 to %k {
      affine.for %i = 0 to %m {
        affine.for %j = 0 to %n {
          %old = affine.load %a[%i, %j] : memref<?x?xf32>
          %new = arith.addf %old, %one : f32
          affine.store %new, %a[%i, %j] : memref<?x?xf32>
        }
      }
    }
    return
  }
  func.func @regions(%a: memref<16x16xi32>, %n: index,
                     %huge: memref<3xi32, strided<[4611686018427387904]>>) {
    %slab = memref.subview %a[0, 0] [8, 16] [1, 1] {test.name = "slab"}
        : memref<16x16xi32> to memref<8x16xi32, strided<[16, 1]>>
    %owned = memref.subview %a[0, 0] [8, 8] [1, 1] {test.name = "owned"}
        : memref<16x16xi32> to memref<8x8xi32, strided<[16, 1]>>
    %same = memref.subview %a[0, 0] [8, 8] [1, 1] {test.name = "same"}
        : memref<16x16xi32> to memref<8x8xi32, strided<[16, 1]>>
    %inside = memref.subview %a[1, 2] [4, 3] [1, 1] {test.name = "inside"}
        : memref<16x16xi32> to memref<4x3xi32, strided<[16, 1], offset: 18>>
    %otheraxis = memref.subview %a[0, 8] [8, 8] [1, 1] {test.name = "otheraxis"}
        : memref<16x16xi32> to memref<8x8xi32, strided<[16, 1], offset: 8>>
    %stride = memref.subview %a[0, 0] [8, 8] [2, 1] {test.name = "stride"}
        : memref<16x16xi32> to memref<8x8xi32, strided<[32, 1]>>
    %nested = memref.subview %otheraxis[0, 0] [8, 8] [1, 1] {test.name = "nested"}
        : memref<8x8xi32, strided<[16, 1], offset: 8>>
          to memref<8x8xi32, strided<[16, 1], offset: 8>>
    %dynamic = memref.subview %a[0, 0] [%n, 8] [1, 1] {test.name = "dynamic"}
        : memref<16x16xi32> to memref<?x8xi32, strided<[16, 1]>>
    %dynamic2 = memref.subview %a[0, 0] [%n, 8] [1, 1] {test.name = "dynamic2"}
        : memref<16x16xi32> to memref<?x8xi32, strided<[16, 1]>>
    return
  }
  func.func @strips(%a: memref<3x4x5x1x6xi32>, %other: memref<4x15x2xi32>) {
    %owner = memref.subview %a[0, 0, 2, 0, 0] [3, 4, 3, 1, 6] [1, 1, 1, 1, 1] {test.name = "batches"}
        : memref<3x4x5x1x6xi32> to memref<3x4x3x1x6xi32, strided<[120, 30, 6, 6, 1], offset: 12>>
    %qkv = memref.collapse_shape %a [[0], [1], [2, 3], [4]]
        : memref<3x4x5x1x6xi32> into memref<3x4x5x6xi32>
    %k = memref.subview %qkv[1, 0, 0, 0] [1, 4, 5, 6] [1, 1, 1, 1]
        : memref<3x4x5x6xi32> to memref<1x4x5x6xi32, strided<[120, 30, 6, 1], offset: 120>>
    %flat = memref.collapse_shape %k [[0, 1], [2, 3]]
        : memref<1x4x5x6xi32, strided<[120, 30, 6, 1], offset: 120>> into memref<4x30xi32, strided<[30, 1], offset: 120>>
    %heads = memref.expand_shape %flat [[0], [1, 2]] output_shape [4, 15, 2]
        : memref<4x30xi32, strided<[30, 1], offset: 120>> into memref<4x15x2xi32, strided<[30, 2, 1], offset: 120>>
    %local = memref.subview %heads[0, 6, 0] [4, 9, 2] [1, 1, 1] {test.name = "local"}
        : memref<4x15x2xi32, strided<[30, 2, 1], offset: 120>> to memref<4x9x2xi32, strided<[30, 2, 1], offset: 132>>
    %peer = memref.subview %heads[0, 0, 0] [4, 6, 2] [1, 1, 1] {test.name = "peer"}
        : memref<4x15x2xi32, strided<[30, 2, 1], offset: 120>> to memref<4x6x2xi32, strided<[30, 2, 1], offset: 120>>
    return
  }
  func.func @cuts(%a: memref<?xi32>, %x: index, %y: index, %z: index) {
    %zero = arith.constant 0 : index
    %lo = arith.maxsi %x, %zero : index
    %mid = arith.maxsi %lo, %y : index
    %hi = arith.maxsi %z, %mid : index
    %size = arith.subi %mid, %lo : index
    %left = memref.subview %a[%lo] [%size] [1] {test.name = "left"}
        : memref<?xi32> to memref<?xi32, strided<[1], offset: ?>>
    %right = memref.subview %a[%hi] [%x] [1] {test.name = "right"}
        : memref<?xi32> to memref<?xi32, strided<[1], offset: ?>>
    %unknown = memref.subview %a[%y] [%x] [1] {test.name = "unordered"}
        : memref<?xi32> to memref<?xi32, strided<[1], offset: ?>>
    %wrong = memref.subview %a[%lo] [%mid] [1] {test.name = "wrong_size"}
        : memref<?xi32> to memref<?xi32, strided<[1], offset: ?>>
    return
  }
  func.func @displacements(%a: memref<?xi32>, %i: index, %origin: index) {
    %c0 = arith.constant {test.name = "delta_zero"} 0 : index
    %c2 = arith.constant 2 : index
    %iv = arith.addi %i, %c0 {test.name = "delta_iv"} : index
    %base = arith.addi %origin, %c0 {test.name = "delta_origin"} : index
    %global = arith.addi %iv, %base : index
    %next = arith.addi %global, %c2 : index
    %read = memref.load %a[%next] {test.name = "delta_read"} : memref<?xi32>
    %small = arith.index_cast %global : index to i8
    %wide = arith.index_cast %small : i8 to index
    %narrow = memref.load %a[%wide] {test.name = "delta_narrow"} : memref<?xi32>
    %aff = affine.load %a[%i + 2] {test.name = "delta_affine"} : memref<?xi32>
    return
  }
  // One store, no loads: it conflicts with itself across every i iteration.
  func.func @self_dependence(%a: memref<1xi32>, %n: index) {
    affine.for %k = 0 to %n {
      affine.for %i = 0 to %n {
        %v = arith.index_cast %i : index to i32
        affine.store %v, %a[0] : memref<1xi32>
      }
    }
    return
  }
  func.func @may_alias(%a: memref<?xf32>, %b: memref<?xf32>, %n: index) {
    affine.for %k = 0 to %n {
      affine.for %i = 0 to %n {
        %x = affine.load %a[%i] : memref<?xf32>
        %y = affine.load %b[%k] : memref<?xf32>
        %z = arith.addf %x, %y : f32
        affine.store %z, %a[%i] : memref<?xf32>
      }
    }
    return
  }
  func.func @triangular(%a: memref<?xf32>, %n: index) {
    %one = arith.constant 1.0 : f32
    affine.for %k = 0 to %n {
      affine.for %i = 0 to affine_map<(d0) -> (d0)>(%k) {
        %x = affine.load %a[%i] : memref<?xf32>
        %y = arith.addf %x, %one : f32
        affine.store %y, %a[%i] : memref<?xf32>
      }
    }
    return
  }
  func.func @recurrence(%a: memref<?x?xf32>, %n: index) {
    affine.for %k = 1 to %n {
      affine.for %i = 1 to %n {
        %x = affine.load %a[%k - 1, %i + 1] : memref<?x?xf32>
        affine.store %x, %a[%k, %i] : memref<?x?xf32>
      }
    }
    return
  }
  func.func @carried(%a: memref<?xf32>, %n: index) {
    %one = arith.constant 1.0 : f32
    %sum = affine.for %k = 0 to %n iter_args(%s = %one) -> f32 {
      affine.for %i = 0 to %n {
        affine.store %s, %a[%i] : memref<?xf32>
      }
      %next = arith.addf %s, %one : f32
      affine.yield %next : f32
    }
    return
  }
}
)mlir",
                                            &context);
  if (!module)
    return 1;
  llvm::StringMap<Value> values;
  module->walk([&](Operation *op) {
    if (auto name = op->getAttrOfType<StringAttr>("test.name")) {
      values[name.getValue()] = op->getResult(0);
      if (name.getValue() == "metadata") {
        values["rows"] = op->getResult(2);
        values["cols"] = op->getResult(3);
      }
      op->removeAttr("test.name");
    }
  });
  unsigned failures = 0, checks = 0;
  auto expect = [&](bool condition, StringRef label) {
    ++checks;
    if (!condition) {
      llvm::errs() << "FAIL: " << label << "\n";
      ++failures;
    }
  };
  auto query = [&](StringRef a, StringRef b) {
    return equalIndexExpressions(values.lookup(a), values.lookup(b));
  };
  expect(query("x", "x").isProven(), "SSA identity");
  expect(query("x", "y").isProven(), "commuted symbolic bounds");
  expect(query("x", "z").isProven(), "reassociated symbolic bounds");
  expect(query("shift1", "shift2").isProven(),
         "symbolic proof through a pure shift");
  expect(query("d1", "d2").isProven() &&
             query("d1", "d2").reason == "structural-index-equality",
         "structural division fast path");
  expect(query("four", "five").status == ProofStatus::Disproven,
         "different constants");
  expect(query("x", "different").status == ProofStatus::Disproven,
         "different symbolic bounds");
  expect(query("before", "after").status == ProofStatus::Unknown,
         "loads across a store");
  expect(query("rows", "cols").status == ProofStatus::Unknown,
         "distinct results of one metadata op");
  expect(equalIndexExpressions(IntegerAttr::get(IndexType::get(&context), 4),
                               values.lookup("four"))
             .isProven(),
         "attribute/SSA constant");
  auto fn = module->lookupSymbol<func::FuncOp>("queries");
  expect(equalIndexExpressions(fn.getArgument(0), fn.getArgument(1)).status ==
             ProofStatus::Unknown,
         "unrelated dynamic bounds");
  expect(!equalIndexExpressions(fn.getArgument(0), values.lookup("roundtrip"))
              .isProven(),
         "narrowing cast is not an identity");
  AliasAnalysis aliases(fn);
  expect(
      disjointStorage(aliases, values.lookup("alloc1"), values.lookup("alloc2"))
          .isProven(),
      "independent allocations");
  expect(
      disjointStorage(aliases, fn.getArgument(2), fn.getArgument(3)).status ==
          ProofStatus::Unknown,
      "function arguments may alias");
  expect(!disjointStorage(aliases, fn.getArgument(2), values.lookup("view"))
              .isProven(),
         "cast aliases its source");
  auto contains = [&](StringRef a, StringRef b, bool equal = false) {
    return shardRegionContains(values.lookup(a), values.lookup(b), equal)
        .isProven();
  };
  auto regions = module->lookupSymbol<func::FuncOp>("regions");
  // Exhaustively compare an independent enumeration of cells against the
  // demand inferred for a pair of projected regions. Include empty owners,
  // crossing row/column cuts and a remote reader on logical zero.
  Value matrix = regions.getArgument(0);
  Builder builder(&context);
  auto part = [&](Value v, int axis, int lo, int hi, unsigned node) {
    return PlacedRegion{v, axis, builder.getIndexAttr(lo),
                        builder.getIndexAttr(hi), node};
  };
  for (int x = 0; x < 2; ++x)
    for (int y = 0; y < 2; ++y)
      for (int lb = 0; lb <= 5; ++lb)
        for (int ub = lb; ub <= 5; ++ub)
          for (int lo = 0; lo <= 5; ++lo)
            for (int hi = lo; hi <= 5; ++hi) {
              bool overlaps = false;
              for (int i = 0; i < 16; ++i)
                for (int j = 0; j < 16; ++j) {
                  int a = x ? j : i, b = y ? j : i;
                  overlaps |= lb <= a && a < ub && lo <= b && b < hi;
                }
              auto owner = part(matrix, x, lb, ub, 1);
              for (unsigned node : {0u, 1u, 2u}) {
                auto read = part(matrix, y, lo, hi, node);
                auto expected = !overlaps || node == 1 ? OutputDelivery::Local
                                : node == 0 ? OutputDelivery::NodeZero
                                            : OutputDelivery::EveryNode;
                expect(delivery(owner, read) == expected, "projected demand");
                expect(disjointRegions(owner, read) == !overlaps,
                       "placement-independent precedence");
              }
            }
  auto rows = part(matrix, 0, 8, 16, 1);
  PlacedRegion top{values.lookup("slab")};
  expect(delivery(rows, top) == OutputDelivery::Local,
         "already rebased view adjacent to its producer");
  rows.begin = builder.getIndexAttr(7);
  expect(delivery(rows, top) == OutputDelivery::NodeZero,
         "shifted cut intersects the rebased view");
  expect(delivery(rows, {values.lookup("stride")}) == OutputDelivery::NodeZero,
         "gapped access cannot be treated as a unit-stride rectangle");
  // The middle plane starts at a nonzero offset. Compare every pair of
  // cuts, including idle owners and cuts inside a three-head batch.
  auto strips = module->lookupSymbol<func::FuncOp>("strips");
  Value heads =
      values.lookup("local").getDefiningOp<memref::SubViewOp>().getSource();
  for (int i = 0; i <= 5; ++i)
    for (int j = i; j <= 5; ++j)
      for (int lo = 0; lo <= 15; ++lo)
        for (int hi = lo; hi <= 15; ++hi) {
          auto a = part(strips.getArgument(0), 2, i, j, 0);
          auto b = part(heads, 1, lo, hi, 1);
          bool overlap = false, covered = true;
          for (int h = lo; h < hi; ++h) {
            bool hit = i <= h / 3 && h / 3 < j;
            overlap |= hit;
            covered &= hit;
          }
          expect(disjointRegions(a, b) == !overlap &&
                     disjointRegions(b, a) == !overlap,
                 "reshaped inner strips overlap exactly at shared heads");
          expect(containsStaticRegion(a, b) == covered,
                 "every head of every row must belong to its batch owner");
        }
  PlacedRegion batches{values.lookup("batches")};
  PlacedRegion local{values.lookup("local")}, peer{values.lookup("peer")};
  expect(containsStaticRegion(batches, local) &&
             !containsStaticRegion(batches, peer) &&
             disjointRegions(batches, peer),
         "replay rebased inner slices without adding their origins twice");
  expect(!containsStaticRegion(batches, {strips.getArgument(1)}) &&
             !containsStaticRegion(batches, part(heads, 1, 6, 16, 0)) &&
             !containsStaticRegion({matrix}, {values.lookup("dynamic")}),
         "unrelated allocation, invalid endpoint or dynamic layout cannot "
         "prove coverage");
  auto carried = module->lookupSymbol<func::FuncOp>("band3");
  auto loop = *carried.getOps<affine::AffineForOp>().begin();
  Value iv = loop.getInductionVar(), buf = carried.getArgument(0);
  PlacedRegion left{buf, 0, builder.getIndexAttr(0), iv, 1};
  PlacedRegion right{buf, 0, iv, carried.getArgument(2), 0};
  expect(disjointRegions(left, right), "shared cut in one iteration");
  expect(!disjointRegions(left, right, loop), "moving cut on a backedge");
  expect(!getStaticViewLayout(regions.getArgument(2)),
         "reject an unrepresentable span before comparing intervals");
  expect(disjointStaticSubviews(values.lookup("owned"),
                                values.lookup("otheraxis")),
         "distinct column boxes despite overlapping linear spans");
  expect(
      !disjointStaticSubviews(values.lookup("owned"), values.lookup("inside")),
      "nested interval intersects the outer subview");
  expect(
      !disjointStaticSubviews(values.lookup("dynamic"), values.lookup("slab")),
      "dynamic size does not prove static separation");
  expect(disjointSubviews(values.lookup("left"), values.lookup("right")),
         "ordered dynamic cuts including empty and nonadjacent owners");
  expect(!disjointSubviews(values.lookup("left"), values.lookup("unordered")),
         "a possibly overlapping cut must retain its dependency");
  expect(!disjointSubviews(values.lookup("wrong_size"), values.lookup("right")),
         "the transfer size must be the exact difference of the cuts");
  expect(contains("owned", "same", true), "equal complete shard regions");
  expect(contains("owned", "inside"), "reader needs a contained rectangle");
  expect(!contains("owned", "inside", true),
         "contained reader is not full materialization");
  expect(!contains("owned", "otheraxis"),
         "same partition axis but different other axis");
  expect(!contains("owned", "stride"),
         "same offsets and extents but different strides");
  expect(!contains("owned", "nested"),
         "nested view uses different coordinates");
  expect(contains("dynamic", "dynamic2", true), "equal dynamic regions");
  expect(!contains("dynamic", "inside"), "unknown dynamic containment");
  expect(getSlabRegion(values.lookup("slab"), 0).has_value(),
         "full trailing dimensions form a slab");
  expect(!getSlabRegion(values.lookup("owned"), 0),
         "partial trailing dimensions are not a whole-row slab");
  expect(!getSlabRegion(values.lookup("stride"), 0),
         "non-unit stride is not a supported slab");
  auto offset = [&](StringRef name, Value origin) {
    return accessDisplacement(values.lookup(name).getDefiningOp(), 0,
                              values.lookup("delta_iv"), origin);
  };
  auto displacement = offset("delta_read", values.lookup("delta_origin"));
  expect(succeeded(displacement) && *displacement == 2,
         "base-coordinate displacement includes shard origin");
  auto affineDisplacement = offset("delta_affine", values.lookup("delta_zero"));
  expect(succeeded(affineDisplacement) && *affineDisplacement == 2,
         "affine and memref accesses share displacement proof");
  expect(failed(offset("delta_narrow", values.lookup("delta_origin"))),
         "unproven narrowing cannot define a halo radius");

  auto band = [&](StringRef name) {
    auto function = module->lookupSymbol<func::FuncOp>(name);
    return analyzeAffineBand(*function.getOps<affine::AffineForOp>().begin());
  };
  auto plan = band("band3");
  expect(plan.proof.isProven() &&
             plan.permutation == SmallVector<unsigned>({2, 0, 1}),
         "three-loop reduction moves behind both independent dimensions");
  for (StringRef name :
       {"self_dependence", "may_alias", "triangular", "recurrence", "carried"})
    expect(!band(name).proof.isProven(), name);
  auto guardedMayAlias =
      analyzeAffineBand(*module->lookupSymbol<func::FuncOp>("may_alias")
                             .getOps<affine::AffineForOp>()
                             .begin(),
                        /*allowRuntimeDisjoint=*/true);
  expect(
      guardedMayAlias.proof.isProven() &&
          guardedMayAlias.runtimeDisjoint.size() == 1,
      "may_alias band accepted only with explicit runtimeDisjoint obligation");
  auto imperfectModule = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @imperfect(%a: memref<?xf32>, %b: memref<?x?xf32>, %m: index, %n: index) {
      %zero = arith.constant 0.0 : f32
      affine.for %k = 0 to %m {
        affine.for %i = 0 to %n {
          %old = affine.load %a[%i] : memref<?xf32>
          %s = affine.for %j = 0 to %m iter_args(%acc = %old) -> f32 {
            %v = affine.load %b[%j, %i] : memref<?x?xf32>
            %next = arith.addf %acc, %v : f32
            affine.yield %next : f32
          }
          affine.store %s, %a[%i] : memref<?xf32>
        }
      }
      return
    }
  })mlir",
                                                     &context);
  if (!imperfectModule)
    return 1;
  auto impPlan = analyzeAffineBand(
      *imperfectModule->lookupSymbol<func::FuncOp>("imperfect")
           .getOps<affine::AffineForOp>()
           .begin(),
      /*allowRuntimeDisjoint=*/true);
  expect(
      impPlan.proof.isProven() && impPlan.loops.size() == 2,
      "imperfect inner header and nested iter_args stay below permuted band");
  auto dynContain = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @dyn_box(%a: memref<?x?xi32>, %n: index, %m: index) {
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %outer = memref.subview %a[0, 0] [%n, %m] [1, 1] {test.name = "outer"}
          : memref<?x?xi32> to memref<?x?xi32, strided<[?, 1]>>
      %n1 = arith.subi %n, %c1 : index
      %n2 = arith.subi %n, %c2 : index
      %inner = memref.subview %a[1, 0] [%n2, %m] [1, 1] {test.name = "inner"}
          : memref<?x?xi32> to memref<?x?xi32, strided<[?, 1], offset: ?>>
      return
    }
  })mlir",
                                                &context);
  if (!dynContain)
    return 1;
  Value dynOuter, dynInner;
  dynContain->walk([&](Operation *op) {
    if (auto nm = op->getAttrOfType<StringAttr>("test.name")) {
      if (nm.getValue() == "outer")
        dynOuter = op->getResult(0);
      if (nm.getValue() == "inner")
        dynInner = op->getResult(0);
    }
  });
  expect(!shardRegionContains(dynOuter, dynInner, false).isProven(),
         "unbounded dynamic n-2 may be negative so containment stays unproven");
  // Exchange replay is independent of the rank permutation. Enumerate
  // small logical owner cuts, including omitted interior/last owners.
  auto world = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @exchange(%a: memref<7x4xf32>, %b: memref<7x?xf32>, %n: index) {
      return
    }
  })mlir",
                                           &context);
  if (!world)
    return 1;
  auto exchange = world->lookupSymbol<func::FuncOp>("exchange");
  OpBuilder b(exchange.front().getTerminator());
  auto loc = exchange.getLoc();
  auto slab = [&](Value base, int64_t start, int64_t length, bool full = true) {
    SmallVector<OpFoldResult> offsets{b.getIndexAttr(start), b.getIndexAttr(0)};
    SmallVector<OpFoldResult> sizes{b.getIndexAttr(length),
                                    full ? memref::getMixedSize(b, loc, base, 1)
                                         : exchange.getArgument(2)};
    SmallVector<OpFoldResult> strides(2, b.getIndexAttr(1));
    return memref::SubViewOp::create(b, loc, base, offsets, sizes, strides)
        .getResult();
  };
  auto replay = [&](ArrayRef<TaskOutputRegion> inputs,
                    ArrayRef<RegionTransfer> actions) {
    ScopedDiagnosticHandler silence(&context,
                                    [](Diagnostic &) { return success(); });
    return succeeded(verifyRegionExchange(loc, inputs, 4, actions));
  };
  for (bool dynamic : {false, true}) {
    Value base = exchange.getArgument(dynamic ? 1 : 0);
    for (int lo = 1; lo < 7; ++lo)
      for (int hi = lo; hi < 7; ++hi) {
        SmallVector<TaskOutputRegion> input{{slab(base, 0, lo), 0, true}};
        if (lo < hi)
          input.push_back({slab(base, lo, hi - lo), 1, true});
        input.push_back({slab(base, hi, 7 - hi), 2, true});
        auto plan = planRegionExchange(input, 4);
        auto kind =
            dynamic ? RegionTransfer::AllgatherRows : RegionTransfer::Allgather;
        expect(replay(input, plan) && plan.size() == 1 &&
                   plan[0].protocol == kind,
               "one collective covers adjacent rows");
        if (plan.size() != 1 || plan[0].counts.size() != 4)
          return 1;
        int64_t factor = dynamic ? 1 : 4;
        SmallVector<int64_t> expected{factor * lo, factor * (hi - lo),
                                      factor * (7 - hi), 0};
        expect(plan[0].counts == expected,
               "counts retain zero logical node slots");
        auto wrong = plan;
        wrong[0].counts[0]--;
        wrong[0].counts[1]++;
        expect(!replay(input, wrong), "moved cut rejected");
        wrong = plan;
        wrong[0].sources.pop_back();
        expect(!replay(input, wrong), "missing last contributor rejected");
        wrong = plan;
        wrong[0].protocol = RegionTransfer::Gather;
        expect(!replay(input, wrong), "downgraded publication rejected");
        wrong = plan;
        wrong[0].base = exchange.getArgument(dynamic ? 0 : 1);
        expect(!replay(input, wrong), "wrong base rejected");
        expect(!replay(input, {}), "absent action rejected");
      }
  }
  Value dyn = exchange.getArgument(1);
  for (Value last :
       {slab(dyn, 3, 3), slab(dyn, 4, 3), slab(dyn, 3, 4, false)}) {
    SmallVector<TaskOutputRegion> input{{slab(dyn, 0, 3), 0, true},
                                        {last, 2, true}};
    auto plan = planRegionExchange(input, 4);
    expect(plan.size() == 2 && replay(input, plan),
           "a missing tail, gap or unproved width keeps exact broadcasts");
  }
  llvm::outs() << checks - failures << "/" << checks
               << " access/band checks passed\n";
  return failures ? 1 : 0;
}

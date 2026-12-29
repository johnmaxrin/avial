// REQUIRES: tier0
// DHIR-CATEGORY: kernel placement
// RUN: %dhir_opt %s --dhir-attach-topology=config=%configs/system_config_2_cpu.json --convert-affine-to-dhir='include-mapped=true' --verify-diagnostics | FileCheck %s
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --affine-to-dhir --linalg-to-dhir --distribute-min-work=0 --verify-diagnostics -o /dev/null
// RUN: sed '/expected-/d' %s > %t.single
// RUN: %dhir_opt %t.single %configs/system_config_1_cpu.json --affine-to-dhir --linalg-to-dhir --verify-diagnostics -o /dev/null

// Moving just one end of the transposed read to root still requires sending
// the gapped view. The pair must move together. The earlier dynamic kernel
// already ran on root for its own reason. The common fill needs no warning.
// CHECK-LABEL: func.func @group(
// CHECK-COUNT-3: name = "unpartitioned"
func.func @group(%a: memref<8x8xf32>, %out: memref<8x8xf32>,
                 %src: memref<?xf32>, %dst: memref<?xf32>) {
  %t = memref.alloc() : memref<8x16xf32>
  %zero = arith.constant 0.0 : f32
  linalg.fill ins(%zero : f32) outs(%t : memref<8x16xf32>)
  %v = memref.subview %t[0, 0] [8, 8] [1, 1] : memref<8x16xf32> to memref<8x8xf32, strided<[16, 1]>>
  // expected-warning @below {{DHIR distribution fallback to logical node 0 for 'linalg.add' in @group (cannot prove a static trip count for the split)}}
  linalg.add ins(%src, %src : memref<?xf32>, memref<?xf32>) outs(%dst : memref<?xf32>)
  // expected-warning @below {{fallback to logical node 0 for 'linalg.add' in @group (the split requires an unsupported buffer transfer)}}
  linalg.add ins(%a, %a : memref<8x8xf32>, memref<8x8xf32>) outs(%v : memref<8x8xf32, strided<[16, 1]>>)
  // expected-warning @below {{fallback to logical node 0 for 'linalg.transpose' in @group (the split requires an unsupported buffer transfer)}}
  linalg.transpose ins(%v : memref<8x8xf32, strided<[16, 1]>>) outs(%out : memref<8x8xf32>) permutation = [1, 0]
  memref.dealloc %t : memref<8x16xf32>
  return
}

// CHECK-LABEL: func.func @unknown_control(
// CHECK-NOT: "dhir.task"
// CHECK: linalg.add
func.func @unknown_control(%a: memref<8xf32>, %out: memref<8xf32>, %flags: memref<1xi1>) {
  %c0 = arith.constant 0 : index
  %c = memref.load %flags[%c0] : memref<1xi1>
  scf.if %c {
    // expected-warning @below {{fallback to ordered execution for 'linalg.add' in @unknown_control (cannot prove uniform control, bounds and buffer shapes)}}
    linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%out : memref<8xf32>)
  }
  return
}

// Rejected during discovery, before there is a placement to print.
// CHECK-LABEL: func.func @cross_iteration(
// CHECK-NOT: "dhir.replicate"
// CHECK: scf.for
func.func @cross_iteration(%a: memref<8xf32>) {
  %one = arith.constant 1 : index
  %end = arith.constant 8 : index
  // expected-warning @below {{fallback to ordered execution for 'scf.for' in @cross_iteration (a read may depend on another iteration's write)}}
  scf.for %i = %one to %end step %one {
    %prev = arith.subi %i, %one : index
    %v = memref.load %a[%prev] : memref<8xf32>
    memref.store %v, %a[%i] : memref<8xf32>
  }
  return
}

// A column split has no whole-loop row recipe for node zero.
// CHECK-LABEL: func.func @axis_only(
// CHECK-NOT: "dhir.replicate"
// CHECK: scf.for
func.func @axis_only(%out: memref<2x8xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  // expected-note @below {{required buffer is defined here}}
  %tmp = memref.alloc() : memref<2x8xf32>
  %v0 = arith.constant 1.0 : f32
  memref.store %v0, %tmp[%c0, %c0] : memref<2x8xf32>
  // expected-warning @below {{fallback to ordered execution for 'scf.for' in @axis_only (cannot prove input availability on peer nodes)}}
  scf.for %i = %c0 to %c8 step %c1 {
    %v = memref.load %tmp[%c0, %c0] : memref<2x8xf32>
    memref.store %v, %out[%c0, %i] : memref<2x8xf32>
  }
  memref.dealloc %tmp : memref<2x8xf32>
  return
}

// SCC separation recovers the map. Its ordered fold is intentional.
// CHECK-LABEL: func.func @split_fold(
// CHECK: "dhir.replicate"
// CHECK: dhir.serialReplicated
func.func @split_fold(%a: memref<?x?xf32>, %n: index, %m: index, %out: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f32
  %tot = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> f32 {
    %row = scf.for %j = %c0 to %m step %c1 iter_args(%s = %zero) -> f32 {
      %v = memref.load %a[%i, %j] : memref<?x?xf32>
      %ns = arith.addf %s, %v : f32
      scf.yield %ns : f32
    }
    %na = arith.addf %acc, %row : f32
    scf.yield %na : f32
  }
  memref.store %tot, %out[%c0] : memref<1xf32>
  return
}

// Interchange needs an entry guard. A reinterpretation prevents that guard,
// so the original function body replaces the entire tentative transform.
// CHECK-LABEL: func.func @restore_band(
// CHECK-NOT: "dhir.
// CHECK: affine.for
// CHECK: affine.for
// expected-warning @below {{fallback to ordered execution for transformed loops in @restore_band (argument disjointness cannot be checked safely)}}
func.func @restore_band(%a: memref<?xf32>, %n: index, %b: memref<?xf32>) {
  %view = memref.reinterpret_cast %a to offset: [0], sizes: [1], strides: [1] : memref<?xf32> to memref<1xf32>
  affine.for %r = 0 to %n {
    affine.for %i = 0 to %n {
      %old = memref.load %a[%i] : memref<?xf32>
      %bias = memref.load %b[%r] : memref<?xf32>
      %next = arith.addf %old, %bias : f32
      memref.store %next, %a[%i] : memref<?xf32>
    }
  }
  return
}

// A single point cannot benefit from distribution.
// CHECK-LABEL: func.func @one_point(
// CHECK: name = "unpartitioned"
func.func @one_point(%x: memref<1xf32>, %out: memref<1xf32>) {
  linalg.add ins(%x, %x : memref<1xf32>, memref<1xf32>) outs(%out : memref<1xf32>)
  return
}

// REQUIRES: tier0
// DHIR-CATEGORY: kernel placement
// RUN: split-file %s %t
// RUN: %dhir_opt %t/ordinary.mlir %configs/system_config_2_cpu.json --linalg-to-dhir --std-to-dhir --dhir-to-mpi --print-distribution-decisions --dhir-comm-report -o /dev/null 2>&1 | FileCheck %s --check-prefixes=SPLIT,ORDINARY
// RUN: %dhir_opt %t/ordinary.mlir %configs/system_config_2_cpu.json --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi --print-distribution-decisions --dhir-comm-report -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPLIT
// RUN: %dhir_opt %t/ordinary.mlir %configs/system_config_2_cpu.json --linalg-to-dhir --distribute-min-work=19661 --std-to-dhir --dhir-to-mpi --print-distribution-decisions --dhir-comm-report -o /dev/null 2>&1 | FileCheck %s --check-prefixes=SPLIT,CLOSE
// RUN: sed 's/16/80/g' %t/ordinary.mlir > %t/tie.mlir
// RUN: %dhir_opt %t/tie.mlir %configs/system_config_2_cpu.json --linalg-to-dhir --distribute-min-work=393216 --print-distribution-decisions -o /dev/null 2>&1 | FileCheck %s --check-prefix=TIE
// RUN: %dhir_opt %t/replicated.mlir %configs/system_config_2_cpu.json --linalg-to-dhir --std-to-dhir --dhir-to-mpi --print-distribution-decisions --dhir-comm-report -o /dev/null 2>&1 | FileCheck %s --check-prefix=COMMON
// RUN: %dhir_opt %t/shared.mlir %configs/system_config_2_cpu.json --linalg-to-dhir --print-distribution-decisions -o /dev/null 2>&1 | FileCheck %s --check-prefix=JOINT
// RUN: %dhir_opt %t/shared.mlir %configs/system_config_2_cpu.json --linalg-to-dhir --distribute-min-work=8192 --std-to-dhir --dhir-to-mpi --print-distribution-decisions --dhir-comm-report -o /dev/null 2>&1 | FileCheck %s --check-prefix=SHARED
// RUN: %dhir_opt %t/tiny.mlir %configs/system_config_2_cpu.json --linalg-to-dhir --print-distribution-decisions -o /dev/null 2>&1 | FileCheck %s --check-prefix=TINY
// RUN: %dhir_opt %t/tiny.mlir %configs/system_config_2_cpu.json --linalg-to-dhir --distribute-min-work=257 --print-distribution-decisions -o /dev/null 2>&1 | FileCheck %s --check-prefix=EDGE
// RUN: %dhir_opt %t/tiny.mlir %configs/system_config_2_cpu.json --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi --print-distribution-decisions --dhir-comm-report -o /dev/null 2>&1 | FileCheck %s --check-prefix=PEERS
// RUN: %dhir_opt %t/mixed.mlir %configs/system_config_2_cpu.json --linalg-to-dhir --print-distribution-decisions -o /dev/null 2>&1 | FileCheck %s --check-prefix=MIXED
// RUN: %dhir_opt %t/mixed.mlir --dhir-attach-topology=config=%configs/system_config_2_cpu.json --dhir-pipeline='linalg-to-dhir distribute-min-work=0 print-distribution-decisions' -o /dev/null 2>&1 | FileCheck %s --check-prefix=FORCED
// RUN: %dhir_opt %t/repeated.mlir %configs/system_config_2_cpu.json --linalg-to-dhir --std-to-dhir --dhir-to-mpi --print-distribution-decisions 2>&1 | FileCheck %s --check-prefix=LOOP
// RUN: %dhir_opt %t/clobber.mlir %configs/system_config_2_cpu.json --linalg-to-dhir --distribute-min-work=8192 --std-to-dhir --dhir-to-mpi --print-distribution-decisions --dhir-comm-report -o /dev/null 2>&1 | FileCheck %s --check-prefix=FRESH

// RUN: %dhir_opt %t/bands.mlir %configs/system_config_2_cpu.json --affine-to-dhir --linalg-to-dhir --distribute-min-work=64 --print-distribution-decisions -o /dev/null 2>&1 | FileCheck %s --check-prefix=LOCAL
// RUN: %dhir_opt %t/bands.mlir %configs/system_config_2_cpu.json --affine-to-dhir --linalg-to-dhir --distribute-min-work=32 --print-distribution-decisions -o /dev/null 2>&1 | FileCheck %s --check-prefix=NEAR
// RUN: %dhir_opt %t/bands.mlir %configs/system_config_2_cpu.json --affine-to-dhir --linalg-to-dhir --distribute-min-work=0 --print-distribution-decisions -o /dev/null 2>&1 | FileCheck %s --check-prefix=ZERO
// RUN: %dhir_opt %t/bands.mlir %configs/system_config_2_cpu.json --affine-to-dhir --linalg-to-dhir --distribute-min-work=16 --std-to-dhir --lower-replicate --dhir-to-mpi --print-distribution-decisions --dhir-comm-report -o /dev/null 2>&1 | FileCheck %s --check-prefix=BANDS

// A split saves 98,304 work units and costs 40,960 for the result. The
// entry snapshots of A, B and old C add 122,880 units at the default rate.
// This is substantial work. Entry estimates alone must not veto the split.
// At 19,661 the full estimate exceeds the saving by just one work unit.
// SPLIT: -> DISTRIBUTE {{.*}}entry-broadcasts=3
// ORDINARY-SAME: entry-work=1.228800e+05 transfers=1.638400e+05
// CLOSE-SAME: transfers=9.830500e+04
// SPLIT-COUNT-3: [comm] dhir_comm_bcast
// SPLIT-NOT: dhir_comm_bcast
// SPLIT: [comm] dhir_comm_gather
// K=80 saves 491,520. The result assembly alone ties that saving.
// TIE: -> DISTRIBUTE {{.*}}entry-broadcasts=3 entry-work=1.867776e+06 transfers=2.359296e+06
// COMMON: -> DISTRIBUTE {{.*}}entry-broadcasts=0 {{.*}}transfers=4.096000e+04
// COMMON-NOT: dhir_comm_bcast
// COMMON: [comm] dhir_comm_gather

// Two substantial products keep their split and pay for A once. The two
// tiny readers both move to root to remove the shared entry broadcast.
// At 257 the group costs 256, but the move loses under the sensitivity check.
// JOINT-COUNT-2: -> DISTRIBUTE
// TINY-COUNT-2: -> ROOT
// EDGE-COUNT-2: -> DISTRIBUTE
// PEERS: -> DISTRIBUTE {{.*}}entry-broadcasts=1
// PEERS: -> DISTRIBUTE {{.*}}entry-broadcasts=0
// PEERS: [comm] dhir_comm_bcast
// PEERS-NOT: dhir_comm_bcast
// PEERS-COUNT-2: [comm] dhir_comm_allgather
// SHARED: -> DISTRIBUTE {{.*}}entry-broadcasts=1 entry-work=8.704000e+03
// SHARED: -> DISTRIBUTE {{.*}}entry-broadcasts=0
// SHARED: [comm] dhir_comm_bcast
// SHARED-NOT: dhir_comm_bcast
// SHARED: [comm] mpi.barrier

// The smaller product moves to root. The remaining peer still needs A.
// MIXED: -> ROOT {{.*}}entry-broadcasts=0
// MIXED: -> DISTRIBUTE {{.*}}entry-broadcasts=1 entry-work=3.481600e+04
// FORCED: -> DISTRIBUTE {{.*}}entry-broadcasts=1 entry-work=0.000000e+00
// FORCED: -> DISTRIBUTE {{.*}}entry-broadcasts=0

// Fixed owners retain C across four updates. Charge one initial seed per
// field and one final assembly. An intervening host store ends the lifetime.
// LOOP: -> DISTRIBUTE {{.*}}entry-broadcasts=3 entry-work=1.228800e+05 transfers=1.638400e+05
// LOOP-COUNT-3: call @dhir_comm_bcast(
// LOOP: scf.for
// LOOP-NOT: call @dhir_comm_bcast(
// LOOP: call @dhir_comm_gather(
// FRESH-COUNT-2: -> DISTRIBUTE {{.*}}entry-broadcasts=3 entry-work=3.072000e+04
// FRESH-COUNT-3: [comm] dhir_comm_bcast
// FRESH: [comm] dhir_comm_gather
// FRESH-COUNT-3: [comm] dhir_comm_bcast
// FRESH: [comm] dhir_comm_gather

//--- ordinary.mlir
func.func @matmul(%a: memref<64x16xf32>, %b: memref<16x64xf32>, %c: memref<64x64xf32>) {
  linalg.matmul ins(%a, %b : memref<64x16xf32>, memref<16x64xf32>) outs(%c : memref<64x64xf32>)
  return
}

//--- replicated.mlir
func.func @matmul(%a: memref<64x16xf32> {dhir.replicated}, %b: memref<16x64xf32> {dhir.replicated}, %c: memref<64x64xf32> {dhir.replicated}) {
  linalg.matmul ins(%a, %b : memref<64x16xf32>, memref<16x64xf32>) outs(%c : memref<64x64xf32>)
  return
}

//--- shared.mlir
func.func @shared(%a: memref<64x8xf32>, %b: memref<8x64xf32> {dhir.replicated}, %c: memref<64x64xf32> {dhir.replicated}, %d: memref<64x64xf32> {dhir.replicated}) {
  linalg.matmul ins(%a, %b : memref<64x8xf32>, memref<8x64xf32>) outs(%c : memref<64x64xf32>)
  linalg.matmul ins(%a, %b : memref<64x8xf32>, memref<8x64xf32>) outs(%d : memref<64x64xf32>)
  return
}

//--- tiny.mlir
func.func @tiny(%a: memref<64xi32>, %c: memref<64xi32>, %d: memref<64xi32>) {
  %x = memref.alloc() : memref<64xi32>
  %y = memref.alloc() : memref<64xi32>
  linalg.add ins(%a, %a : memref<64xi32>, memref<64xi32>) outs(%x : memref<64xi32>)
  linalg.mul ins(%a, %a : memref<64xi32>, memref<64xi32>) outs(%y : memref<64xi32>)
  memref.copy %x, %c : memref<64xi32> to memref<64xi32>
  memref.copy %y, %d : memref<64xi32> to memref<64xi32>
  memref.dealloc %x : memref<64xi32>
  memref.dealloc %y : memref<64xi32>
  return
}

//--- mixed.mlir
func.func @mixed(%a: memref<64x8xf32>, %b: memref<8x16xf32> {dhir.replicated}, %c: memref<64x16xf32> {dhir.replicated}, %d: memref<8x256xf32> {dhir.replicated}, %e: memref<64x256xf32> {dhir.replicated}) {
  linalg.matmul ins(%a, %b : memref<64x8xf32>, memref<8x16xf32>) outs(%c : memref<64x16xf32>)
  linalg.matmul ins(%a, %d : memref<64x8xf32>, memref<8x256xf32>) outs(%e : memref<64x256xf32>)
  return
}

//--- repeated.mlir
func.func @repeated(%a: memref<64x16xf32>, %b: memref<16x64xf32>, %c: memref<64x64xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  scf.for %i = %c0 to %c4 step %c1 {
    linalg.matmul ins(%a, %b : memref<64x16xf32>, memref<16x64xf32>) outs(%c : memref<64x64xf32>)
  }
  return
}

//--- clobber.mlir
func.func @repeated(%a: memref<64x16xf32>, %b: memref<16x64xf32>, %c: memref<64x64xf32>) {
  %zero = arith.constant 0.0 : f32
  %i = arith.constant 0 : index
  linalg.matmul ins(%a, %b : memref<64x16xf32>, memref<16x64xf32>) outs(%c : memref<64x64xf32>)
  memref.store %zero, %a[%i, %i] : memref<64x16xf32>
  linalg.matmul ins(%a, %b : memref<64x16xf32>, memref<16x64xf32>) outs(%c : memref<64x64xf32>)
  return
}

// The same 64-element update in three dialects saves 64 work units.
// Retain the split at 64.375 estimated transfer units, drop it at 128.75.
// The two occurrences of the mapped input share a single snapshot.
// LOCAL-COUNT-3: -> ROOT {{.*}}work=128
// NEAR-COUNT-3: -> DISTRIBUTE {{.*}}entry-broadcasts=1 entry-work=3.225000e+01 transfers=6.437500e+01
// ZERO-COUNT-3: -> DISTRIBUTE {{.*}}message-work=0 {{.*}}entry-broadcasts=1
// BANDS-COUNT-3: -> DISTRIBUTE {{.*}}entry-broadcasts=1 entry-work=1.612500e+01 transfers=3.218750e+01
// BANDS-COUNT-3: [comm] dhir_comm_bcast
// BANDS-NOT: dhir_comm_bcast

//--- bands.mlir
func.func @mapped(%a: memref<64xi32>, %out: memref<64xi32>) {
  linalg.add ins(%a, %a : memref<64xi32>, memref<64xi32>) outs(%out : memref<64xi32>)
  return
}
func.func @band(%a: memref<64xi32>, %out: memref<64xi32>) {
  affine.for %i = 0 to 64 {
    %x = affine.load %a[%i] : memref<64xi32>
    %v = arith.addi %x, %x : i32
    affine.store %v, %out[%i] : memref<64xi32>
  }
  return
}
func.func @loop(%a: memref<64xi32>, %out: memref<64xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c64 = arith.constant 64 : index
  scf.for %i = %c0 to %c64 step %c1 {
    %x = memref.load %a[%i] : memref<64xi32>
    %v = arith.addi %x, %x : i32
    memref.store %v, %out[%i] : memref<64xi32>
  }
  return
}

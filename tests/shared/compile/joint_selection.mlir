// REQUIRES: tier0
// DHIR-CATEGORY: kernel placement
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --affine-to-dhir --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --lower-replicate -o %t.tasks
// RUN: FileCheck %s --check-prefix=TASKS --input-file=%t.tasks --implicit-check-not='needBroadcast = true'
// RUN: %dhir_opt %t.tasks %configs/system_config_2_cpu.json --dhir-to-mpi -o %t.resumed
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --affine-to-dhir --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --lower-replicate --dhir-to-mpi -o %t.once
// RUN: diff -u %t.once %t.resumed
// RUN: FileCheck %s --input-file=%t.resumed --implicit-check-not='call @dhir_comm_' --implicit-check-not='mpi.{{send|recv}}'
// RUN: %dhir_opt %s --dhir-attach-topology=config=%configs/system_config_2_cpu.json --dhir-pipeline='affine-to-dhir linalg-to-dhir distribute-min-work=0 std-to-dhir lower-replicate' -o %t.pipeline
// RUN: diff -u %t.tasks %t.pipeline
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --affine-to-dhir --linalg-to-dhir --std-to-dhir --lower-replicate | FileCheck %s --check-prefix=ROOT
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --affine-to-dhir | FileCheck %s --check-prefix=LOOP
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --linalg-to-dhir --distribute-min-work=0 | FileCheck %s --check-prefix=MAP

// An odd extent gives [0,3) and [3,5). Keep the two occurrences of %a
// separate and preserve the replicated entry promise across the checkpoint.
// TASKS-LABEL: scheduleName = "mapped_then_loop"
// TASKS-COUNT-4: localOutputs = array<i64: 0>
// CHECK-LABEL: func.func @mapped_then_loop(
// CHECK: arith.addi
// CHECK: arith.muli
// CHECK: mpi.send(
// CHECK: mpi.recv(
// CHECK: mpi.barrier
// ROOT-LABEL: scheduleName = "mapped_then_loop"
// ROOT-COUNT-2: "dhir.task"
// ROOT-NOT: "dhir.task"
// LOOP-LABEL: func.func @mapped_then_loop(
// LOOP: linalg.add
// LOOP: "dhir.replicate"
// MAP-LABEL: func.func @mapped_then_loop(
// MAP-COUNT-2: "dhir.task"
// MAP: arith.muli
func.func @mapped_then_loop(%a: memref<5xi32> {dhir.replicated}, %out: memref<5xi32> {dhir.replicated}) {
  %z = arith.constant 0 : index
  %u = arith.constant 5 : index
  %s = arith.constant 1 : index
  %tmp = memref.alloc() : memref<5xi32>
  linalg.add ins(%a, %a : memref<5xi32>, memref<5xi32>) outs(%tmp : memref<5xi32>)
  scf.for %i = %z to %u step %s {
    %v = memref.load %tmp[%i] : memref<5xi32>
    %w = arith.muli %v, %v : i32
    memref.store %w, %out[%i] : memref<5xi32>
  }
  memref.dealloc %tmp : memref<5xi32>
  return
}

// TASKS-LABEL: scheduleName = "loop_then_mapped"
// TASKS-COUNT-4: localOutputs = array<i64: 0>
// CHECK-LABEL: func.func @loop_then_mapped(
// CHECK: arith.addi
// CHECK: arith.muli
// CHECK: call @dhir_comm_gather(
// CHECK: mpi.barrier
// ROOT-LABEL: scheduleName = "loop_then_mapped"
// ROOT-COUNT-2: "dhir.task"
// ROOT-NOT: "dhir.task"
// LOOP-LABEL: func.func @loop_then_mapped(
// LOOP: "dhir.replicate"
// LOOP: linalg.mul
// MAP-LABEL: func.func @loop_then_mapped(
// MAP: arith.addi
// The disabled loop remains a serial producer with rank-local input.
// MAP: "dhir.task"{{.*}}name = "unpartitioned"
// MAP-NOT: "dhir.task"
func.func @loop_then_mapped(%a: memref<5xi32> {dhir.replicated}, %out: memref<5xi32> {dhir.replicated}) {
  %z = arith.constant 0 : index
  %u = arith.constant 5 : index
  %s = arith.constant 1 : index
  %tmp = memref.alloc() : memref<5xi32>
  scf.for %i = %z to %u step %s {
    %v = memref.load %a[%i] : memref<5xi32>
    %w = arith.addi %v, %v : i32
    memref.store %w, %tmp[%i] : memref<5xi32>
  }
  linalg.mul ins(%tmp, %tmp : memref<5xi32>, memref<5xi32>) outs(%out : memref<5xi32>)
  memref.dealloc %tmp : memref<5xi32>
  return
}

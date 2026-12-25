// REQUIRES: tier0
// DHIR-CATEGORY: negative-check
// convert-std-to-dhir turns only the functions that hold DHIR ops into
// dhir.schedules. A schedule is collective: dhir-to-mpi adds MPI calls that
// every rank must make. So a function without DHIR ops, such as a helper that
// one rank may call by itself, stays the plain function it is, whether or not
// the module refers to it (here through func.constant), returns values or has
// several blocks. Before, one that nothing in the module referred to became a
// schedule, and a program calling it from one rank deadlocked.
// An op with a `task` attribute is converted like any other.
// RUN: %dhir_opt %s --convert-std-to-dhir | FileCheck %s
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --mpi-impl=openmpi --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=MPI

// CHECK-LABEL: func.func @helper(
// CHECK-NOT:   dhir.schedule
// CHECK-LABEL: "dhir.schedule"
// CHECK-SAME:    scheduleName = "main"
// CHECK:         "dhir.task"
// CHECK:         func.constant @helper
// CHECK:         memref.store %{{.*}}, %arg0[%{{.*}}] {task} : memref<4xf32>
// CHECK-NOT:     dhir.task
// CHECK:         "dhir.yield"
// CHECK-NOT:   dhir.schedule
// CHECK:       func.func @scale(
// CHECK-NOT:   dhir.schedule
// CHECK:       func.func @clamp(
// CHECK-NOT:   dhir.schedule
// CHECK:       func.func @add(

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>

func.func @helper(%a: memref<4xf32>) {
  return
}

func.func @main(%a: memref<4xf32>) {
  %task = "dhir.task"() <{operandSegmentSizes = array<i32: 0, 0, 0, 0>, outRanges = array<i64: 0, 0>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) : () -> !dhir.taskref
  %f = func.constant @helper : (memref<4xf32>) -> ()
  func.call_indirect %f(%a) : (memref<4xf32>) -> ()
  %c0 = arith.constant 0 : index
  %v = arith.constant 1.0 : f32
  memref.store %v, %a[%c0] {task} : memref<4xf32>
  return
}

// Nothing in the module refers to these.
// MPI-LABEL: func.func @scale(
// MPI-NOT:     mpi.
// MPI-NOT:     call
// MPI:         scf.for
// MPI-NEXT:      memref.load
// MPI-NEXT:      arith.mulf
// MPI-NEXT:      memref.store
// MPI-NEXT:    }
// MPI-NEXT:    return
func.func @scale(%a: memref<4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %two = arith.constant 2.0 : f32
  scf.for %i = %c0 to %c4 step %c1 {
    %x = memref.load %a[%i] : memref<4xf32>
    %y = arith.mulf %x, %two : f32
    memref.store %y, %a[%i] : memref<4xf32>
  }
  return
}

// MPI-LABEL: func.func @clamp(
// MPI-NOT:     mpi.
// MPI:         return %{{.*}} : f32
func.func @clamp(%x: f32) -> f32 {
  %zero = arith.constant 0.0 : f32
  %neg = arith.cmpf olt, %x, %zero : f32
  cf.cond_br %neg, ^bb1(%zero : f32), ^bb1(%x : f32)
^bb1(%r: f32):
  return %r : f32
}

// A function with a linalg op, which linalg-to-dhir turns into tasks, is
// scheduled as before.
// MPI-LABEL: func.func @add(
// MPI:         mpi.comm_rank
// MPI:         call @buildRankNodeMaps(
// MPI:         mpi.barrier
func.func @add(%x: memref<4xf32>, %y: memref<4xf32>) {
  linalg.add ins(%x, %x : memref<4xf32>, memref<4xf32>) outs(%y : memref<4xf32>)
  return
}

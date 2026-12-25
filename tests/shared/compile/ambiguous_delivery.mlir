// REQUIRES: tier0
// RUN: not %dhir_opt %s --convert-std-to-dhir --convert-dhir-to-mpi 2>&1 | FileCheck %s
// A and B can overlap on just one rank. Broadcasting A may clobber B
// there, and an ordering edge cannot establish the value read from B.
// CHECK: cannot establish safe delivery of output 0 across possibly aliased descriptors

#n0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#n1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#n0, #n1]} {
  func.func @ambiguous(%a: memref<1xi32>, %b: memref<1xi32>) {
    %c0 = arith.constant 0 : index
    %one = arith.constant 1 : i32
    %t = "dhir.task"(%a) <{target = #n0, operandSegmentSizes = array<i32: 0, 1, 0, 0>, partitioned = false, outRanges = array<i64: 0, 1>}> ({
      memref.store %one, %a[%c0] : memref<1xi32>
      "dhir.yield"() : () -> ()
    }) : (memref<1xi32>) -> !dhir.taskref
    %seen = memref.load %b[%c0] : memref<1xi32>
    return
  }
}

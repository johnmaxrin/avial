// REQUIRES: tier0
// DHIR-CATEGORY: depgraph-regression
// A task that reads a buffer only in its body (as torch-mlir's interpolate and GroupNorm do, through tensor.extract)
// depends on the tasks that write it, and the tasks that overwrite it afterwards depend on the reader; so does a task
// that writes a buffer in its body, even one it takes as an input. The communication after a level ends it.
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --std-to-dhir --linalg-to-dhir --distribute-min-work=0 --dhir-to-mpi | FileCheck %s

#id = affine_map<(i) -> (i)>
#scalar = affine_map<(i) -> ()>

// CHECK-LABEL: func.func @body_read(
// CHECK: math.sqrt
// CHECK: call @dhir_comm_allgather(
// CHECK: math.absf
// The index input has no byte-span vote. Both tasks must finish and the
// remote contribution must reach node zero before the scratch is reused.
// CHECK: math.absf
// CHECK: mpi.send
// CHECK: math.floor
func.func @body_read(%a: memref<4xf32>, %idx: memref<4xindex>, %out: memref<4xf32>) {
  %t = memref.alloc() : memref<4xf32>
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%a : memref<4xf32>) outs(%t : memref<4xf32>) {
  ^bb0(%x: f32, %o: f32):
    %v = math.sqrt %x : f32
    linalg.yield %v : f32
  }
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%idx : memref<4xindex>) outs(%out : memref<4xf32>) {
  ^bb0(%i: index, %o: f32):
    %x = memref.load %t[%i] : memref<4xf32>
    %v = math.absf %x : f32
    linalg.yield %v : f32
  }
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%a : memref<4xf32>) outs(%t : memref<4xf32>) {
  ^bb0(%x: f32, %o: f32):
    %v = math.floor %x : f32
    linalg.yield %v : f32
  }
  memref.dealloc %t : memref<4xf32>
  return
}

// A task whose body writes its own input: the reduction cannot be partitioned, so its task takes %t itself as an
// input, and its body also stores into %t. The task that read %t before must come first.
// CHECK-LABEL: func.func @body_writes_input(
// CHECK: math.sqrt
// CHECK: call @dhir_comm_gather(
// CHECK: math.absf
// CHECK: call @dhir_comm_gather(
// CHECK: math.floor
func.func @body_writes_input(%a: memref<4xf32>, %out: memref<4xf32>, %sum: memref<f32>) {
  %t = memref.alloc() : memref<4xf32>
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%a : memref<4xf32>) outs(%t : memref<4xf32>) {
  ^bb0(%x: f32, %o: f32):
    %v = math.sqrt %x : f32
    linalg.yield %v : f32
  }
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%t : memref<4xf32>) outs(%out : memref<4xf32>) {
  ^bb0(%x: f32, %o: f32):
    %v = math.absf %x : f32
    linalg.yield %v : f32
  }
  linalg.generic {indexing_maps = [#id, #scalar], iterator_types = ["reduction"]}
      ins(%t : memref<4xf32>) outs(%sum : memref<f32>) {
  ^bb0(%x: f32, %acc: f32):
    %i = linalg.index 0 : index
    %f = math.floor %x : f32
    memref.store %f, %t[%i] : memref<4xf32>
    %s = arith.addf %acc, %x : f32
    linalg.yield %s : f32
  }
  memref.dealloc %t : memref<4xf32>
  return
}

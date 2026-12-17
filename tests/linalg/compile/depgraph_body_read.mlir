// REQUIRES: tier0
// DHIR-CATEGORY: depgraph-regression
// A task that reads a buffer only in its body (as torch-mlir's interpolate and GroupNorm do, through tensor.extract)
// depends on the tasks that write it, and the tasks that overwrite it afterwards depend on the reader.
// RUN: %dhir_opt %s %configs/system_config_1_cpu.json --std-to-dhir --linalg-to-dhir --dhir-to-mpi | FileCheck %s

#id = affine_map<(i) -> (i)>

// CHECK-LABEL: func.func @body_read(
// CHECK: math.sqrt
// CHECK: mpi.barrier
// CHECK: math.absf
// CHECK: mpi.barrier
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

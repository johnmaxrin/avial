// REQUIRES: tier1, mpi
// DHIR-CATEGORY: linalg-partitioning (values that differ from node to node)
// After an earlier call, only node 0 has all of what that call wrote to its arguments. An op that uses such an argument,
// or a scalar loaded from it, must run on node 0, which sends the result; every node running it would save the message,
// but use its own value. The driver passes other values on the other ranks. The default threshold is what lets small ops
// run on every node.
// RUN: env DHIR_DISTRIBUTE_MIN_WORK=32768 %run_mpi %s --driver %S/node_values_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: env DHIR_DISTRIBUTE_MIN_WORK=32768 %run_mpi %s --driver %S/node_values_driver.c --np 4 --config %config_4_costs
// RUN: %run_mpi %s --driver %S/node_values_driver.c --np 4 --config %configs/system_config_4_cpu.json

#i = affine_map<(i) -> (i)>
#none = affine_map<(i) -> ()>

// The body uses a scalar from %s: out = 4 * s[0], on every rank.
func.func @captured(%s: memref<1xi32>, %out: memref<i32>) {
  %c0 = arith.constant 0 : index
  %one = arith.constant 1 : i32
  %zero = arith.constant 0 : i32
  %x = memref.load %s[%c0] : memref<1xi32>
  %t = memref.alloc() : memref<4xi32>
  %r = memref.alloc() : memref<i32>
  linalg.fill ins(%one : i32) outs(%t : memref<4xi32>)
  linalg.fill ins(%zero : i32) outs(%r : memref<i32>)
  linalg.generic {indexing_maps = [#i, #none], iterator_types = ["reduction"]}
      ins(%t : memref<4xi32>) outs(%r : memref<i32>) {
  ^bb0(%e: i32, %acc: i32):
    %m = arith.muli %e, %x : i32
    %n = arith.addi %acc, %m : i32
    linalg.yield %n : i32
  }
  memref.copy %r, %out : memref<i32> to memref<i32>
  memref.dealloc %t : memref<4xi32>
  memref.dealloc %r : memref<i32>
  return
}

// The same through a buffer that every node fills with its scalar.
func.func @filled(%s: memref<1xi32>, %out: memref<i32>) {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0 : i32
  %x = memref.load %s[%c0] : memref<1xi32>
  %t = memref.alloc() : memref<4xi32>
  %r = memref.alloc() : memref<i32>
  linalg.fill ins(%x : i32) outs(%t : memref<4xi32>)
  linalg.fill ins(%zero : i32) outs(%r : memref<i32>)
  linalg.reduce { arith.addi } ins(%t : memref<4xi32>) outs(%r : memref<i32>) dimensions = [0]
  memref.copy %r, %out : memref<i32> to memref<i32>
  memref.dealloc %t : memref<4xi32>
  memref.dealloc %r : memref<i32>
  return
}

// The op reads the argument itself, or a copy of it.
func.func @argument(%s: memref<4xi32>, %out: memref<i32>, %from_copy: memref<i32>) {
  %zero = arith.constant 0 : i32
  %t = memref.alloc() : memref<4xi32>
  %r = memref.alloc() : memref<i32>
  %q = memref.alloc() : memref<i32>
  linalg.fill ins(%zero : i32) outs(%r : memref<i32>)
  linalg.fill ins(%zero : i32) outs(%q : memref<i32>)
  linalg.reduce { arith.addi } ins(%s : memref<4xi32>) outs(%r : memref<i32>) dimensions = [0]
  memref.copy %s, %t : memref<4xi32> to memref<4xi32>
  linalg.reduce { arith.addi } ins(%t : memref<4xi32>) outs(%q : memref<i32>) dimensions = [0]
  memref.copy %r, %out : memref<i32> to memref<i32>
  memref.copy %q, %from_copy : memref<i32> to memref<i32>
  memref.dealloc %t : memref<4xi32>
  memref.dealloc %r : memref<i32>
  memref.dealloc %q : memref<i32>
  return
}

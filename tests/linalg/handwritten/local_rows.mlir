// REQUIRES: tier1, mpi
// DHIR-CATEGORY: node-to-node communication (only what a node needs and did not write)
// Chains of ops on 1 to 4 ranks and with uneven costs, whose temporaries stay on the node that wrote them, are gathered
// on node 0 or go to every node, depending on how they are read. The integers' results are exact. The driver fills the
// output arguments with values of each rank's own. With the default threshold, most ops run on node 0, and those whose
// output needs a message wherever they run stay split.
// RUN: %run_mpi %s --driver %S/local_rows_driver.c --np 1 --config %configs/system_config_1_cpu.json
// RUN: %run_mpi %s --driver %S/local_rows_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: %run_mpi %s --driver %S/local_rows_driver.c --np 3 --config %configs/system_config_3_cpu.json
// RUN: %run_mpi %s --driver %S/local_rows_driver.c --np 4 --config %configs/system_config_4_cpu.json
// RUN: %run_mpi %s --driver %S/local_rows_driver.c --np 4 --config %config_4_costs
// RUN: env DHIR_DISTRIBUTE_MIN_WORK=32768 %run_mpi %s --driver %S/local_rows_driver.c --np 4 --config %config_4_costs

#ij = affine_map<(i, j) -> (i, j)>

// Batch size 1: t = a + a, u = t * a, out = u with its last two dimensions swapped, which reads columns of u.
func.func @batch_of_one(%a: memref<1x7x5xi32>, %t: memref<1x7x5xi32>, %out: memref<1x5x7xi32>) {
  %u = memref.alloc() : memref<1x7x5xi32>
  linalg.add ins(%a, %a : memref<1x7x5xi32>, memref<1x7x5xi32>) outs(%t : memref<1x7x5xi32>)
  linalg.mul ins(%t, %a : memref<1x7x5xi32>, memref<1x7x5xi32>) outs(%u : memref<1x7x5xi32>)
  linalg.transpose ins(%u : memref<1x7x5xi32>) outs(%out : memref<1x5x7xi32>) permutation = [0, 2, 1]
  memref.dealloc %u : memref<1x7x5xi32>
  return
}

// Two outputs: %twice is read by nothing here, %t whole by the matmul on every node, and by rows by the last op.
func.func @mixed(%a: memref<7x5xi32>, %m: memref<7x7xi32>, %twice: memref<7x5xi32>, %out: memref<7x5xi32>) {
  %zero = arith.constant 0 : i32
  %t = memref.alloc() : memref<7x5xi32>
  %p = memref.alloc() : memref<7x5xi32>
  linalg.generic {indexing_maps = [#ij, #ij, #ij], iterator_types = ["parallel", "parallel"]}
      ins(%a : memref<7x5xi32>) outs(%twice, %t : memref<7x5xi32>, memref<7x5xi32>) {
  ^bb0(%x: i32, %o0: i32, %o1: i32):
    %d = arith.addi %x, %x : i32
    %s = arith.muli %x, %x : i32
    linalg.yield %d, %s : i32, i32
  }
  linalg.fill ins(%zero : i32) outs(%p : memref<7x5xi32>)
  linalg.matmul ins(%m, %t : memref<7x7xi32>, memref<7x5xi32>) outs(%p : memref<7x5xi32>)
  linalg.add ins(%p, %t : memref<7x5xi32>, memref<7x5xi32>) outs(%out : memref<7x5xi32>)
  memref.dealloc %t : memref<7x5xi32>
  memref.dealloc %p : memref<7x5xi32>
  return
}

// %t[i] = %t[i] * 3 + a[i], three times. Each iteration reads only the rows its node wrote; the sum after the loop
// reads all of them on node 0, and %copy, which every rank gets, everywhere.
func.func @in_loop(%a: memref<7x5xi32>, %sum: memref<i32>, %copy: memref<7x5xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %zero = arith.constant 0 : i32
  %three = arith.constant 3 : i32
  %t = memref.alloc() : memref<7x5xi32>
  linalg.fill ins(%zero : i32) outs(%t : memref<7x5xi32>)
  scf.for %it = %c0 to %c3 step %c1 {
    linalg.generic {indexing_maps = [#ij, #ij], iterator_types = ["parallel", "parallel"]}
        ins(%a : memref<7x5xi32>) outs(%t : memref<7x5xi32>) {
    ^bb0(%x: i32, %old: i32):
      %m = arith.muli %old, %three : i32
      %s = arith.addi %m, %x : i32
      linalg.yield %s : i32
    }
  }
  linalg.fill ins(%zero : i32) outs(%sum : memref<i32>)
  linalg.reduce { arith.addi } ins(%t : memref<7x5xi32>) outs(%sum : memref<i32>) dimensions = [0, 1]
  memref.copy %t, %copy : memref<7x5xi32> to memref<7x5xi32>
  memref.dealloc %t : memref<7x5xi32>
  return
}

// The rows of %t are read through copies: of all of it with its dimensions merged, whose elements each node has, and of
// its last 3 rows, which are not those that each node reads.
func.func @copies(%a: memref<7x5xi32>, %flat: memref<35xi32>, %last: memref<3x5xi32>) {
  %t = memref.alloc() : memref<7x5xi32>
  %c = memref.alloc() : memref<35xi32>
  %d = memref.alloc() : memref<3x5xi32>
  linalg.add ins(%a, %a : memref<7x5xi32>, memref<7x5xi32>) outs(%t : memref<7x5xi32>)
  %merged = memref.collapse_shape %t [[0, 1]] : memref<7x5xi32> into memref<35xi32>
  memref.copy %merged, %c : memref<35xi32> to memref<35xi32>
  linalg.mul ins(%c, %c : memref<35xi32>, memref<35xi32>) outs(%flat : memref<35xi32>)
  %rows = memref.subview %t[4, 0] [3, 5] [1, 1] : memref<7x5xi32> to memref<3x5xi32, strided<[5, 1], offset: 20>>
  memref.copy %rows, %d : memref<3x5xi32, strided<[5, 1], offset: 20>> to memref<3x5xi32>
  linalg.add ins(%d, %d : memref<3x5xi32>, memref<3x5xi32>) outs(%last : memref<3x5xi32>)
  memref.dealloc %t : memref<7x5xi32>
  memref.dealloc %c : memref<35xi32>
  memref.dealloc %d : memref<3x5xi32>
  return
}

// The first 3 rows of 7, on up to 4 nodes: some node has none of the 3, but wrote others, and none of the next op's.
func.func @idle(%a: memref<7x5xi32>, %out: memref<3x5xi32>) {
  %t = memref.alloc() : memref<7x5xi32>
  %u = memref.alloc() : memref<3x5xi32>
  linalg.add ins(%a, %a : memref<7x5xi32>, memref<7x5xi32>) outs(%t : memref<7x5xi32>)
  %v = memref.subview %t[0, 0] [3, 5] [1, 1] : memref<7x5xi32> to memref<3x5xi32, strided<[5, 1]>>
  linalg.add ins(%v, %v : memref<3x5xi32, strided<[5, 1]>>, memref<3x5xi32, strided<[5, 1]>>) outs(%u : memref<3x5xi32>)
  linalg.mul ins(%u, %u : memref<3x5xi32>, memref<3x5xi32>) outs(%out : memref<3x5xi32>)
  memref.dealloc %t : memref<7x5xi32>
  memref.dealloc %u : memref<3x5xi32>
  return
}

// The second op writes the same buffer again after the matmul has read all of what the first one wrote.
func.func @written_twice(%a: memref<7x5xi32>, %m: memref<7x7xi32>, %t: memref<7x5xi32>, %out: memref<7x5xi32>) {
  %zero = arith.constant 0 : i32
  linalg.add ins(%a, %a : memref<7x5xi32>, memref<7x5xi32>) outs(%t : memref<7x5xi32>)
  linalg.fill ins(%zero : i32) outs(%out : memref<7x5xi32>)
  linalg.matmul ins(%m, %t : memref<7x7xi32>, memref<7x5xi32>) outs(%out : memref<7x5xi32>)
  linalg.mul ins(%a, %a : memref<7x5xi32>, memref<7x5xi32>) outs(%t : memref<7x5xi32>)
  return
}

// REQUIRES: tier0
// DHIR-CATEGORY: which loops are split
// affine-to-dhir splits a loop over the nodes only if its iterations are independent and each writes only the row of a
// buffer that the loop's index picks. If a loop's iterations depend on each other and it is the function's only loop, the
// loops directly inside it may be split instead. Every node runs any other loop whole, and a remark says why. The kernels
// of runtime/split_loops.mlir and runtime/unsplit_loops.mlir, which check the results, and a few more.
// RUN: %dhir_opt %S/../runtime/split_loops.mlir %config_4_cpu --affine-to-dhir -o %t.split.mlir 2>&1 | count 0
// RUN: FileCheck %s --check-prefix=SPLIT --input-file=%t.split.mlir
// RUN: %dhir_opt %S/../runtime/unsplit_loops.mlir %config_4_cpu --affine-to-dhir -o %t.unsplit.mlir 2> %t.remarks
// RUN: FileCheck %s --check-prefix=REMARK --input-file=%t.remarks
// RUN: FileCheck %s --check-prefix=UNSPLIT --input-file=%t.unsplit.mlir
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir --verify-diagnostics | FileCheck %s

// SPLIT-LABEL: func.func @step_two
// SPLIT-COUNT-1: "dhir.replicate"
// SPLIT-LABEL: func.func @step_past_end
// SPLIT-COUNT-1: "dhir.replicate"
// SPLIT-LABEL: func.func @step_changes
// SPLIT-COUNT-2: "dhir.replicate"
// SPLIT-LABEL: func.func @index_as_value
// SPLIT-COUNT-1: "dhir.replicate"
// SPLIT-LABEL: func.func @sliding_window
// SPLIT-COUNT-2: "dhir.replicate"
// SPLIT-LABEL: func.func @reversed_4d
// SPLIT-COUNT-2: "dhir.replicate"
// SPLIT-LABEL: func.func @fixed_row
// SPLIT-COUNT-1: "dhir.replicate"
// SPLIT-LABEL: func.func @triangle
// SPLIT-COUNT-1: "dhir.replicate"
// SPLIT-LABEL: func.func @global_in_loop
// SPLIT-COUNT-2: "dhir.replicate"
// SPLIT-LABEL: func.func @through_cast
// SPLIT-COUNT-2: "dhir.replicate"
// SPLIT-LABEL: func.func @own_rows_of_view
// SPLIT-COUNT-1: "dhir.replicate"
// SPLIT-LABEL: func.func @view_of_row
// SPLIT-COUNT-2: "dhir.replicate"

// REMARK: remark: affine-to-dhir: every node runs this whole loop: it writes a buffer whose first subscript is not the loop's index alone
// REMARK: remark: affine-to-dhir: every node runs this whole loop: it writes a buffer whose first subscript is not the loop's index alone
// REMARK: remark: affine-to-dhir: every node runs this whole loop: its iterations may depend on each other through what 'affine.store' writes
// REMARK: remark: affine-to-dhir: every node runs this whole loop: its iterations may depend on each other through what 'memref.store' writes
// REMARK: remark: affine-to-dhir: every node runs this whole loop: its iterations may depend on each other through what 'affine.store' writes
// REMARK: remark: affine-to-dhir: every node runs this whole loop: its iterations may depend on each other through what 'affine.store' writes
// REMARK: remark: affine-to-dhir: every node runs this whole loop: its index may leave the bounds of a buffer it writes
// REMARK: remark: affine-to-dhir: every node runs this whole loop: it writes a buffer whose first subscript is not the loop's index alone
// REMARK: remark: affine-to-dhir: every node runs this whole loop: its iterations may depend on each other through what 'affine.store' writes; the loops inside it could be split only if it were the function's only loop
// REMARK-NOT: remark:

// UNSPLIT-NOT: "dhir.
// UNSPLIT-LABEL: func.func @columns_between
// UNSPLIT: "dhir.replicate"
// UNSPLIT: scf.for
// UNSPLIT: "dhir.yield"
// UNSPLIT-NEXT: }) {replicateID = 1 : i64}
// UNSPLIT-NOT: "dhir.
// UNSPLIT: scf.for
// UNSPLIT: "dhir.replicate"
// UNSPLIT-LABEL: func.func @time_loop_second
// UNSPLIT-COUNT-1: "dhir.replicate"
// UNSPLIT-NOT: "dhir.{{replicate|converge}}"

// A call may read and write anything.
// CHECK-LABEL: func.func @calls
// CHECK-NOT: "dhir.
func.func private @callee(memref<8xf32>)
func.func @calls(%a: memref<8xf32>, %b: memref<8xf32>) {
  // expected-remark @below {{every node runs this whole loop: what 'func.call' reads and writes cannot be analysed}}
  affine.for %i = 0 to 8 {
    func.call @callee(%a) : (memref<8xf32>) -> ()
    %x = affine.load %a[%i] : memref<8xf32>
    affine.store %x, %b[%i] : memref<8xf32>
  }
  return
}

// The memref.copy writes %side through a view that is another one in each iteration.
// CHECK-LABEL: func.func @copy_in_loop
// CHECK-NOT: "dhir.
func.func @copy_in_loop(%a: memref<8xf32>, %o: memref<8xf32>, %side: memref<8xf32>) {
  // expected-remark @below {{every node runs this whole loop: what 'memref.copy' reads and writes cannot be analysed}}
  affine.for %i = 0 to 8 {
    %x = affine.load %a[%i] : memref<8xf32>
    affine.store %x, %o[%i] : memref<8xf32>
    %from = memref.subview %a[%i] [1] [1] : memref<8xf32> to memref<1xf32, strided<[1], offset: ?>>
    %to = memref.subview %side[%i] [1] [1] : memref<8xf32> to memref<1xf32, strided<[1], offset: ?>>
    memref.copy %from, %to : memref<1xf32, strided<[1], offset: ?>> to memref<1xf32, strided<[1], offset: ?>>
  }
  return
}

// CHECK-LABEL: func.func @carries_sum
// CHECK-NOT: "dhir.
func.func @carries_sum(%a: memref<8xf32>, %s: memref<f32>) {
  %zero = arith.constant 0.0 : f32
  // expected-remark @below {{every node runs this whole loop: it carries values (iter_args)}}
  %sum = affine.for %i = 0 to 8 iter_args(%acc = %zero) -> (f32) {
    %x = affine.load %a[%i] : memref<8xf32>
    %y = arith.addf %acc, %x : f32
    affine.yield %y : f32
  }
  affine.store %sum, %s[] : memref<f32>
  return
}

// CHECK-LABEL: func.func @size_at_run_time
// CHECK-NOT: "dhir.
func.func @size_at_run_time(%a: memref<?xf32>, %b: memref<?xf32>, %n: index) {
  // expected-remark @below {{every node runs this whole loop: its bounds are not constant}}
  affine.for %i = 0 to %n {
    %x = affine.load %a[%i] : memref<?xf32>
    affine.store %x, %b[%i] : memref<?xf32>
  }
  return
}

// %v is part of %b under another name, whose subscripts mean other elements.
// CHECK-LABEL: func.func @two_names
// CHECK-NOT: "dhir.
func.func @two_names(%b: memref<16xf32>) {
  %v = memref.subview %b[4] [8] [1] : memref<16xf32> to memref<8xf32, strided<[1], offset: 4>>
  // expected-remark @below {{every node runs this whole loop: its iterations may depend on each other through what 'affine.store' writes}}
  affine.for %i = 0 to 8 {
    %x = affine.load %v[%i] : memref<8xf32, strided<[1], offset: 4>>
    affine.store %x, %b[%i] : memref<16xf32>
  }
  return
}

// The first inner loop writes row %t of %b, not a row its own index picks, so only the second, which writes %a[%i], is
// split.
// CHECK-LABEL: func.func @one_inner_loop
// CHECK: "dhir.converge"
// CHECK: "dhir.replicate"(%arg1, %arg0) <{operandSegmentSizes = array<i32: 1, 1>}>
// CHECK-NOT: "dhir.replicate"
func.func @one_inner_loop(%a: memref<8xf32>, %b: memref<4x8xf32>) {
  affine.for %t = 0 to 4 {
    // expected-remark @below {{it writes a buffer whose first subscript is not the loop's index alone}}
    affine.for %i = 0 to 8 {
      %x = affine.load %a[%i] : memref<8xf32>
      affine.store %x, %b[%t, %i] : memref<4x8xf32>
    }
    affine.for %i = 0 to 8 {
      %x = affine.load %b[%t, 7 - %i] : memref<4x8xf32>
      affine.store %x, %a[%i] : memref<8xf32>
    }
  }
  return
}

// A store comes between the loops that could be split, so only the larger group of them is: the tasks of one iteration
// run together.
// CHECK-LABEL: func.func @store_between
// CHECK: "dhir.converge"
// CHECK: scf.for
// CHECK: memref.store %{{.*}}, %arg0
// CHECK: memref.store %{{.*}}, %arg1[]
// CHECK-COUNT-2: "dhir.replicate"
// CHECK-NOT: "dhir.replicate"
func.func @store_between(%a: memref<8xf32>, %s: memref<f32>) {
  %one = arith.constant 1.0 : f32
  affine.for %t = 0 to 4 {
    // expected-remark @below {{other ops come between it and the loops beside it that are split}}
    affine.for %i = 0 to 8 {
      affine.store %one, %a[%i] : memref<8xf32>
    }
    affine.store %one, %s[] : memref<f32>
    affine.for %i = 0 to 8 {
      %x = affine.load %a[%i] : memref<8xf32>
      %y = arith.addf %x, %one : f32
      affine.store %y, %a[%i] : memref<8xf32>
    }
    affine.for %i = 0 to 8 {
      %x = affine.load %a[%i] : memref<8xf32>
      %y = arith.mulf %x, %x : f32
      affine.store %y, %a[%i] : memref<8xf32>
    }
  }
  return
}

// Each iteration of the first inner loop uses the row the one before wrote, in the same iteration of the time loop; the
// second loop does not depend on itself.
// CHECK-LABEL: func.func @inner_recurrence
// CHECK: "dhir.converge"
// CHECK: "dhir.replicate"(%arg0, %arg1) <{operandSegmentSizes = array<i32: 1, 1>}>
// CHECK-NOT: "dhir.replicate"
func.func @inner_recurrence(%a: memref<8x4xf32>, %s: memref<8xf32>) {
  affine.for %t = 0 to 4 {
    // expected-remark @below {{its iterations may depend on each other through what 'affine.store' writes}}
    affine.for %i = 1 to 8 {
      %x = affine.load %a[%i - 1, %t] : memref<8x4xf32>
      affine.store %x, %a[%i, %t] : memref<8x4xf32>
    }
    affine.for %i = 0 to 8 {
      %x = affine.load %a[7 - %i, %t] : memref<8x4xf32>
      affine.store %x, %s[%i] : memref<8xf32>
    }
  }
  return
}

// No inner loop can be split, so neither is the time loop, a Gauss-Seidel sweep.
// CHECK-LABEL: func.func @in_place_sweep
// CHECK-NOT: "dhir.
func.func @in_place_sweep(%a: memref<8xf32>) {
  // expected-remark @below {{its iterations may depend on each other through what 'affine.store' writes}}
  affine.for %t = 0 to 4 {
    affine.for %i = 1 to 7 {
      %x = affine.load %a[%i - 1] : memref<8xf32>
      %y = affine.load %a[%i + 1] : memref<8xf32>
      %z = arith.addf %x, %y : f32
      affine.store %z, %a[%i] : memref<8xf32>
    }
  }
  return
}

// Each iteration reads what the next one overwrites.
// CHECK-LABEL: func.func @shift_down
// CHECK-NOT: "dhir.
func.func @shift_down(%a: memref<8xf32>) {
  // expected-remark @below {{its iterations may depend on each other through what 'affine.store' writes}}
  affine.for %i = 0 to 7 {
    %x = affine.load %a[%i + 1] : memref<8xf32>
    affine.store %x, %a[%i] : memref<8xf32>
  }
  return
}

// Iteration 0 of the loop does not write row 0 of the view, which all of them read.
// CHECK-LABEL: func.func @other_row_of_view
// CHECK-NOT: "dhir.
func.func @other_row_of_view(%b: memref<16xf32>) {
  %v = memref.subview %b[4] [8] [1] : memref<16xf32> to memref<8xf32, strided<[1], offset: 4>>
  // expected-remark @below {{it uses more than its own rows of a memref.subview it writes}}
  affine.for %i = 1 to 8 {
    %x = affine.load %v[0] : memref<8xf32, strided<[1], offset: 4>>
    affine.store %x, %v[%i] : memref<8xf32, strided<[1], offset: 4>>
  }
  return
}

// The size of a buffer is not one of its rows.
// CHECK-LABEL: func.func @size_of_view
// CHECK: "dhir.replicate"
func.func @size_of_view(%b: memref<16x?xf32>, %n: index) {
  %one = arith.constant 1.0 : f32
  %c1 = arith.constant 1 : index
  %v = memref.subview %b[4, 0] [8, %n] [1, 1] : memref<16x?xf32> to memref<8x?xf32, strided<[?, 1], offset: ?>>
  affine.for %i = 0 to 8 {
    %m = memref.dim %v, %c1 : memref<8x?xf32, strided<[?, 1], offset: ?>>
    affine.for %j = 0 to %m {
      affine.store %one, %v[%i, %j] : memref<8x?xf32, strided<[?, 1], offset: ?>>
    }
  }
  return
}

// CHECK-LABEL: func.func @rows_with_gaps
// CHECK-NOT: "dhir.
func.func @rows_with_gaps(%a: memref<8x8xf32>) {
  %one = arith.constant 1.0 : f32
  %v = memref.subview %a[0, 0] [8, 4] [1, 1] : memref<8x8xf32> to memref<8x4xf32, strided<[8, 1]>>
  // expected-remark @below {{it writes a buffer that is not contiguous in memory, whose rows MPI cannot send}}
  affine.for %i = 0 to 8 {
    affine.store %one, %v[%i, 0] : memref<8x4xf32, strided<[8, 1]>>
  }
  return
}

// Each iteration names the global itself. The replicate lists it by one name from outside the loop, so that it is copied
// to a GPU.
// CHECK-LABEL: func.func @names_global
// CHECK: %[[G:.*]] = memref.get_global @state
// CHECK: "dhir.replicate"(%arg0, %[[G]])
// CHECK-NOT: memref.get_global
memref.global "private" @state : memref<8xf32> = uninitialized
func.func @names_global(%a: memref<8xf32>) {
  affine.for %i = 0 to 8 {
    %g = memref.get_global @state : memref<8xf32>
    %x = affine.load %g[%i] : memref<8xf32>
    %y = affine.load %a[%i] : memref<8xf32>
    %z = arith.addf %x, %y : f32
    %h = memref.get_global @state : memref<8xf32>
    affine.store %z, %h[%i] : memref<8xf32>
  }
  return
}

// The body reads %m under a name of its own; the replicate lists the one it has outside the loop.
// CHECK-LABEL: func.func @view_of_either
// CHECK: %[[M:.*]] = arith.select
// CHECK: "dhir.replicate"(%[[M]], %arg3)
func.func @view_of_either(%cond: i1, %a: memref<8x4xf32>, %b: memref<8x4xf32>, %c: memref<8xf32>) {
  %m = arith.select %cond, %a, %b : memref<8x4xf32>
  affine.for %i = 0 to 8 {
    %v = memref.subview %m[%i, 0] [1, 4] [1, 1] : memref<8x4xf32> to memref<4xf32, strided<[1], offset: ?>>
    %x = affine.load %v[2] : memref<4xf32, strided<[1], offset: ?>>
    affine.store %x, %c[%i] : memref<8xf32>
  }
  return
}

// CHECK-LABEL: func.func @no_iterations
// CHECK-NOT: "dhir.
func.func @no_iterations(%a: memref<8xf32>) {
  %one = arith.constant 1.0 : f32
  // expected-remark @below {{it has no iterations}}
  affine.for %i = 4 to 4 {
    affine.store %one, %a[%i] : memref<8xf32>
  }
  return
}

// CHECK-LABEL: func.func @negative_start
// CHECK-NOT: "dhir.
func.func @negative_start(%a: memref<8xf32>) {
  %one = arith.constant 1.0 : f32
  // expected-remark @below {{its index may leave the bounds of a buffer it writes}}
  affine.for %i = -2 to 8 {
    affine.if affine_set<(d0) : (d0 >= 0)>(%i) {
      affine.store %one, %a[%i] : memref<8xf32>
    }
  }
  return
}

// CHECK-LABEL: func.func @only_reads
// CHECK-NOT: "dhir.
func.func @only_reads(%a: memref<8xf32>) {
  // expected-remark @below {{it writes no buffer}}
  affine.for %i = 0 to 8 {
    %x = affine.load %a[%i] : memref<8xf32>
  }
  return
}

// The scf.for counts as a loop beside the time loop.
// CHECK-LABEL: func.func @beside_scf_for
// CHECK-NOT: "dhir.
func.func @beside_scf_for(%a: memref<8xf32>, %b: memref<8xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %one = arith.constant 1.0 : f32
  scf.for %i = %c0 to %c8 step %c1 {
    memref.store %one, %a[%i] : memref<8xf32>
  }
  // expected-remark @below {{the loops inside it could be split only if it were the function's only loop}}
  affine.for %t = 0 to 4 {
    affine.for %i = 0 to 8 {
      %x = affine.load %a[7 - %i] : memref<8xf32>
      affine.store %x, %b[%i] : memref<8xf32>
    }
    affine.for %i = 0 to 8 {
      %x = affine.load %b[%i] : memref<8xf32>
      affine.store %x, %a[%i] : memref<8xf32>
    }
  }
  return
}

// linalg-to-dhir would make tasks of the linalg.generic, outside the time loop.
// CHECK-LABEL: func.func @beside_linalg
// CHECK-NOT: "dhir.
func.func @beside_linalg(%a: memref<8xf32>, %b: memref<8xf32>) {
  linalg.generic {indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>], iterator_types = ["parallel"]} ins(%b : memref<8xf32>) outs(%a : memref<8xf32>) {
  ^bb0(%x: f32, %y: f32):
    %z = arith.addf %x, %x : f32
    linalg.yield %z : f32
  }
  // expected-remark @below {{the loops inside it could be split only if it were the function's only loop}}
  affine.for %t = 0 to 4 {
    affine.for %i = 0 to 8 {
      %x = affine.load %a[7 - %i] : memref<8xf32>
      affine.store %x, %b[%i] : memref<8xf32>
    }
    affine.for %i = 0 to 8 {
      %x = affine.load %b[%i] : memref<8xf32>
      affine.store %x, %a[%i] : memref<8xf32>
    }
  }
  return
}

// CHECK-LABEL: func.func @under_condition
// CHECK-NOT: "dhir.
func.func @under_condition(%cond: i1, %a: memref<8xf32>) {
  %one = arith.constant 1.0 : f32
  scf.if %cond {
    // expected-remark @below {{it is inside another op or in a later block of the function}}
    affine.for %i = 0 to 8 {
      affine.store %one, %a[%i] : memref<8xf32>
    }
  }
  return
}

// CHECK-LABEL: func.func @second_block
// CHECK-NOT: "dhir.
func.func @second_block(%a: memref<8xf32>) {
  %one = arith.constant 1.0 : f32
  cf.br ^bb1
^bb1:
  // expected-remark @below {{it is inside another op or in a later block of the function}}
  affine.for %i = 0 to 8 {
    affine.store %one, %a[%i] : memref<8xf32>
  }
  return
}

// CHECK-LABEL: func.func @parallel_op
// CHECK-NOT: "dhir.
func.func @parallel_op(%a: memref<8xf32>) {
  %one = arith.constant 1.0 : f32
  // expected-remark @below {{it is an affine.parallel, and only an affine.for can be split}}
  affine.parallel (%i) = (0) to (8) {
    affine.store %one, %a[%i] : memref<8xf32>
  }
  return
}

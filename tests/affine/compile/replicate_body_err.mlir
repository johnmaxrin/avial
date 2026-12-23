// REQUIRES: tier0
// DHIR-CATEGORY: negative-check
// lower-replicate rejects a dhir.replicate whose nodes would not send exactly the rows they wrote. affine-to-dhir makes
// none of these; they can only come from the input.
// RUN: %dhir_opt %s %config_4_cpu --lower-replicate --split-input-file --verify-diagnostics

module {
  "dhir.schedule"() <{inputs = [{type = memref<8x8xf32>}, {type = memref<8x8xf32>}], scheduleName = "f"}> ({
  ^bb0(%arg0: memref<8x8xf32>, %arg1: memref<8x8xf32>):
    // expected-error @below {{failed to legalize operation 'dhir.replicate'}}
    "dhir.replicate"(%arg0, %arg1) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      %c0 = arith.constant 0 : index
      %c8 = arith.constant 8 : index
      %c1 = arith.constant 1 : index
      scf.for %i = %c0 to %c8 step %c1 {
        %0 = memref.load %arg0[%c0, %i] : memref<8x8xf32>
        // expected-error @below {{writes a buffer whose first subscript is not the index of the replicated loop alone}}
        memref.store %0, %arg1[%c0, %i] : memref<8x8xf32>
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 1 : i64} : (memref<8x8xf32>, memref<8x8xf32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

// -----

module {
  "dhir.schedule"() <{inputs = [{type = memref<8x8xf32>}, {type = memref<8x8xf32>}], scheduleName = "f"}> ({
  ^bb0(%arg0: memref<8x8xf32>, %arg1: memref<8x8xf32>):
    // expected-error @below {{failed to legalize operation 'dhir.replicate'}}
    "dhir.replicate"(%arg0, %arg1) <{operandSegmentSizes = array<i32: 2, 0>}> ({
      %c0 = arith.constant 0 : index
      %c8 = arith.constant 8 : index
      %c1 = arith.constant 1 : index
      scf.for %i = %c0 to %c8 step %c1 {
        %0 = memref.load %arg0[%i, %c0] : memref<8x8xf32>
        // expected-error @below {{writes a buffer that is not one of its 'writes'}}
        memref.store %0, %arg1[%i, %c0] : memref<8x8xf32>
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 1 : i64} : (memref<8x8xf32>, memref<8x8xf32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

// -----

module {
  func.func private @g(memref<8x8xf32>)
  "dhir.schedule"() <{inputs = [{type = memref<8x8xf32>}, {type = memref<8x8xf32>}], scheduleName = "f"}> ({
  ^bb0(%arg0: memref<8x8xf32>, %arg1: memref<8x8xf32>):
    // expected-error @below {{failed to legalize operation 'dhir.replicate'}}
    "dhir.replicate"(%arg0, %arg1) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      %c0 = arith.constant 0 : index
      %c8 = arith.constant 8 : index
      %c1 = arith.constant 1 : index
      scf.for %i = %c0 to %c8 step %c1 {
        // expected-error @below {{in a dhir.replicate: cannot tell which buffers it reads and writes}}
        func.call @g(%arg1) : (memref<8x8xf32>) -> ()
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 1 : i64} : (memref<8x8xf32>, memref<8x8xf32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

// -----

module {
  "dhir.schedule"() <{inputs = [{type = memref<8x8xf32>}, {type = memref<8x8xf32>}], scheduleName = "f"}> ({
  ^bb0(%arg0: memref<8x8xf32>, %arg1: memref<8x8xf32>):
    // expected-error @below {{failed to legalize operation 'dhir.replicate'}}
    "dhir.replicate"(%arg0, %arg1) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      %c0 = arith.constant 0 : index
      %c8 = arith.constant 8 : index
      %c1 = arith.constant 1 : index
      scf.for %i = %c0 to %c8 step %c1 {
        %0 = memref.load %arg0[%i, %c0] : memref<8x8xf32>
        memref.store %0, %arg1[%i, %c0] : memref<8x8xf32>
      }
      // expected-error @below {{the body has more than one loop}}
      scf.for %i = %c0 to %c8 step %c1 {
        %0 = memref.load %arg0[%i, %c1] : memref<8x8xf32>
        memref.store %0, %arg1[%i, %c1] : memref<8x8xf32>
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 1 : i64} : (memref<8x8xf32>, memref<8x8xf32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

// -----

module {
  "dhir.schedule"() <{inputs = [{type = memref<8xf32>}, {type = memref<8xf32>}], scheduleName = "f"}> ({
  ^bb0(%arg0: memref<8xf32>, %arg1: memref<8xf32>):
    // expected-error @below {{failed to legalize operation 'dhir.replicate'}}
    "dhir.replicate"(%arg0, %arg1) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %zero = arith.constant 0.0 : f32
      // expected-error @below {{loops with iter_args are not supported}}
      %s = scf.for %i = %c0 to %c8 step %c1 iter_args(%acc = %zero) -> (f32) {
        memref.store %acc, %arg1[%i] : memref<8xf32>
        %0 = memref.load %arg0[%i] : memref<8xf32>
        scf.yield %0 : f32
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 1 : i64} : (memref<8xf32>, memref<8xf32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

// -----

module {
  "dhir.schedule"() <{inputs = [{type = memref<8xf32>}, {type = memref<8xf32>}], scheduleName = "f"}> ({
  ^bb0(%arg0: memref<8xf32>, %arg1: memref<8xf32>):
    %z = arith.constant 0 : index
    %x = memref.load %arg0[%z] : memref<8xf32>
    %int = arith.fptosi %x : f32 to i32
    %n = arith.index_cast %int : i32 to index
    // expected-error @below {{failed to legalize operation 'dhir.replicate'}}
    "dhir.replicate"(%arg0, %arg1) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      // expected-error @below {{loop bounds and step must be constants}}
      scf.for %i = %c0 to %n step %c1 {
        %0 = memref.load %arg0[%i] : memref<8xf32>
        memref.store %0, %arg1[%i] : memref<8xf32>
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 1 : i64} : (memref<8xf32>, memref<8xf32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

// -----

module {
  "dhir.schedule"() <{inputs = [{type = memref<8xf32>}, {type = memref<8xf32>}], scheduleName = "f"}> ({
  ^bb0(%arg0: memref<8xf32>, %arg1: memref<8xf32>):
    %z = arith.constant 0 : index
    %x = memref.load %arg0[%z] : memref<8xf32>
    %int = arith.fptosi %x : f32 to i32
    %n = arith.index_cast %int : i32 to index
    // expected-error @below {{failed to legalize operation 'dhir.replicate'}}
    "dhir.replicate"(%arg0, %arg1) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      // expected-error @below {{loop bounds and step must be constants}}
      scf.for %i = %c0 to %c8 step %n {
        %0 = memref.load %arg0[%i] : memref<8xf32>
        memref.store %0, %arg1[%i] : memref<8xf32>
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 1 : i64} : (memref<8xf32>, memref<8xf32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

// -----

module {
  "dhir.schedule"() <{inputs = [{type = memref<8xf32>}, {type = memref<8xf32>}], scheduleName = "f"}> ({
  ^bb0(%arg0: memref<8xf32>, %arg1: memref<8xf32>):
    // expected-error @below {{cannot partition a loop whose step is not positive}}
    // expected-error @below {{failed to legalize operation 'dhir.replicate'}}
    "dhir.replicate"(%arg0, %arg1) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      %c0 = arith.constant 0 : index
      %c8 = arith.constant 8 : index
      %cm1 = arith.constant -1 : index
      scf.for %i = %c0 to %c8 step %cm1 {
        %0 = memref.load %arg0[%i] : memref<8xf32>
        memref.store %0, %arg1[%i] : memref<8xf32>
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 1 : i64} : (memref<8xf32>, memref<8xf32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

// -----

module {
  "dhir.schedule"() <{inputs = [{type = memref<8xf32>}, {type = memref<8xf32>}], scheduleName = "f"}> ({
  ^bb0(%arg0: memref<8xf32>, %arg1: memref<8xf32>):
    // expected-error @below {{cannot partition an empty iteration range}}
    // expected-error @below {{failed to legalize operation 'dhir.replicate'}}
    "dhir.replicate"(%arg0, %arg1) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.for %i = %c0 to %c0 step %c1 {
        %0 = memref.load %arg0[%i] : memref<8xf32>
        memref.store %0, %arg1[%i] : memref<8xf32>
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 1 : i64} : (memref<8xf32>, memref<8xf32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

// -----

// The condition keeps the stores inside the buffer, but a node sends the rows of all of its iterations.
module {
  "dhir.schedule"() <{inputs = [{type = memref<?xf32>}, {type = memref<?xf32>}], scheduleName = "f"}> ({
  ^bb0(%arg0: memref<?xf32>, %arg1: memref<?xf32>):
    // expected-error @below {{failed to legalize operation 'dhir.replicate'}}
    "dhir.replicate"(%arg0, %arg1) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %c40 = arith.constant 40 : index
      scf.for %i = %c0 to %c40 step %c1 {
        %in = arith.cmpi slt, %i, %c8 : index
        scf.if %in {
          %0 = memref.load %arg0[%i] : memref<?xf32>
          // expected-error @below {{writes a buffer that may not have a row for every iteration of the replicated loop (0 to 39)}}
          memref.store %0, %arg1[%i] : memref<?xf32>
        }
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 1 : i64} : (memref<?xf32>, memref<?xf32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

// -----

module {
  "dhir.schedule"() <{inputs = [{type = memref<8xf32>}, {type = memref<8xf32>}], scheduleName = "f"}> ({
  ^bb0(%arg0: memref<8xf32>, %arg1: memref<8xf32>):
    // expected-error @below {{failed to legalize operation 'dhir.replicate'}}
    "dhir.replicate"(%arg0, %arg1) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %c40 = arith.constant 40 : index
      scf.for %i = %c0 to %c40 step %c1 {
        %in = arith.cmpi slt, %i, %c8 : index
        scf.if %in {
          %0 = memref.load %arg0[%i] : memref<8xf32>
          // expected-error @below {{writes a buffer that may not have a row for every iteration of the replicated loop (0 to 39)}}
          memref.store %0, %arg1[%i] : memref<8xf32>
        }
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 1 : i64} : (memref<8xf32>, memref<8xf32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

// -----

// Reads what the iteration before wrote.
module {
  "dhir.schedule"() <{inputs = [{type = memref<8xf32>}], scheduleName = "f"}> ({
  ^bb0(%arg0: memref<8xf32>):
    // expected-error @below {{failed to legalize operation 'dhir.replicate'}}
    "dhir.replicate"(%arg0) <{operandSegmentSizes = array<i32: 0, 1>}> ({
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      scf.for %i = %c1 to %c8 step %c1 {
        %p = arith.subi %i, %c1 : index
        // expected-error @below {{accesses an element that another iteration of the replicated loop writes}}
        %0 = memref.load %arg0[%p] : memref<8xf32>
        memref.store %0, %arg0[%i] : memref<8xf32>
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 1 : i64} : (memref<8xf32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

// -----

// Reads what the next iteration overwrites.
module {
  "dhir.schedule"() <{inputs = [{type = memref<9x8xf32>}], scheduleName = "f"}> ({
  ^bb0(%arg0: memref<9x8xf32>):
    // expected-error @below {{failed to legalize operation 'dhir.replicate'}}
    "dhir.replicate"(%arg0) <{operandSegmentSizes = array<i32: 0, 1>}> ({
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      scf.for %i = %c0 to %c8 step %c1 {
        %n = arith.addi %i, %c1 : index
        scf.for %j = %c0 to %c8 step %c1 {
          // expected-error @below {{accesses an element that another iteration of the replicated loop writes}}
          %0 = memref.load %arg0[%n, %j] : memref<9x8xf32>
          memref.store %0, %arg0[%i, %j] : memref<9x8xf32>
        }
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 1 : i64} : (memref<9x8xf32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

// -----

// All iterations read what the first one writes.
module {
  "dhir.schedule"() <{inputs = [{type = memref<8xf32>}], scheduleName = "f"}> ({
  ^bb0(%arg0: memref<8xf32>):
    // expected-error @below {{failed to legalize operation 'dhir.replicate'}}
    "dhir.replicate"(%arg0) <{operandSegmentSizes = array<i32: 0, 1>}> ({
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      scf.for %i = %c0 to %c8 step %c1 {
        // expected-error @below {{accesses an element that another iteration of the replicated loop writes}}
        %0 = memref.load %arg0[%c0] : memref<8xf32>
        memref.store %0, %arg0[%i] : memref<8xf32>
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 1 : i64} : (memref<8xf32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

// -----

module {
  "dhir.schedule"() <{inputs = [{type = memref<16xf32>}], scheduleName = "f"}> ({
  ^bb0(%arg0: memref<16xf32>):
    %v = memref.subview %arg0[4] [8] [1] : memref<16xf32> to memref<8xf32, strided<[1], offset: 4>>
    // expected-error @below {{cannot split a loop that writes a memref.subview and uses other rows of it}}
    // expected-error @below {{failed to legalize operation 'dhir.replicate'}}
    "dhir.replicate"(%v) <{operandSegmentSizes = array<i32: 0, 1>}> ({
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      scf.for %i = %c1 to %c8 step %c1 {
        %0 = memref.load %v[%c0] : memref<8xf32, strided<[1], offset: 4>>
        memref.store %0, %v[%i] : memref<8xf32, strided<[1], offset: 4>>
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 1 : i64} : (memref<8xf32, strided<[1], offset: 4>>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

// -----

module {
  "dhir.schedule"() <{inputs = [{type = memref<8xf32>}, {type = memref<8xf32>}], scheduleName = "f"}> ({
  ^bb0(%arg0: memref<8xf32>, %arg1: memref<8xf32>):
    "dhir.replicate"(%arg0, %arg1) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      scf.for %i = %c0 to %c8 step %c1 {
        %0 = memref.load %arg0[%i] : memref<8xf32>
        memref.store %0, %arg1[%i] : memref<8xf32>
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 1 : i64} : (memref<8xf32>, memref<8xf32>) -> ()
    // expected-error @below {{repeats the replicateID 1 of another dhir.replicate or dhir.task in its schedule}}
    "dhir.replicate"(%arg0, %arg1) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      scf.for %i = %c0 to %c8 step %c1 {
        %0 = memref.load %arg0[%i] : memref<8xf32>
        memref.store %0, %arg1[%i] : memref<8xf32>
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 1 : i64} : (memref<8xf32>, memref<8xf32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

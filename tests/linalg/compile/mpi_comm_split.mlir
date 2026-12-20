// REQUIRES: tier0
// DHIR-CATEGORY: mpi-lowering
// mpi.comm_split's new communicator is loaded at the width of MPI_Comm, then
// converted to the i64 that carries communicators: a pointer for Open MPI
// (ptrtoint), an int for MPICH (sext). Loading Open MPI's pointer as an i32
// kept only its low 32 bits (tests/linalg/handwritten/mpi_comm_split.mlir runs it).
// RUN: sed 's/IMPL/OpenMPI/' %s | %dhir_opt --dhir-convert-mpi-to-llvm | FileCheck %s --check-prefix=OMPI
// RUN: sed 's/IMPL/MPICH/' %s | %dhir_opt --dhir-convert-mpi-to-llvm | FileCheck %s --check-prefix=MPICH

// OMPI: %[[OUT:.*]] = llvm.alloca %{{.*}} x !llvm.ptr
// OMPI: llvm.call @MPI_Comm_split(%{{.*}}, %{{.*}}, %{{.*}}, %[[OUT]]) : (!llvm.ptr, i32, i32, !llvm.ptr) -> i32
// OMPI-NEXT: %[[NEW:.*]] = llvm.load %[[OUT]] : !llvm.ptr -> !llvm.ptr
// OMPI-NEXT: llvm.intr.stackrestore
// OMPI-NEXT: %[[I64:.*]] = llvm.ptrtoint %[[NEW]] : !llvm.ptr to i64
// OMPI-NEXT: %[[COMM:.*]] = llvm.inttoptr %[[I64]] : i64 to !llvm.ptr
// OMPI: llvm.call @MPI_Comm_rank(%[[COMM]],

// MPICH: %[[OUT:.*]] = llvm.alloca %{{.*}} x i32
// MPICH: llvm.call @MPI_Comm_split(%{{.*}}, %{{.*}}, %{{.*}}, %[[OUT]]) : (i32, i32, i32, !llvm.ptr) -> i32
// MPICH-NEXT: %[[NEW:.*]] = llvm.load %[[OUT]] : !llvm.ptr -> i32
// MPICH-NEXT: llvm.intr.stackrestore
// MPICH-NEXT: %[[I64:.*]] = llvm.sext %[[NEW]] : i32 to i64
// MPICH-NEXT: %[[COMM:.*]] = llvm.trunc %[[I64]] : i64 to i32
// MPICH: llvm.call @MPI_Comm_rank(%[[COMM]],
module attributes {dlti.dl_spec = #dlti.dl_spec<"MPI:Implementation" = "IMPL">} {
  func.func @f(%color: i32, %key: i32) -> i32 {
    %comm = mpi.comm_world : !mpi.comm
    %new = mpi.comm_split(%comm, %color, %key) : !mpi.comm
    %rank = mpi.comm_rank(%new) : i32
    return %rank : i32
  }
}

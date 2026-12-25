// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// convert-dhir-to-mpi leaves MPI_Init to the program that calls the lowered
// function (calling it twice is an MPI error), unless asked to emit it:
// emit-mpi-init=true on the pass or dhir-pipeline, --emit-mpi-init in the
// original interface. --skip-mpi-init, the default now, is still accepted.

// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=NO_INIT
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --std-to-dhir --dhir-to-mpi --skip-mpi-init | FileCheck %s --check-prefix=NO_INIT
// RUN: %dhir_opt %s --dhir-attach-topology=config=%config_4_cpu --dhir-pipeline="linalg-to-dhir std-to-dhir dhir-to-mpi" | FileCheck %s --check-prefix=NO_INIT
// RUN: %dhir_opt %s --dhir-attach-topology=config=%config_4_cpu --convert-linalg-to-dhir --convert-linalg-to-loops --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s --check-prefix=NO_INIT

// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --std-to-dhir --dhir-to-mpi --emit-mpi-init | FileCheck %s --check-prefix=INIT
// RUN: %dhir_opt %s --dhir-attach-topology=config=%config_4_cpu --dhir-pipeline="linalg-to-dhir std-to-dhir dhir-to-mpi emit-mpi-init=true" | FileCheck %s --check-prefix=INIT
// RUN: %dhir_opt %s --dhir-attach-topology=config=%config_4_cpu --convert-linalg-to-dhir --convert-linalg-to-loops --convert-std-to-dhir --convert-dhir-to-mpi=emit-mpi-init=true | FileCheck %s --check-prefix=INIT

// RUN: not %dhir_opt %s %config_4_cpu --dhir-to-mpi --emit-mpi-init --skip-mpi-init 2>&1 | FileCheck %s --check-prefix=BOTH
// RUN: not %dhir_opt %s --emit-mpi-init 2>&1 | FileCheck %s --check-prefix=NO_CONFIG

// NO_INIT-LABEL: func.func @add(
// NO_INIT-NOT:   mpi.init
// NO_INIT:       mpi.comm_world
// NO_INIT-NOT:   mpi.init

// INIT-LABEL:    func.func @add(
// INIT-NEXT:       mpi.init
// INIT:            mpi.comm_world

// BOTH: error: --emit-mpi-init and --skip-mpi-init cannot be combined
// NO_CONFIG: error: dhir-attach-topology needs a system config

func.func @add(%a: memref<8xf32>, %o: memref<8xf32>) {
  linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%o : memref<8xf32>)
  return
}

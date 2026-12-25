cmake_minimum_required(VERSION 3.20.0)
project(DHIR LANGUAGES C CXX)


set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  find_package(MLIR REQUIRED CONFIG)

  message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
  message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

  set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
  set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)
  set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

  list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
  list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

  include(TableGen)
  include(AddLLVM)
  include(AddMLIR)
  include(HandleLLVMOptions)
else()
  # Build via external projects mechanism
  set(MLIR_MAIN_SRC_DIR ${LLVM_MAIN_SRC_DIR}/../mlir)
  set(MLIR_INCLUDE_DIR ${MLIR_MAIN_SRC_DIR}/include)
  set(MLIR_GENERATED_INCLUDE_DIR ${LLVM_BINARY_DIR}/tools/mlir/include)
  set(MLIR_INCLUDE_DIRS "${MLIR_INCLUDE_DIR};${MLIR_GENERATED_INCLUDE_DIR}")
endif()


include_directories(${CMAKE_BINARY_DIR})
include_directories(${CMAKE_SOURCE_DIR})

include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
link_directories(${LLVM_BUILD_LIBRARY_DIR})
add_definitions(${LLVM_DEFINITIONS})

get_property(extension_libs GLOBAL PROPERTY MLIR_EXTENSION_LIBS)

# Sanitizers for dhir-opt and the run-time libraries, e.g. -DDHIR_SANITIZERS="address;undefined". A report stops the
# program, so a test fails on it. LLVM and MLIR are not instrumented, and memory they allocate from a pool that
# instrumented code poisoned looks like an error: with address, set ASAN_OPTIONS=allow_user_poisoning=0.
set(DHIR_SANITIZERS "" CACHE STRING "Sanitizers for dhir-opt and the run-time libraries (a list, as for -fsanitize=)")
if(DHIR_SANITIZERS)
  list(JOIN DHIR_SANITIZERS "," sanitizers)
  set(sanitizer_flags -fsanitize=${sanitizers} -fno-sanitize-recover=all)
  if("undefined" IN_LIST DHIR_SANITIZERS)
    # The vptr check needs the type information of LLVM's classes, which an LLVM without RTTI does not have.
    list(APPEND sanitizer_flags -fno-sanitize=vptr)
  endif()
  add_compile_options(${sanitizer_flags} -fno-omit-frame-pointer -g1)
  add_link_options(${sanitizer_flags})
endif()

find_package(MPI REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(HWLOC REQUIRED IMPORTED_TARGET hwloc)

add_library(dhir_runtime STATIC
  libs/regionExchange.cc
  libs/runtimeHardwareMapping.cc
)

target_link_libraries(dhir_runtime
  PUBLIC
    MPI::MPI_CXX
    PkgConfig::HWLOC
)

# PMPI profiler (libs/dhirProfile.h). Nothing links it by default: link it ahead
# of the MPI libraries to count a program's MPI calls
# (tests/tools/build_and_run_mpi.sh --profile).
add_library(dhir_profile STATIC
  libs/dhirProfile.c
)

target_link_libraries(dhir_profile
  PUBLIC
    MPI::MPI_C
)

# Run-time support for programs with GPU tasks: loads GPU modules on first use
# (libs/dhirGpu.c) and keeps data on the GPU between tasks
# (libs/dhirGpuMemory.c). Link it with the --wrap flags in DHIR_GPU_WRAP_FLAGS
# (tests/tools/env.sh) ahead of libmlir_cuda_runtime.
add_library(dhir_gpu STATIC
  libs/dhirGpu.c
  libs/dhirGpuMemory.c
)

# Mock of MLIR's CUDA runtime wrappers for host-side tests of GPU programs
# (tests/tools/build_and_run_mpi.sh --mock-gpu).
add_library(dhir_mock_gpu STATIC
  tests/tools/mock_gpu/mock_gpu.c
)

add_subdirectory(dialect)

add_mlir_conversion_library(MPIToLLVMConversion
  conversions/MPIToLLVM.cc

  ADDITIONAL_HEADER_DIRS
    ${MLIR_MAIN_INCLUDE_DIR}/mlir/Conversion/MPIToLLVM


  LINK_LIBS PUBLIC
    MLIRDLTIDialect
    MLIRLLVMCommonConversion
    MLIRLLVMDialect
    MLIRMPIDialect
)

target_include_directories(MPIToLLVMConversion
  PRIVATE
    ${LLVM_BUILD_MAIN_INCLUDE_DIR}
    ${MLIR_MAIN_INCLUDE_DIR}                         # MLIR source includes
    ${LLVM_BUILD_DIR}/tools/mlir/include             # generated MLIR headers
)



# Add executable and link it with the parser library
add_llvm_executable(dhir-opt
  main.cc
  analysis/arrayPartitionAnalysis.cc
  analysis/bodyWrites.cc
  analysis/broadcastAnalysis.cc
  analysis/depGraph.cc
  analysis/insoutAnalysis.cc
  analysis/linalgPartition.cc
  analysis/polyhedralAnalysis.cc
  conversions/affineToDhir.cc
  conversions/checkDeviceAccess.cc
  conversions/deallocateBuffers.cc
  conversions/dhirToMPI.cc
  conversions/foldConstantTransposes.cc
  conversions/fuseElementwise.cc
  conversions/gpuStaging.cc
  conversions/gpuTarget.cc
  conversions/linalgToDhir.cc
  conversions/lowerConvergeOp.cc
  conversions/lowerMPIDialect.cc
  conversions/lowerReplicateOp.cc
  conversions/mapGpuTasks.cc
  conversions/mathToLibm.cc
  conversions/parallelizeTasks.cc
  conversions/stdToDhir.cc
  conversions/topology.cc
  conversions/wrapAsserts.cc
  libs/clusterConfig.cc
  libs/dhirDialect.cc
  libs/dhirOps.cc
  libs/mpiExchange.cc
  libs/registration.cc
  libs/taskBuilder.cc
  libs/workSplit.cc

  DEPENDS
    MLIRDhirDialectIncGen
)
# DHIR's MPIToLLVMConversion defines mpi::populateMPIToLLVMConversionPatterns
# and mpi::registerConvertMPIToLLVMInterface, as upstream's MLIRMPIToLLVM (which
# MLIRRegisterAllPasses pulls in) does. With static archives, listing it first
# makes the linker take these from DHIR's library; if anything ever needs
# another symbol of upstream's object file, the link fails with duplicate
# symbols rather than silently picking one.
# MLIRRegisterAllDialects and MLIRRegisterAllPasses bring in every dialect and
# conversion library, and MLIROptLib the parser and pass manager.
target_link_libraries(dhir-opt
  PRIVATE
    MPIToLLVMConversion
    ${extension_libs}
    MLIRRegisterAllDialects
    MLIRRegisterAllPasses
    MLIROptLib
    MLIRGPUToLLVMIRTranslation
    MLIRBuiltinToLLVMIRTranslation
    MLIRLLVMToLLVMIRTranslation
)

# Runs lit tiers 0 and 1 of the whole test suite on this build, with the lit on
# PATH. lit reads more options from the environment, e.g.
# LIT_OPTS="-j1 --filter=polybench".
add_custom_target(check-dhir
  COMMAND ${CMAKE_COMMAND} -E env
    DHIR_BUILD_DIR=${CMAKE_BINARY_DIR}
    DHIR_TEST_OUTPUT=${CMAKE_BINARY_DIR}/lit_output
    lit -sv ${CMAKE_SOURCE_DIR}/tests -Dtiers=0,1
  COMMENT "Running lit tiers 0 and 1"
  USES_TERMINAL
  VERBATIM
)
add_dependencies(check-dhir
  dhir-opt dhir_runtime dhir_profile dhir_gpu dhir_mock_gpu
)

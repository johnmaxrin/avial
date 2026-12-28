// PMPI profiler for DHIR programs (libdhir_profile, built from dhirProfile.c).
//
// Linked ahead of the MPI libraries, it wraps the MPI functions the generated
// code (conversions/MPIToLLVM.cc) and the runtime
// (libs/runtimeHardwareMapping.cc, libs/regionExchange.cc) call, plus
// MPI_Init_thread (counted as MPI_Init), and counts per rank: calls, time
// (PMPI_Wtime) and bytes sent and received (count x PMPI_Type_size). Nothing
// links it by default: tests/tools/build_and_run_mpi.sh does with --profile (or
// DHIR_PROFILE=1). Drivers declare these functions weak
// (tests/tools/driver_utils.h), so they link with or without it. In programs
// with GPU tasks, libdhir_gpu reports the GPU runtime's copies and
// synchronizations to it (the GPU columns); without libdhir_gpu, those columns
// are n/a.
#ifndef DHIR_PROFILE_H
#define DHIR_PROFILE_H

#ifdef __cplusplus
extern "C" {
#endif

// Zeroes this rank's counters and restarts its wall clock. Local: no MPI calls.
void dhir_prof_reset(void);

// Collective over MPI_COMM_WORLD: gathers every rank's counters to rank 0 with
// PMPI calls (so the report is not counted), and rank 0 prints a table in the
// paper's column order and one `DHIR_PROF,key=value,...` line per rank. The
// counters cover the calls since the last reset (or since MPI_Init). Node and
// Type come from the runtime's cached rank map (dhir_runtime_rank_node), "?"
// before a generated function has run.
void dhir_prof_report(void);

// For libdhir_gpu (libs/dhirGpuMemory.c), which wraps the GPU runtime: record
// one mgpuMemcpy (timed until its stream is synchronized) or one wait for a
// stream, taking `ms`. libdhir_gpu declares them weak.
void dhir_prof_gpu_memcpy(double ms);
void dhir_prof_gpu_sync(double ms);

#ifdef __cplusplus
}
#endif

#endif // DHIR_PROFILE_H

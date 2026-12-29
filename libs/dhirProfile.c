// PMPI profiler for DHIR programs: see dhirProfile.h.
//
// Each wrapper calls the PMPI_ entry point, adds the call's time to its
// function's counter and the bytes it moves on this rank:
// - point to point: count x type size (MPI_Recv: the count received, which
//   can be less than the count requested; MPI_Irecv: the count requested, and
//   the time the message takes is mostly MPI_Waitall's);
// - collectives: the bytes of this rank's send buffer (none for MPI_IN_PLACE)
//   and of its receive buffer (MPI_Gather and MPI_Gatherv: at the root only;
//   MPI_Bcast: sent at the root, received elsewhere);
// - MPI_Allgatherv and MPI_Gatherv with MPI_IN_PLACE, which name no send
//   buffer: the rank's own block, already in the receive buffer, counts as sent
//   by MPI_Allgatherv and as received by neither.
// MPI calls are made outside OpenMP regions, so the counters are not shared
// between threads.
#include "dhirProfile.h"

#include <mpi.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Order of the per-function fields in the DHIR_PROF line.
enum {
  P_SEND,
  P_RECV,
  P_BARRIER,
  P_ALLREDUCE,
  P_ALLGATHER,
  P_ALLGATHERV,
  P_REDUCE_SCATTER_BLOCK,
  P_GATHER,
  P_GATHERV,
  P_BCAST,
  P_ISEND,
  P_IRECV,
  P_WAITALL,
  P_COMM_RANK,
  P_COMM_SIZE,
  P_COMM_SPLIT,
  P_INIT,
  P_FINALIZE,
  P_ABORT,
  P_COUNT
};

static const char *const kNames[P_COUNT] = {"MPI_Send",
                                            "MPI_Recv",
                                            "MPI_Barrier",
                                            "MPI_Allreduce",
                                            "MPI_Allgather",
                                            "MPI_Allgatherv",
                                            "MPI_Reduce_scatter_block",
                                            "MPI_Gather",
                                            "MPI_Gatherv",
                                            "MPI_Bcast",
                                            "MPI_Isend",
                                            "MPI_Irecv",
                                            "MPI_Waitall",
                                            "MPI_Comm_rank",
                                            "MPI_Comm_size",
                                            "MPI_Comm_split",
                                            "MPI_Init",
                                            "MPI_Finalize",
                                            "MPI_Abort"};

// Doubles throughout, so one MPI_DOUBLE gather carries a rank's counters
// (exact up to 2^53 calls or bytes).
typedef struct {
  double calls, ms, sent, recv;
} Counter;
// dhir_prof_report copies the counters into a double array and reads them back
// as Counters.
_Static_assert(sizeof(Counter) == 4 * sizeof(double), "Counter has padding");

static Counter counters[P_COUNT];
static double startTime; // PMPI_Wtime at MPI_Init or the last reset

// GPU runtime calls, reported by libdhir_gpu (libs/dhirGpuMemory.c).
typedef struct {
  double memcpyCalls, memcpyMs, syncCalls, syncMs;
} GpuCounters;
static GpuCounters gpu;

void dhir_prof_gpu_memcpy(double ms) {
  gpu.memcpyCalls += 1;
  gpu.memcpyMs += ms;
}

void dhir_prof_gpu_sync(double ms) {
  gpu.syncCalls += 1;
  gpu.syncMs += ms;
}

// Defined by libdhir_gpu: whether this program reports GPU calls at all.
int dhir_gpu_linked(void) __attribute__((weak));

static void record(int fn, double start, double sent, double recv) {
  counters[fn].calls += 1;
  counters[fn].ms += (PMPI_Wtime() - start) * 1e3;
  counters[fn].sent += sent;
  counters[fn].recv += recv;
}

static double bytes(int count, MPI_Datatype type) {
  int size = 0;
  PMPI_Type_size(type, &size);
  return (double)count * size;
}

static int commSize(MPI_Comm comm) {
  int n = 0;
  PMPI_Comm_size(comm, &n);
  return n;
}

static int commRank(MPI_Comm comm) {
  int r = 0;
  PMPI_Comm_rank(comm, &r);
  return r;
}

//===----------------------------------------------------------------------===//
// Wrappers
//===----------------------------------------------------------------------===//

int MPI_Init(int *argc, char ***argv) {
  int rc = PMPI_Init(argc, argv);
  startTime = PMPI_Wtime();
  counters[P_INIT].calls += 1;
  return rc;
}

// Counted as MPI_Init. Wrapped so that a driver that asks for thread support
// still starts the wall clock.
int MPI_Init_thread(int *argc, char ***argv, int required, int *provided) {
  int rc = PMPI_Init_thread(argc, argv, required, provided);
  startTime = PMPI_Wtime();
  counters[P_INIT].calls += 1;
  return rc;
}

int MPI_Finalize(void) {
  counters[P_FINALIZE].calls += 1;
  return PMPI_Finalize();
}

int MPI_Abort(MPI_Comm comm, int errorcode) {
  counters[P_ABORT].calls += 1;
  return PMPI_Abort(comm, errorcode);
}

int MPI_Comm_rank(MPI_Comm comm, int *rank) {
  double t = PMPI_Wtime();
  int rc = PMPI_Comm_rank(comm, rank);
  record(P_COMM_RANK, t, 0, 0);
  return rc;
}

int MPI_Comm_size(MPI_Comm comm, int *size) {
  double t = PMPI_Wtime();
  int rc = PMPI_Comm_size(comm, size);
  record(P_COMM_SIZE, t, 0, 0);
  return rc;
}

int MPI_Comm_split(MPI_Comm comm, int color, int key, MPI_Comm *newcomm) {
  double t = PMPI_Wtime();
  int rc = PMPI_Comm_split(comm, color, key, newcomm);
  record(P_COMM_SPLIT, t, 0, 0);
  return rc;
}

int MPI_Barrier(MPI_Comm comm) {
  double t = PMPI_Wtime();
  int rc = PMPI_Barrier(comm);
  record(P_BARRIER, t, 0, 0);
  return rc;
}

int MPI_Send(const void *buf, int count, MPI_Datatype datatype, int dest,
             int tag, MPI_Comm comm) {
  double t = PMPI_Wtime();
  int rc = PMPI_Send(buf, count, datatype, dest, tag, comm);
  record(P_SEND, t, bytes(count, datatype), 0);
  return rc;
}

int MPI_Recv(void *buf, int count, MPI_Datatype datatype, int source, int tag,
             MPI_Comm comm, MPI_Status *status) {
  // The generated code passes MPI_STATUS_IGNORE: receive into a status of our
  // own to learn the count received.
  MPI_Status own;
  if (status == MPI_STATUS_IGNORE)
    status = &own;
  double t = PMPI_Wtime();
  int rc = PMPI_Recv(buf, count, datatype, source, tag, comm, status);
  int received = count;
  if (rc == MPI_SUCCESS &&
      (PMPI_Get_count(status, datatype, &received) != MPI_SUCCESS ||
       received == MPI_UNDEFINED))
    received = count;
  record(P_RECV, t, 0, bytes(received, datatype));
  return rc;
}

int MPI_Isend(const void *buf, int count, MPI_Datatype datatype, int dest,
              int tag, MPI_Comm comm, MPI_Request *request) {
  double t = PMPI_Wtime();
  int rc = PMPI_Isend(buf, count, datatype, dest, tag, comm, request);
  record(P_ISEND, t, bytes(count, datatype), 0);
  return rc;
}

int MPI_Irecv(void *buf, int count, MPI_Datatype datatype, int source, int tag,
              MPI_Comm comm, MPI_Request *request) {
  double t = PMPI_Wtime();
  int rc = PMPI_Irecv(buf, count, datatype, source, tag, comm, request);
  record(P_IRECV, t, 0, bytes(count, datatype));
  return rc;
}

int MPI_Waitall(int count, MPI_Request requests[], MPI_Status statuses[]) {
  double t = PMPI_Wtime();
  int rc = PMPI_Waitall(count, requests, statuses);
  record(P_WAITALL, t, 0, 0);
  return rc;
}

int MPI_Allreduce(const void *sendbuf, void *recvbuf, int count,
                  MPI_Datatype datatype, MPI_Op op, MPI_Comm comm) {
  double t = PMPI_Wtime();
  int rc = PMPI_Allreduce(sendbuf, recvbuf, count, datatype, op, comm);
  double n = bytes(count, datatype);
  record(P_ALLREDUCE, t, sendbuf == MPI_IN_PLACE ? 0 : n, n);
  return rc;
}

int MPI_Allgather(const void *sendbuf, int sendcount, MPI_Datatype sendtype,
                  void *recvbuf, int recvcount, MPI_Datatype recvtype,
                  MPI_Comm comm) {
  double t = PMPI_Wtime();
  int rc = PMPI_Allgather(sendbuf, sendcount, sendtype, recvbuf, recvcount,
                          recvtype, comm);
  double sent = sendbuf == MPI_IN_PLACE ? 0 : bytes(sendcount, sendtype);
  record(P_ALLGATHER, t, sent, bytes(recvcount, recvtype) * commSize(comm));
  return rc;
}

// The bytes a v-collective receives into a buffer of one block per rank: all of
// them, but for the caller's own if it is there already.
static double blockBytes(const void *sendbuf, const int counts[],
                         MPI_Datatype type, MPI_Comm comm) {
  double n = 0;
  int size = commSize(comm);
  for (int r = 0; r < size; r++)
    n += bytes(counts[r], type);
  return sendbuf == MPI_IN_PLACE ? n - bytes(counts[commRank(comm)], type) : n;
}

int MPI_Allgatherv(const void *sendbuf, int sendcount, MPI_Datatype sendtype,
                   void *recvbuf, const int recvcounts[], const int displs[],
                   MPI_Datatype recvtype, MPI_Comm comm) {
  double t = PMPI_Wtime();
  int rc = PMPI_Allgatherv(sendbuf, sendcount, sendtype, recvbuf, recvcounts,
                           displs, recvtype, comm);
  double sent = sendbuf == MPI_IN_PLACE
                    ? bytes(recvcounts[commRank(comm)], recvtype)
                    : bytes(sendcount, sendtype);
  record(P_ALLGATHERV, t, sent,
         blockBytes(sendbuf, recvcounts, recvtype, comm));
  return rc;
}

int MPI_Reduce_scatter_block(const void *sendbuf, void *recvbuf, int recvcount,
                             MPI_Datatype datatype, MPI_Op op, MPI_Comm comm) {
  double t = PMPI_Wtime();
  int rc = PMPI_Reduce_scatter_block(sendbuf, recvbuf, recvcount, datatype, op,
                                     comm);
  double n = bytes(recvcount, datatype);
  record(P_REDUCE_SCATTER_BLOCK, t,
         sendbuf == MPI_IN_PLACE ? 0 : n * commSize(comm), n);
  return rc;
}

int MPI_Gather(const void *sendbuf, int sendcount, MPI_Datatype sendtype,
               void *recvbuf, int recvcount, MPI_Datatype recvtype, int root,
               MPI_Comm comm) {
  double t = PMPI_Wtime();
  int rc = PMPI_Gather(sendbuf, sendcount, sendtype, recvbuf, recvcount,
                       recvtype, root, comm);
  int atRoot = commRank(comm) == root;
  double sent = sendbuf == MPI_IN_PLACE ? 0 : bytes(sendcount, sendtype);
  double recv = atRoot ? bytes(recvcount, recvtype) * commSize(comm) : 0;
  record(P_GATHER, t, sent, recv);
  return rc;
}

int MPI_Gatherv(const void *sendbuf, int sendcount, MPI_Datatype sendtype,
                void *recvbuf, const int recvcounts[], const int displs[],
                MPI_Datatype recvtype, int root, MPI_Comm comm) {
  double t = PMPI_Wtime();
  int rc = PMPI_Gatherv(sendbuf, sendcount, sendtype, recvbuf, recvcounts,
                        displs, recvtype, root, comm);
  double sent = sendbuf == MPI_IN_PLACE ? 0 : bytes(sendcount, sendtype);
  // The receive arguments mean something at the root only.
  double recv = commRank(comm) == root
                    ? blockBytes(sendbuf, recvcounts, recvtype, comm)
                    : 0;
  record(P_GATHERV, t, sent, recv);
  return rc;
}

int MPI_Bcast(void *buffer, int count, MPI_Datatype datatype, int root,
              MPI_Comm comm) {
  double t = PMPI_Wtime();
  int rc = PMPI_Bcast(buffer, count, datatype, root, comm);
  double n = bytes(count, datatype);
  int atRoot = commRank(comm) == root;
  record(P_BCAST, t, atRoot ? n : 0, atRoot ? 0 : n);
  return rc;
}

// The node a rank runs on, from the runtime's rank map
// (libs/runtimeHardwareMapping.cc); weak, so the profiler also links into
// programs without the runtime.
int dhir_runtime_rank_node(int rank, const char **nodeId, int *gpuCount)
    __attribute__((weak));

// Node id and type (CPU, or GPU if its node has GPUs) of `rank`, or "?".
static void rankNode(int rank, const char **node, const char **type) {
  const char *id;
  int gpus;
  *node = *type = "?";
  if (dhir_runtime_rank_node && dhir_runtime_rank_node(rank, &id, &gpus) >= 0) {
    *node = id;
    *type = gpus > 0 ? "GPU" : "CPU";
  }
}

//===----------------------------------------------------------------------===//
// Reset and report
//===----------------------------------------------------------------------===//

void dhir_prof_reset(void) {
  memset(counters, 0, sizeof counters);
  memset(&gpu, 0, sizeof gpu);
  startTime = PMPI_Wtime();
}

// What one rank sends to rank 0: its counters, its wall time, whether it
// reports GPU calls, then its GPU counters.
enum {
  kWall = P_COUNT * 4,
  kGpuLinked,
  kGpuMemcpyCalls,
  kGpuMemcpyMs,
  kGpuSyncCalls,
  kGpuSyncMs,
  kPerRank
};

// The GPU memcpy (freq, ms) and GPU sync (ms) cells of a rank, or n/a.
static void gpuCells(const double *v, char *memcpyCell, char *syncCell,
                     size_t size) {
  if (!v[kGpuLinked]) {
    snprintf(memcpyCell, size, "n/a");
    snprintf(syncCell, size, "n/a");
    return;
  }
  snprintf(memcpyCell, size, "%.0f, %.3f", v[kGpuMemcpyCalls], v[kGpuMemcpyMs]);
  snprintf(syncCell, size, "%.3f", v[kGpuSyncMs]);
}

// One rank's totals, in the paper's grouping: Send, Recv and Barrier have
// their own columns; every other wrapped function is "Other MPI".
typedef struct {
  double otherCalls, otherMs, totalMs, sent, recv;
} Totals;

static Totals totals(const Counter *c) {
  Totals t = {0, 0, 0, 0, 0};
  for (int f = 0; f < P_COUNT; f++) {
    t.totalMs += c[f].ms;
    t.sent += c[f].sent;
    t.recv += c[f].recv;
    if (f != P_SEND && f != P_RECV && f != P_BARRIER) {
      t.otherCalls += c[f].calls;
      t.otherMs += c[f].ms;
    }
  }
  return t;
}

static void printRow(int rank, const double *v) {
  const Counter *c = (const Counter *)v;
  Totals t = totals(c);
  const char *node, *type;
  rankNode(rank, &node, &type);
  char memcpyCell[64], syncCell[64];
  gpuCells(v, memcpyCell, syncCell, sizeof memcpyCell);
  printf("| %d | %s | %s | %.0f, %.3f | %.0f, %.3f | %.0f, %.3f | %.0f, %.3f | "
         "%.3f | %.0f / %.0f | %s | %s | %.3f |\n",
         rank, node, type, c[P_SEND].calls, c[P_SEND].ms, c[P_RECV].calls,
         c[P_RECV].ms, c[P_BARRIER].calls, c[P_BARRIER].ms, t.otherCalls,
         t.otherMs, t.totalMs, t.sent, t.recv, memcpyCell, syncCell, v[kWall]);
}

static void printMachineLine(int rank, const double *v) {
  const Counter *c = (const Counter *)v;
  Totals t = totals(c);
  const char *node, *type;
  rankNode(rank, &node, &type);
  printf("DHIR_PROF,rank=%d,node=%s,type=%s,send_n=%.0f,send_ms=%.3f,"
         "recv_n=%.0f,recv_ms=%.3f,barrier_n=%.0f,barrier_ms=%.3f,"
         "other_n=%.0f,other_ms=%.3f,mpi_ms=%.3f,bytes_sent=%.0f,"
         "bytes_recv=%.0f,",
         rank, node, type, c[P_SEND].calls, c[P_SEND].ms, c[P_RECV].calls,
         c[P_RECV].ms, c[P_BARRIER].calls, c[P_BARRIER].ms, t.otherCalls,
         t.otherMs, t.totalMs, t.sent, t.recv);
  if (v[kGpuLinked])
    printf("gpu_memcpy_n=%.0f,gpu_memcpy_ms=%.3f,gpu_sync_ms=%.3f,"
           "gpu_sync_n=%.0f,",
           v[kGpuMemcpyCalls], v[kGpuMemcpyMs], v[kGpuSyncMs],
           v[kGpuSyncCalls]);
  else
    printf("gpu_memcpy_n=n/a,gpu_memcpy_ms=n/a,gpu_sync_ms=n/a,"
           "gpu_sync_n=n/a,");
  printf("wall_ms=%.3f", v[kWall]);
  // Per function: calls/ms/bytes sent/bytes received.
  for (int f = 0; f < P_COUNT; f++)
    printf(",%s=%.0f/%.3f/%.0f/%.0f", kNames[f], c[f].calls, c[f].ms, c[f].sent,
           c[f].recv);
  printf("\n");
}

void dhir_prof_report(void) {
  double mine[kPerRank];
  memcpy(mine, counters, sizeof counters);
  mine[kWall] = (PMPI_Wtime() - startTime) * 1e3;
  mine[kGpuLinked] = dhir_gpu_linked && dhir_gpu_linked();
  mine[kGpuMemcpyCalls] = gpu.memcpyCalls;
  mine[kGpuMemcpyMs] = gpu.memcpyMs;
  mine[kGpuSyncCalls] = gpu.syncCalls;
  mine[kGpuSyncMs] = gpu.syncMs;

  int rank = 0, size = 0;
  PMPI_Comm_rank(MPI_COMM_WORLD, &rank);
  PMPI_Comm_size(MPI_COMM_WORLD, &size);
  double *all = NULL;
  if (rank == 0) {
    all = (double *)malloc(sizeof(double) * kPerRank * size);
    if (!all) {
      fprintf(stderr, "dhir_prof_report: out of memory\n");
      PMPI_Abort(MPI_COMM_WORLD, 2);
    }
  }
  PMPI_Gather(mine, kPerRank, MPI_DOUBLE, all, kPerRank, MPI_DOUBLE, 0,
              MPI_COMM_WORLD);
  if (rank != 0)
    return;

  int anyGpu = 0;
  for (int r = 0; r < size; r++)
    anyGpu |= all[(size_t)r * kPerRank + kGpuLinked] != 0;
  printf("DHIR profile: %d ranks, MPI and GPU calls since the last reset; "
         "times in ms\n",
         size);
  if (anyGpu)
    printf("GPU memcpy: each copy timed until its stream is synchronized (the "
           "profiler synchronizes before and after every copy); GPU sync: time "
           "the host waits for kernels, before copies too\n");
  else
    printf("GPU columns n/a: no GPU runtime linked\n");
  printf("| Rank | Node | Type | MPI Send (freq, ms) | MPI Recv (freq, ms) | "
         "MPI Barrier (freq, ms) | Other MPI (freq, ms) | MPI Total (ms) | "
         "Bytes sent/recv | GPU memcpy (freq, ms) | GPU sync (ms) | "
         "Wall (ms) |\n");
  printf("|---|---|---|---|---|---|---|---|---|---|---|---|\n");
  for (int r = 0; r < size; r++)
    printRow(r, all + (size_t)r * kPerRank);
  for (int r = 0; r < size; r++)
    printMachineLine(r, all + (size_t)r * kPerRank);
  fflush(stdout);
  free(all);
}

"""A remaining halo must not hide a full transfer inside the timestep loop."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'bench'))
from check_cpu_plans import check_time_loop, fast_arm

arm = fast_arm(Path(sys.argv[1]).read_text())
check_time_loop(arm, 2, True)
for operation in ('func.call @dhir_comm_bcast(', 'func.call @dhir_comm_allgather_rows(', 'mpi.send('):
    mutated = arm.replace('omp.parallel', operation + ')\n            omp.parallel', 1)
    try:
        check_time_loop(mutated, 2, True)
    except ValueError as error:
        if not str(error).startswith(('whole-grid', 'unexpected per-step')):
            raise
    else:
        raise RuntimeError(f'accepted a repeated transfer via {operation}')

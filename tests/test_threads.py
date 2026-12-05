import os
import subprocess
import sys

import pytest

PROBE = (
    "from concurrent.futures import ProcessPoolExecutor; from threadpoolctl import threadpool_info; "
    "blas = lambda info: sorted({i['num_threads'] for i in info if i['user_api'] == 'blas'}); "
    "print(blas(threadpool_info()), blas(ProcessPoolExecutor(1).submit(threadpool_info).result()))"
)


@pytest.mark.parametrize("imports", ["import musclegen, numpy, scipy.linalg", "import numpy, scipy.linalg, musclegen"])
def test_blas_runs_on_one_thread_in_every_process_whatever_loads_first(imports):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="8")
    run = subprocess.run([sys.executable, "-c", f"{imports}; {PROBE}"], env=env, capture_output=True, text=True)
    assert run.stdout.strip() == "[1] [1]", run.stderr

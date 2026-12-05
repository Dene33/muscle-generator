"""BLAS runs on one thread in every process: the pipeline's operations are small, and results do not depend on cores."""

import os

from threadpoolctl import threadpool_limits

os.environ["OPENBLAS_NUM_THREADS"] = "1"
threadpool_limits(limits=1, user_api="blas")

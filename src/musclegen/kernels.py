import numba
import numpy as np


@numba.njit(parallel=True, cache=True)
def winners(
    scores: np.ndarray, owners: np.ndarray, tau: np.ndarray, starts: np.ndarray, ends: np.ndarray
) -> np.ndarray:
    picked = np.full(len(starts), -1, np.int64)
    for s in numba.prange(len(starts)):
        best = np.inf
        for i in range(starts[s], ends[s]):
            value = scores[i] / tau[owners[i]]
            if value < 1.0 and value < best:
                best = value
                picked[s] = i
    return picked

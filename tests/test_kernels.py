import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from musclegen.kernels import winners


def reference(scores, owners, tau, starts):
    segment = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(scores)]))
    normal = scores / tau[owners]
    normal[normal >= 1] = np.inf
    best = np.minimum.reduceat(normal, starts)
    hit = np.isfinite(normal) & (normal == best[segment])
    first = np.r_[True, segment[hit][1:] != segment[hit][:-1]]
    out = np.full(len(starts), -1)
    out[segment[hit][first]] = np.flatnonzero(hit)[first]
    return out


@settings(max_examples=50)
@given(st.integers(0, 10_000))
def test_winners_match_numpy_reference_including_ties(seed):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 6, 200)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    scores = rng.choice(np.linspace(0.1, 2, 8), sizes.sum()).astype(np.float32)
    owners = rng.integers(0, 4, sizes.sum()).astype(np.int16)
    tau = rng.uniform(0.5, 2, 4)
    np.testing.assert_array_equal(
        winners(scores, owners, tau, starts, np.r_[starts[1:], sizes.sum()]), reference(scores, owners, tau, starts)
    )

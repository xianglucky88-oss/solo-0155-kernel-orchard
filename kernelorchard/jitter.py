from math import isfinite
from .cholesky import NotPositiveDefinite, cholesky


def stabilized_factor(matrix, *, max_jitter=1e-5):
    if not isfinite(max_jitter) or max_jitter < 0:
        raise ValueError('invalid jitter limit')
    try:
        return cholesky(matrix), 0.0
    except NotPositiveDefinite as failure:
        if not max_jitter:
            raise
        initial_failure = failure
    scale = max(row[i] for i, row in enumerate(matrix))
    jitter = min(max_jitter, max(1e-15, 1e-12 * scale))
    while True:
        try:
            return cholesky(matrix, jitter), jitter
        except NotPositiveDefinite:
            if jitter == max_jitter:
                raise NotPositiveDefinite('jitter limit reached') from initial_failure
            jitter = min(max_jitter, jitter * 10)

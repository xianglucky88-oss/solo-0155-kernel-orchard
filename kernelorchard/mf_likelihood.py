from dataclasses import dataclass
from math import fsum, log, pi

from .cholesky import NotPositiveDefinite
from .jitter import stabilized_factor
from .mf_station import Aggregate
from .triangular import lower_solve, transpose_solve


def _posterior_matrix(aggregate, *, max_jitter=1e-5):
    rank = aggregate.rank
    # A = I + Phi^T R^-1 Phi; prior weight covariance is the identity.
    matrix = [[0.0] * rank for _ in range(rank)]
    for q in range(rank):
        for s in range(rank):
            matrix[q][s] = aggregate.gram[q][s] + (1.0 if q == s else 0.0)
    factor, jitter = stabilized_factor(tuple(map(tuple, matrix)), max_jitter=max_jitter)
    # Posterior weight mean m = A^-1 Phi^T R^-1 y.
    mean = transpose_solve(factor, lower_solve(factor, aggregate.cross))
    return factor, mean, jitter


@dataclass(frozen=True, slots=True)
class WeightPosterior:
    mean: tuple
    factor: tuple
    jitter: float

    def covariance(self):
        # Cov(w|y) = A^-1 = L^-T L^-1.
        rank = len(self.factor)
        identity = tuple(tuple(1.0 if q == s else 0.0 for s in range(rank))
                         for q in range(rank))
        columns = [transpose_solve(self.factor, lower_solve(self.factor, col))
                   for col in identity]
        return tuple(tuple(columns[s][q] for s in range(rank)) for q in range(rank))


def marginal_likelihood(aggregate, *, max_jitter=1e-5):
    """Joint marginal log likelihood of all readings via the Woodbury identity.

    For y ~ N(0, Phi Phi^T + R) with identity weight prior,

        log p(y) = -1/2 [ y^T R^-1 y - b^T A^-1 b
                          + log|R| + log|A| + n log(2 pi) ],

    where b = Phi^T R^-1 y and A = I + Phi^T R^-1 Phi.
    """
    if not isinstance(aggregate, Aggregate):
        raise ValueError('marginal_likelihood requires an Aggregate')
    factor, mean, _ = _posterior_matrix(aggregate, max_jitter=max_jitter)
    explained = fsum(b * m for b, m in zip(aggregate.cross, mean))
    log_det_a = 2.0 * fsum(log(row[i]) for i, row in enumerate(factor))
    n = aggregate.count
    return (-0.5 * (aggregate.quadratic - explained + aggregate.log_det_r
                    + log_det_a + n * log(2.0 * pi)))


def weight_posterior(aggregate, *, max_jitter=1e-5):
    factor, mean, jitter = _posterior_matrix(aggregate, max_jitter=max_jitter)
    return WeightPosterior(mean=mean, factor=factor, jitter=jitter)

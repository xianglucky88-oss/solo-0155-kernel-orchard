from dataclasses import dataclass
from math import fsum, log

from .mf_matrices import design_matrix, noise_diagonal, values


def local_statistics(dataset, kernel):
    """Reduce one station to fixed-rank, additive sufficient statistics.

    The station keeps its readings and known noise variances locally and only
    returns ``Phi^T R^-1 Phi`` (rank x rank), ``Phi^T R^-1 y`` (rank), the
    weighted quadratic form and the noise log-determinant. Every exchanged
    object's size is fixed by the kernel feature rank, not the reading count.
    """
    phi, (n_c, n_f) = design_matrix(dataset, kernel)
    total = n_c + n_f
    if total == 0:
        raise ValueError('station has no readings')
    rank = kernel.rank
    if any(len(row) != rank for row in phi):
        raise ValueError('design matrix column count does not match kernel rank')
    r_diagonal = noise_diagonal(dataset)
    target = values(dataset)

    gram = [[0.0] * rank for _ in range(rank)]
    cross = [0.0] * rank
    quadratic = 0.0
    log_det_r = 0.0
    for t in range(total):
        precision = 1.0 / r_diagonal[t]
        row = phi[t]
        value = target[t]
        quadratic += value * value * precision
        log_det_r += log(r_diagonal[t])
        weighted_value = value * precision
        for q in range(rank):
            cross[q] += row[q] * weighted_value
            gram_q = gram[q]
            for s in range(q, rank):
                gram_q[s] += precision * row[q] * row[s]
    for q in range(rank):
        for s in range(q):
            gram[q][s] = gram[s][q]
    return StationSummary(
        gram=tuple(map(tuple, gram)),
        cross=tuple(cross),
        quadratic=quadratic,
        log_det_r=log_det_r,
        count=total,
        coarse_count=n_c,
        fine_count=n_f,
    )


@dataclass(frozen=True, slots=True)
class StationSummary:
    gram: tuple
    cross: tuple
    quadratic: float
    log_det_r: float
    count: int
    coarse_count: int
    fine_count: int

    def __post_init__(self):
        rank = len(self.gram)
        if rank == 0 or any(len(row) != rank for row in self.gram):
            raise ValueError('station gram matrix must be non-empty and square')
        if len(self.cross) != rank:
            raise ValueError('station cross vector size mismatch')
        if self.count != self.coarse_count + self.fine_count or self.count <= 0:
            raise ValueError('station counts are inconsistent')

    @property
    def rank(self):
        return len(self.gram)

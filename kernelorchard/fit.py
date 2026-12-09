from dataclasses import dataclass
from math import fsum

from .covariance import training_covariance
from .dataset import Dataset
from .jitter import stabilized_factor
from .kernels import Kernel
from .qr import qr
from .scaling import Scaling
from .trend import Trend
from .triangular import lower_solve, transpose_solve


@dataclass(frozen=True, slots=True)
class Posterior:
    data: Dataset
    kernel: Kernel
    scaling: Scaling
    factor: tuple
    alpha: tuple
    jitter: float
    max_jitter: float
    normalize: bool
    trend: Trend | None = None
    design: tuple | None = None
    beta: tuple | None = None
    trend_factor: tuple | None = None
    design_factor: tuple | None = None
    design_projection: tuple | None = None


def _identifiable(factor):
    diagonal = [abs(row[i]) for i, row in enumerate(factor)]
    limit = 1e-12 * (max(diagonal) if diagonal else 0.0)
    return all(entry > limit for entry in diagonal)


def fit(data, kernel, *, normalize=False, max_jitter=1e-5, scaling=None, trend=None):
    if data.dimension != len(kernel.scales):
        raise ValueError('dataset and kernel dimensions differ')
    if trend is not None and not isinstance(trend, Trend):
        trend = Trend(trend)
    if trend is not None and trend.dimension is not None and trend.dimension != data.dimension:
        raise ValueError('trend and dataset dimensions differ')
    training_values = tuple(record.value for record in data.records)
    scaling = scaling or Scaling.from_values(training_values, normalize)
    matrix = training_covariance(data, kernel, scaling)
    factor, used_jitter = stabilized_factor(matrix, max_jitter=max_jitter)
    target = tuple(scaling.encode(value) for value in training_values)
    if trend is None:
        alpha = transpose_solve(factor, lower_solve(factor, target))
        return Posterior(data, kernel, scaling, factor, alpha, used_jitter, max_jitter, normalize)
    design = trend.design(tuple(record.location for record in data.records))
    if len(design) < len(trend.basis):
        raise ValueError('trend basis is not identifiable from the observations')
    whitened = tuple(lower_solve(factor, column) for column in zip(*design))
    q, r = qr(tuple(zip(*whitened)))
    _, raw_r = qr(design)
    if not (_identifiable(r) and _identifiable(raw_r)):
        raise ValueError('trend basis is not identifiable from the observations')
    projected = lower_solve(factor, target)
    beta = transpose_solve(tuple(zip(*r)), tuple(
        fsum(qi * yi for qi, yi in zip(column, projected)) for column in zip(*q)))
    residual = tuple(value - fsum(h * b for h, b in zip(row, beta))
                     for value, row in zip(target, design))
    alpha = transpose_solve(factor, lower_solve(factor, residual))
    projection = tuple(zip(*(transpose_solve(factor, lower_solve(factor, column))
                            for column in zip(*design))))
    return Posterior(data, kernel, scaling, factor, alpha, used_jitter, max_jitter, normalize,
                     trend=trend, design=design, beta=beta, trend_factor=tuple(zip(*r)),
                     design_factor=tuple(zip(*raw_r)), design_projection=projection)

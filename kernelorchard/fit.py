from dataclasses import dataclass

from .covariance import training_covariance
from .dataset import Dataset
from .grouped import build_grouped_backend, grouped_is_supported
from .jitter import stabilized_factor
from .kernels import Kernel
from .scaling import Scaling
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
    grouped: object | None = None


def fit(data, kernel, *, normalize=False, max_jitter=1e-5, scaling=None):
    if data.dimension != len(kernel.scales):
        raise ValueError('dataset and kernel dimensions differ')
    training_values = tuple(record.value for record in data.records)
    scaling = scaling or Scaling.from_values(training_values, normalize)
    target = tuple(scaling.encode(value) for value in training_values)

    if grouped_is_supported(data, scaling):
        grouped = build_grouped_backend(
            data, kernel, scaling, max_jitter=max_jitter
        )
        return Posterior(
            data, kernel, scaling, grouped.factor, grouped.group_alpha,
            grouped.jitter, max_jitter, normalize, grouped,
        )

    matrix = training_covariance(data, kernel, scaling)
    factor, used_jitter = stabilized_factor(matrix, max_jitter=max_jitter)
    alpha = transpose_solve(factor, lower_solve(factor, target))
    return Posterior(data, kernel, scaling, factor, alpha, used_jitter,
                     max_jitter, normalize)

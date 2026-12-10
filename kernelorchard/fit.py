from dataclasses import dataclass

from .batch import SurveyBatch
from .covariance import training_covariance
from .dataset import Dataset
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


def fit(data, kernel, *, normalize=False, max_jitter=1e-5, scaling=None):
    if isinstance(data, SurveyBatch):
        from .survey import fit_survey

        return fit_survey(data, kernel, normalize=normalize, max_jitter=max_jitter, scaling=scaling)
    if data.dimension != len(kernel.scales):
        raise ValueError('dataset and kernel dimensions differ')
    training_values = tuple(record.value for record in data.records)
    scaling = scaling or Scaling.from_values(training_values, normalize)
    matrix = training_covariance(data, kernel, scaling)
    factor, used_jitter = stabilized_factor(matrix, max_jitter=max_jitter)
    target = tuple(scaling.encode(value) for value in training_values)
    alpha = transpose_solve(factor, lower_solve(factor, target))
    return Posterior(data, kernel, scaling, factor, alpha, used_jitter, max_jitter, normalize)

from dataclasses import dataclass

from . import extended
from .cholesky import NotPositiveDefinite, cholesky
from .covariance import training_covariance
from .dataset import Dataset
from .jitter import stabilized_factor
from .kernels import Kernel
from .scaling import Scaling
from .triangular import lower_solve, transpose_solve

# A pivot below this fraction of the largest kernel diagonal cannot be
# resolved accurately in a single-precision factor: the subtractive variance
# and leave-one-out formulas would lose relative precision there.  The fit is
# upgraded to the extended engine before rounding can turn a still-positive
# variance into zero.
_EXTENDED_PIVOT_RATIO = 1e-6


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
    extended_precision: bool = False
    alpha_extended: tuple = ()


def _float_factor_is_reliable(matrix):
    """Factor in working precision and report whether the pivots stay resolved."""
    if not matrix:
        return ()
    try:
        factor = cholesky(matrix)
    except NotPositiveDefinite:
        return None
    scale = max(row[i] for i, row in enumerate(matrix))
    smallest = min(row[i] ** 2 for i, row in enumerate(factor))
    if smallest <= _EXTENDED_PIVOT_RATIO * scale:
        return None
    return factor


def fit(data, kernel, *, normalize=False, max_jitter=1e-5, scaling=None):
    if data.dimension != len(kernel.scales):
        raise ValueError('dataset and kernel dimensions differ')
    training_values = tuple(record.value for record in data.records)
    scaling = scaling or Scaling.from_values(training_values, normalize)
    matrix = training_covariance(data, kernel, scaling)
    target = tuple(scaling.encode(value) for value in training_values)

    factor = _float_factor_is_reliable(matrix)
    if factor is not None:
        alpha = transpose_solve(factor, lower_solve(factor, target))
        return Posterior(data, kernel, scaling, factor, alpha, 0.0,
                         max_jitter, normalize, False)

    # The matrix is mathematically positive definite but too ill-conditioned
    # for a single-precision factor.  Recompute it in extended precision using
    # the same kernel parameters and per-record measurement variances; this is
    # a precision upgrade rather than a diagonal perturbation.
    noise_transform = scaling.noise
    try:
        extended_factor = extended.extended_factor(data, kernel, noise_transform)
    except ValueError:
        extended_factor = None
    else:
        alpha_dd = extended.extended_alpha(extended_factor, target)
        alpha = tuple(extended.dd_value(value) for value in alpha_dd)
        return Posterior(data, kernel, scaling, extended_factor, alpha, 0.0,
                         max_jitter, normalize, True, tuple(alpha_dd))

    # Only a genuinely singular system (e.g. duplicate zero-noise records)
    # reaches the explicit stabilization path, and only when the caller allows
    # it.  No jitter is introduced on the caller's behalf otherwise.
    factor, used_jitter = stabilized_factor(matrix, max_jitter=max_jitter)
    alpha = transpose_solve(factor, lower_solve(factor, target))
    return Posterior(data, kernel, scaling, factor, alpha, used_jitter,
                     max_jitter, normalize, False)

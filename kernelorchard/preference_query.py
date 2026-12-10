"""Batch win-probability queries against one fitted preference model.

Queries never refit and never see the original comparisons. They use only the
shared :class:`PreferencePosterior`: the posterior over the two latent
responses at a queried pair is jointly Gaussian, and the same Bradley-Terry
logistic preference model turns that joint posterior into a win probability.

For a Gaussian latent margin ``d = f_a - f_b`` with mean ``m`` and variance
``v``, the Bradley-Terry win probability is averaged under the posterior via
the MacKay approximation

    P(a beats b) = sigmoid(m / sqrt(1 + pi * v / 8)),

the standard closed-form expectation of the logistic under a Gaussian, which
reduces to the plain Bradley-Terry rule when the posterior variance is zero.
"""
from dataclasses import dataclass
from math import fsum, pi, sqrt

from .point import point
from .preferences import logistic
from .triangular import lower_solve, transpose_solve


@dataclass(frozen=True, slots=True)
class WinProbability:
    left: tuple[float, ...]
    right: tuple[float, ...]
    win_probability: float
    margin_mean: float
    margin_variance: float

    @property
    def lose_probability(self):
        return 1.0 - self.win_probability


@dataclass(frozen=True, slots=True)
class PreferencePrediction:
    mean: float
    variance: float
    basis: tuple[float, ...]


def _posterior_block(model, location, inverse_mode):
    location = point(location)
    if len(location) != len(model.kernel.scales):
        raise ValueError('query dimension mismatch')
    cross = tuple(model.kernel(location, reference) for reference in model.coordinates)
    # B = (K + W^-1); model.factor is the lower Cholesky factor L of B.
    basis = lower_solve(model.factor, cross)
    # Laplace posterior mean: k_*^T B^-1 f_hat. B^-1 = L^-T L^-1, so both a
    # forward and a backward solve are required; a single solve would yield
    # L^-1 f_hat and break invariance to the ordering of the latent indices.
    mean = fsum(cross[i] * inverse_mode[i] for i in range(len(cross)))
    variance = max(0.0, model.kernel.variance - fsum(value * value for value in basis))
    return PreferencePrediction(mean, variance, basis)


def joint_preference(model, locations):
    """Joint posterior mean vector and covariance matrix over ``locations``."""
    inverse_mode = transpose_solve(model.factor, lower_solve(model.factor, model.mode))
    predictions = [_posterior_block(model, location, inverse_mode) for location in locations]
    means = tuple(item.mean for item in predictions)
    size = len(locations)
    matrix = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(i + 1):
            if i == j:
                covariance = predictions[i].variance
            else:
                covariance = model.kernel(locations[i], locations[j]) - fsum(
                    a * b for a, b in zip(predictions[i].basis, predictions[j].basis))
                if covariance < 0:
                    covariance = 0.0
            matrix[i][j] = matrix[j][i] = covariance
    return means, tuple(map(tuple, matrix))


def win_probability(model, left, right):
    """Probability that ``left`` beats ``right`` under the shared model."""
    left, right = point(left), point(right)
    means, covariance = joint_preference(model, (left, right))
    margin_mean = means[0] - means[1]
    margin_variance = max(0.0, (covariance[0][0] + covariance[1][1]
                                - 2.0 * covariance[0][1]))
    denominator = sqrt(1.0 + pi * margin_variance / 8.0)
    probability = logistic(margin_mean / denominator)
    # Keep the result strictly inside (0, 1) while allowing confident limits.
    probability = min(1.0 - 1e-15, max(1e-15, probability))
    return WinProbability(left, right, probability, margin_mean, margin_variance)


def query_pairs(model, pairs):
    """Batch query: each item is ``(left_location, right_location)``."""
    cache = {}
    results = []
    for left_raw, right_raw in pairs:
        left, right = point(left_raw), point(right_raw)
        key = (left, right)
        if key not in cache:
            cache[key] = win_probability(model, left, right)
        results.append(cache[key])
    return tuple(results)

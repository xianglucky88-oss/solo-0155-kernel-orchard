"""Laplace approximation for the Bradley-Terry preference Gaussian process.

The latent utility function ``f`` gets a Gaussian-process prior built from the
shared spatial :class:`Kernel`. Each comparison contributes a Bradley-Terry
logistic likelihood

    P(winner beats loser | f) = sigmoid(f_winner - f_loser).

There are no numerical readings, so the posterior mode has no closed form; it is
located by Newton iterations (Laplace approximation). At every iteration each
station contributes only an additive gradient vector and Hessian entries, which
is exactly what makes the federated fit identical to a centralized fit on the
pooled comparisons.
"""
from dataclasses import dataclass
from math import fsum, log, sqrt

from .federation import PreferenceStore, SiteContribution
from .jitter import stabilized_factor
from .kernels import Kernel
from .preferences import log_logistic
from .triangular import lower_solve, transpose_solve


@dataclass(frozen=True, slots=True)
class PreferencePosterior:
    kernel: Kernel
    coordinates: tuple[tuple[float, ...], ...]
    mode: tuple[float, ...]
    factor: tuple
    gradient: tuple[float, ...]
    log_evidence: float
    iterations: int
    jitter: float
    max_jitter: float


def _kernel_matrix(coordinates, kernel):
    size = len(coordinates)
    matrix = [[0.0] * size for _ in range(size)]
    for i, left in enumerate(coordinates):
        for j in range(i + 1):
            entry = kernel(left, coordinates[j])
            matrix[i][j] = matrix[j][i] = entry
    return matrix


def _global_index(stores):
    """Assign one global latent index to every distinct coordinate."""
    coordinates = []
    index_of = {}
    for store in stores:
        for location in store.coordinates():
            if location not in index_of:
                index_of[location] = len(coordinates)
                coordinates.append(location)
    return tuple(coordinates), index_of


def _aggregated_contribution(stores, index_of, latent):
    """Collect each station's local statistics and remap to global indices."""
    size = len(latent)
    gradient = [0.0] * size
    weights, rows, columns = [], [], []
    for store in stores:
        local_coordinates = store.coordinates()
        local_latent = tuple(latent[index_of[location]] for location in local_coordinates)
        contribution = store.contribution(local_latent)
        local_to_global = tuple(index_of[location] for location in local_coordinates)
        for local, value in enumerate(contribution.gradient):
            if value:
                gradient[local_to_global[local]] += value
        for weight, win, lose in zip(contribution.weights,
                                     contribution.winner_rows,
                                     contribution.loser_rows):
            weights.append(weight)
            rows.append(local_to_global[win])
            columns.append(local_to_global[lose])
    return SiteContribution(tuple(gradient), tuple(weights),
                            tuple(rows), tuple(columns))


def _add_hessian(matrix, contribution):
    for weight, win, lose in zip(contribution.weights,
                                 contribution.winner_rows, contribution.loser_rows):
        matrix[win][win] += weight
        matrix[lose][lose] += weight
        matrix[win][lose] -= weight
        matrix[lose][win] -= weight


def _laplace(kernel, coordinates, stores, index_of, *, tol, max_iterations, max_jitter):
    size = len(coordinates)
    prior = _kernel_matrix(coordinates, kernel)
    latent = [0.0] * size
    jitter = 0.0
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        contribution = _aggregated_contribution(stores, index_of, latent)
        hessian = [row[:] for row in prior]
        _add_hessian(hessian, contribution)
        factor, jitter = stabilized_factor(hessian, max_jitter=max_jitter)
        # R&W algorithm 3.1 Newton step: f_new = B^-1 (grad p + W f), where B
        # = K + W^-1. This avoids ever inverting K explicitly.
        target = list(contribution.gradient)
        for weight, win, lose in zip(contribution.weights,
                                     contribution.winner_rows, contribution.loser_rows):
            target[win] += weight * latent[win]
            target[lose] += weight * latent[lose]
        next_latent = transpose_solve(factor, lower_solve(factor, target))
        change = sqrt(fsum((next_latent[i] - latent[i]) ** 2
                           for i in range(size)))
        latent = list(next_latent)
        if change <= tol:
            break
    else:
        raise ArithmeticError('Laplace iterations did not converge')

    mode = tuple(latent)
    contribution = _aggregated_contribution(stores, index_of, latent)
    evidence = _log_evidence(prior, factor, latent, contribution)
    return PreferencePosterior(kernel, coordinates, mode, factor,
                               contribution.gradient, evidence,
                               iterations, jitter, max_jitter)


def _log_evidence(prior, factor, latent, contribution):
    """log p(comparisons) under the Laplace approximation, R&W eq. 3.74."""
    size = len(latent)
    data_fit = 0.0
    for weight, win, lose in zip(contribution.weights,
                                 contribution.winner_rows, contribution.loser_rows):
        margin = latent[win] - latent[lose]
        data_fit += log_logistic(margin)
    quadratic = -0.5 * fsum(latent[i] * fsum(prior[i][j] * latent[j]
                                             for j in range(size))
                            for i in range(size))
    complexity = -fsum(log(row[i]) for i, row in enumerate(factor))
    return data_fit + quadratic + complexity


def fit_preferences(preferences, kernel, *, dimension=None,
                    tol=1e-8, max_iterations=64, max_jitter=1e-5):
    """Centralized fit from a pooled sequence of :class:`Preference` records."""
    records = tuple(preferences)
    if not records:
        raise ValueError('at least one preference comparison is required')
    dimension = dimension or len(records[0].winner)
    if kernel is None or len(kernel.scales) != dimension:
        raise ValueError('kernel dimension differs from preference locations')
    store = PreferenceStore(dimension, records, 'central')
    coordinates, index_of = _global_index([store])
    return _laplace(kernel, coordinates, [store], index_of,
                    tol=tol, max_iterations=max_iterations, max_jitter=max_jitter)


def fit_federated(stores, kernel, *, tol=1e-8, max_iterations=64, max_jitter=1e-5):
    """Fit the shared model from preference records held by separate stations.

    The stations only expose their coordinates and additive likelihood
    contributions; the comparisons themselves remain local. The result is the
    same posterior as pooling every record (see :func:`fit_preferences`).
    """
    stores = tuple(stores)
    if not stores or not any(store.records for store in stores):
        raise ValueError('at least one preference comparison is required')
    dimension = next(store.dimension for store in stores if store.records)
    if any(store.dimension != dimension for store in stores):
        raise ValueError('stations must share one spatial dimension')
    if len(kernel.scales) != dimension:
        raise ValueError('kernel dimension differs from preference locations')
    coordinates, index_of = _global_index(stores)
    return _laplace(kernel, coordinates, stores, index_of,
                    tol=tol, max_iterations=max_iterations, max_jitter=max_jitter)

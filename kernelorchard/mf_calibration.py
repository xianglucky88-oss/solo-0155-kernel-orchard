from dataclasses import dataclass

from .cholesky import NotPositiveDefinite
from .mf_likelihood import marginal_likelihood
from .mf_predict import fit_multifidelity
from .mf_station import aggregate


@dataclass(frozen=True, slots=True)
class FederatedCalibration:
    winner: int
    scores: tuple
    fit: object
    aggregates: tuple


def federated_calibrate(stations, kernels, *, max_jitter=1e-5):
    """Rank candidate finite-dimensional kernels by joint marginal likelihood.

    Each station only exchanges fixed-rank summaries per candidate; the center
    aggregates them and scores the joint likelihood of every reading. The
    winning fit supplies fine-response prediction means and cross-location
    covariance.
    """
    if not stations:
        raise ValueError('at least one station is required')
    if not kernels:
        raise ValueError('at least one candidate kernel is required')
    aggregates, scores = [], []
    for kernel in kernels:
        summaries = []
        for station in stations:
            summaries.append(station.summarize(kernel))
        combined = aggregate(summaries)
        try:
            score = marginal_likelihood(combined, max_jitter=max_jitter)
        except NotPositiveDefinite:
            aggregates.append(None)
            scores.append(None)
        else:
            aggregates.append(combined)
            scores.append(score)
    valid = [i for i, score in enumerate(scores) if score is not None]
    if not valid:
        raise ValueError('no candidate kernel admits a fit')
    winner = max(valid, key=lambda i: scores[i])
    fit = fit_multifidelity(aggregates[winner], kernels[winner], max_jitter=max_jitter)
    return FederatedCalibration(
        winner=winner,
        scores=tuple(scores),
        fit=fit,
        aggregates=tuple(aggregates),
    )


def calibrate_multifidelity(dataset, kernels, *, max_jitter=1e-5):
    """Centralized convenience wrapper over a single pooled dataset."""
    from .mf_station import Station
    station = Station('pooled', dataset)
    return federated_calibrate((station,), kernels, max_jitter=max_jitter)

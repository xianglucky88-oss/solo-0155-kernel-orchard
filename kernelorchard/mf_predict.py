from dataclasses import dataclass
from math import fsum

from .mf_likelihood import marginal_likelihood, weight_posterior
from .mf_station import Aggregate, aggregate


@dataclass(frozen=True, slots=True)
class MultiFidelityFit:
    kernel: object
    posterior: object
    aggregate: Aggregate
    log_likelihood: float
    jitter: float

    @property
    def weight_mean(self):
        return self.posterior.mean

    def weight_covariance(self):
        return self.posterior.covariance()


def fit_multifidelity(source, kernel, *, max_jitter=1e-5):
    """Fit the two-fidelity model from an Aggregate or station summaries."""
    if isinstance(source, Aggregate):
        combined = source
    else:
        combined = aggregate(source)
    if combined.rank != kernel.rank:
        raise ValueError('aggregate feature rank does not match kernel')
    posterior = weight_posterior(combined, max_jitter=max_jitter)
    score = marginal_likelihood(combined, max_jitter=max_jitter)
    return MultiFidelityFit(kernel, posterior, combined, score, posterior.jitter)


def fine_predict(fit, location):
    """Fine latent response mean and (latent) variance at one location."""
    feature = fit.kernel.fine_feature(location)
    mean = fsum(w * x for w, x in zip(fit.weight_mean, feature))
    covariance = fit.weight_covariance()
    variance = fsum(feature[q] * covariance[q][s] * feature[s]
                    for q in range(len(feature)) for s in range(len(feature)))
    return mean, variance


def coarse_predict(fit, location):
    """Coarse latent response mean and (latent) variance at one location."""
    rank_f = fit.kernel.fine.rank
    feature = fit.kernel.coarse_feature(location) + tuple(0.0 for _ in range(rank_f))
    mean = fsum(w * x for w, x in zip(fit.weight_mean, feature))
    covariance = fit.weight_covariance()
    variance = fsum(feature[q] * covariance[q][s] * feature[s]
                    for q in range(len(feature)) for s in range(len(feature)))
    return mean, variance


def fine_joint(fit, locations):
    """Fine posterior means and cross-location covariance over many points."""
    features = [fit.kernel.fine_feature(location) for location in locations]
    covariance = fit.weight_covariance()
    means = tuple(fsum(w * x for w, x in zip(fit.weight_mean, feature))
                  for feature in features)
    size = len(features)
    matrix = [[0.0] * size for _ in range(size)]
    for i, left in enumerate(features):
        for j in range(i + 1):
            right = features[j]
            entry = fsum(left[q] * covariance[q][s] * right[s]
                         for q in range(len(left)) for s in range(len(left)))
            matrix[i][j] = matrix[j][i] = entry
    return means, tuple(map(tuple, matrix))

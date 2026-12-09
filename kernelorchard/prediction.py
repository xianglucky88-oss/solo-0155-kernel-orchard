from dataclasses import dataclass
from math import fsum, isfinite, sqrt

from .projection import projection
from .variance import variance_of


@dataclass(frozen=True, slots=True)
class Prediction:
    mean: float
    variance: float

    @property
    def deviation(self):
        return sqrt(self.variance)


def predict(model, location, *, observation_noise=0):
    if not isfinite(observation_noise) or observation_noise < 0:
        raise ValueError('query noise must be a nonnegative variance')
    _, mean, basis, trend_basis = projection(model, location)
    variance = variance_of(model.kernel.variance, basis)
    if trend_basis is not None:
        variance += fsum(x * x for x in trend_basis)
    variance = model.scaling.variance(variance)
    return Prediction(model.scaling.decode(mean), variance + observation_noise)

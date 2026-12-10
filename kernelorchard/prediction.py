from dataclasses import dataclass
from math import isfinite, sqrt

from .linear_gp import is_functional_query, predict_functional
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
    if is_functional_query(location) or hasattr(model, "batch"):
        mean, variance = predict_functional(model, location)
        return Prediction(mean, variance + observation_noise)

    _, mean, basis = projection(model, location)
    variance = model.scaling.variance(variance_of(model.kernel.variance, basis))
    return Prediction(model.scaling.decode(mean), variance + observation_noise)

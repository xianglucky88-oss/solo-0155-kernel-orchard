from math import isfinite
from .prediction import predict


def confidence_interval(model, location, *, deviations=1.96, observation_noise=0):
    if not isfinite(deviations) or deviations < 0:
        raise ValueError('deviation count must be finite and nonnegative')
    estimate = predict(model, location, observation_noise=observation_noise)
    half_width = deviations * estimate.deviation
    return estimate.mean - half_width, estimate.mean + half_width

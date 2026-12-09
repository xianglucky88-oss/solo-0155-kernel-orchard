from math import fsum, log, pi
from .triangular import lower_solve


def log_likelihood(model):
    """Evaluate the fit in the original measurement units.

    Fits carrying a background trend are scored by the restricted likelihood:
    the trend coefficients are projected out, so the value is invariant to
    rewrites of the trend basis and to shifts of the readings inside the
    trend space.
    """
    target = tuple(model.scaling.encode(r.value) for r in model.data.records)
    if model.trend is None:
        residual = target
        degrees = len(target)
        trend_logdet = 0.0
    else:
        residual = tuple(value - fsum(h * b for h, b in zip(row, model.beta))
                         for value, row in zip(target, model.design))
        degrees = len(target) - len(model.beta)
        trend_logdet = (fsum(log(row[i]) for i, row in enumerate(model.trend_factor))
                        - fsum(log(row[i]) for i, row in enumerate(model.design_factor)))
    projected = lower_solve(model.factor, residual)
    normalization = degrees * (0.5 * log(2 * pi) + log(model.scaling.scale))
    return (-0.5 * fsum(x * x for x in projected)
            - fsum(log(row[i]) for i, row in enumerate(model.factor))
            - trend_logdet - normalization)

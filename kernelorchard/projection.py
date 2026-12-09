from math import fsum

from .covariance import cross_covariance
from .point import point
from .triangular import lower_solve


def projection(model, location):
    """Project a query onto the fit.

    Returns (location, scaled mean, whitened cross-covariance, trend basis).
    The trend basis is R^-T times the trend increment h* - H^T C^-1 k*, so its
    squared norm is the extra variance from the unknown background; it is None
    when the fit carries no trend.
    """
    location = point(location)
    if len(location) != model.data.dimension:
        raise ValueError('query dimension mismatch')
    cross = cross_covariance(model.data, model.kernel, location)
    mean = fsum(a * b for a, b in zip(cross, model.alpha))
    trend_basis = None
    if model.trend is not None:
        row = model.trend.row(location)
        mean += fsum(b * h for b, h in zip(model.beta, row))
        increment = tuple(h - fsum(g * c for g, c in zip(column, cross))
                          for h, column in zip(row, zip(*model.design_projection)))
        trend_basis = lower_solve(model.trend_factor, increment)
    return location, mean, lower_solve(model.factor, cross), trend_basis

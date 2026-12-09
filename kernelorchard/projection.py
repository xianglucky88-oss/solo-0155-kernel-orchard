from math import fsum

from .covariance import cross_covariance
from .point import point
from .triangular import lower_solve


def projection(model, location):
    location = point(location)
    if len(location) != model.data.dimension:
        raise ValueError('query dimension mismatch')

    if model.grouped is not None:
        cross = model.grouped.site_cross_covariance(model.kernel, location)
        mean = fsum(a * b for a, b in zip(cross, model.alpha, strict=True))
        basis = lower_solve(model.factor, cross)
        return location, mean, basis

    cross = cross_covariance(model.data, model.kernel, location)
    mean = fsum(a * b for a, b in zip(cross, model.alpha))
    basis = lower_solve(model.factor, cross)
    return location, mean, basis

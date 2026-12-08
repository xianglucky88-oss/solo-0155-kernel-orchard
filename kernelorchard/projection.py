from math import fsum

from .covariance import cross_covariance
from .point import point
from .triangular import lower_solve


def projection(model, location):
    location = point(location)
    if len(location) != model.data.dimension:
        raise ValueError('query dimension mismatch')
    cross = cross_covariance(model.data, model.kernel, location)
    mean = fsum(a * b for a, b in zip(cross, model.alpha))
    return location, mean, lower_solve(model.factor, cross)

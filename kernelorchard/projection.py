from math import fsum

from . import extended
from .covariance import cross_covariance
from .point import point
from .triangular import lower_solve


def projection(model, location):
    location = point(location)
    if len(location) != model.data.dimension:
        raise ValueError('query dimension mismatch')
    if getattr(model, 'extended_precision', False):
        cross = extended.extended_cross_covariance(model.data, model.kernel, location)
        basis = extended.lower_solve(model.factor, cross)
        mean = extended.dd_value(
            extended.dd_sum(extended.dd_multiply(entry, coefficient)
                            for entry, coefficient in zip(cross, model.alpha_extended)))
        return location, mean, basis
    cross = cross_covariance(model.data, model.kernel, location)
    mean = fsum(a * b for a, b in zip(cross, model.alpha))
    return location, mean, lower_solve(model.factor, cross)

from math import fsum

from . import extended
from .projection import projection
from .variance import variance_of


def joint_prediction(model, locations):
    projected = [projection(model, location) for location in locations]
    means = tuple(model.scaling.decode(item[1]) for item in projected)
    first_basis = projected[0][2] if projected else ()
    use_extended = bool(first_basis) and isinstance(first_basis[0], tuple)
    matrix = [[0.0] * len(projected) for _ in projected]
    for i, (a, _, left) in enumerate(projected):
        for j, (b, _, right) in enumerate(projected[:i + 1]):
            if i == j:
                covariance = variance_of(model.kernel.variance, left)
            elif use_extended:
                covariance = extended.dd_value(
                    extended.joint_covariance(model.kernel, a, b, left, right))
            else:
                covariance = model.kernel(a, b) - fsum(x * y for x, y in zip(left, right))
            matrix[i][j] = matrix[j][i] = model.scaling.variance(covariance)
    return means, tuple(map(tuple, matrix))

from math import fsum
from .projection import projection
from .variance import variance_of


def joint_prediction(model, locations):
    projected = [projection(model, location) for location in locations]
    means = tuple(model.scaling.decode(item[1]) for item in projected)
    matrix = [[0.0] * len(projected) for _ in projected]
    for i, (a, _, left, left_trend) in enumerate(projected):
        for j, (b, _, right, right_trend) in enumerate(projected[:i + 1]):
            covariance = variance_of(model.kernel.variance, left) if i == j else (
                model.kernel(a, b) - fsum(x * y for x, y in zip(left, right)))
            if left_trend is not None:
                covariance += fsum(x * y for x, y in zip(left_trend, right_trend))
            matrix[i][j] = matrix[j][i] = model.scaling.variance(covariance)
    return means, tuple(map(tuple, matrix))

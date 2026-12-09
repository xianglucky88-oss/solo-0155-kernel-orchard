from math import fsum

from . import extended
from .triangular import lower_solve


def precision_diagonal(factor):
    """Diagonal of the inverse covariance matrix in one sweep per column."""
    if factor and isinstance(factor[0][0], tuple):
        return tuple(extended.dd_value(entry)
                     for entry in extended.precision_diagonal(factor))
    size = len(factor)
    return tuple(fsum(x * x for x in lower_solve(
        factor, tuple(float(i == j) for j in range(size))))
        for i in range(size))

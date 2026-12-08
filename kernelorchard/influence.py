from math import fsum
from .triangular import lower_solve


def precision_diagonal(factor):
    n = len(factor)
    return tuple(fsum(x * x for x in lower_solve(factor, tuple(float(i == j) for j in range(n))))
                 for i in range(n))

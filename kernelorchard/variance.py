from math import fsum


def variance_of(prior, basis):
    residual = prior - fsum(value * value for value in basis)
    if residual < -1e-9 * prior:
        raise ArithmeticError('posterior variance became materially negative')
    return max(0.0, residual)

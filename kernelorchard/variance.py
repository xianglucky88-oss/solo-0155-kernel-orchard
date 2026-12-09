from math import fsum

from . import extended


def variance_of(prior, basis):
    """Posterior latent variance from the solved triangular basis.

    Extended-precision bases are double-double tuples; their squared norm is
    accumulated without cancellation so that a still-positive residual is not
    rounded to zero.  Plain float bases keep the original compensated path.
    """
    if basis and isinstance(basis[0], tuple):
        residual = extended.dd_sub((float(prior), 0.0),
                                   extended.dd_sum(extended.dd_multiply(value, value)
                                                   for value in basis))
        value = extended.dd_value(residual)
        if value < 0.0:
            # Only rounding noise may surface here for a truly saturated point.
            if value < -1e-12 * prior:
                raise ArithmeticError('posterior variance became materially negative')
            return 0.0
        return value

    residual = prior - fsum(value * value for value in basis)
    if residual < -1e-9 * prior:
        raise ArithmeticError('posterior variance became materially negative')
    return max(0.0, residual)

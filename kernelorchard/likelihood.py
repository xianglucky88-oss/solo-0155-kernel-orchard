from math import fsum, log, pi

from . import extended
from .triangular import lower_solve


def log_likelihood(model):
    """Evaluate the fit in the original measurement units."""
    target = tuple(model.scaling.encode(r.value) for r in model.data.records)
    if getattr(model, 'extended_precision', False):
        rhs = tuple((value, 0.0) for value in target)
        projected_dd = extended.lower_solve(model.factor, rhs)
        projected = tuple(extended.dd_value(value) for value in projected_dd)
        determinant = fsum(
            log(extended.dd_value(model.factor[i][i]))
            for i in range(len(target)))
    else:
        projected = lower_solve(model.factor, target)
        determinant = fsum(log(row[i]) for i, row in enumerate(model.factor))
    normalization = len(target) * (0.5 * log(2 * pi) + log(model.scaling.scale))
    return (-0.5 * fsum(x * x for x in projected) - determinant - normalization)

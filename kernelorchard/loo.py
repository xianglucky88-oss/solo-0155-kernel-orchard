from math import fsum

from .influence import precision_diagonal
from .prediction import Prediction
from .triangular import lower_solve

_LEVERAGE_LIMIT = 1 - 1e-10


def leave_one_out(model):
    """Observation predictions with fit scaling, kernel, and trend held fixed.

    The whole report costs the same order as one fit. With a background trend
    an entry is None when the remaining readings cannot determine the trend,
    so the held-out reading is left undetermined.
    """
    scaling = model.scaling
    if model.trend is None:
        return tuple(Prediction(record.value - alpha / precision * scaling.scale,
                                scaling.variance(1 / precision))
                     for record, alpha, precision in zip(
                         model.data.records, model.alpha, precision_diagonal(model.factor)))
    estimates = []
    for record, alpha, precision, row, projected in zip(
            model.data.records, model.alpha, precision_diagonal(model.factor),
            model.design, model.design_projection):
        leverage = fsum(x * x for x in lower_solve(model.design_factor, row))
        if leverage >= _LEVERAGE_LIMIT:
            estimates.append(None)
            continue
        precision -= fsum(x * x for x in lower_solve(model.trend_factor, projected))
        if precision <= 0:
            raise ArithmeticError('leave-one-out precision became nonpositive')
        estimates.append(Prediction(record.value - alpha / precision * scaling.scale,
                                    scaling.variance(1 / precision)))
    return tuple(estimates)

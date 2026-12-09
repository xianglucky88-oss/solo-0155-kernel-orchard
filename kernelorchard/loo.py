from .influence import precision_diagonal
from .prediction import Prediction


def leave_one_out(model):
    """Observation predictions with fit scaling and kernel held fixed."""
    if model.grouped is not None:
        return tuple(
            Prediction(*model.grouped.loo_prediction(
                record, index, model.scaling
            ))
            for index, record in enumerate(model.data.records)
        )

    estimates = []
    for record, alpha, precision in zip(model.data.records, model.alpha, precision_diagonal(model.factor)):
        estimates.append(Prediction(record.value - alpha / precision * model.scaling.scale,
                                    model.scaling.variance(1 / precision)))
    return tuple(estimates)

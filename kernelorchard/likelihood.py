from math import fsum, log, pi
from .triangular import lower_solve


def log_likelihood(model):
    """Evaluate the fit in the original measurement units."""
    from .survey import SurveyPosterior, survey_log_likelihood

    if isinstance(model, SurveyPosterior):
        return survey_log_likelihood(model)
    target = tuple(model.scaling.encode(r.value) for r in model.data.records)
    projected = lower_solve(model.factor, target)
    normalization = len(target) * (0.5 * log(2 * pi) + log(model.scaling.scale))
    return (-0.5 * fsum(x * x for x in projected)
            - fsum(log(row[i]) for i, row in enumerate(model.factor)) - normalization)

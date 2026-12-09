from dataclasses import dataclass
from .cholesky import NotPositiveDefinite
from .fit import fit
from .likelihood import log_likelihood


@dataclass(frozen=True, slots=True)
class Calibration:
    model: object
    scores: tuple[float | None, ...]
    winner: int


def calibrate(data, kernels, *, normalize=False, max_jitter=1e-5, trend=None):
    models, scores = [], []
    for kernel in kernels:
        try:
            model = fit(data, kernel, normalize=normalize, max_jitter=max_jitter, trend=trend)
        except NotPositiveDefinite:
            models.append(None)
            scores.append(None)
        else:
            models.append(model)
            scores.append(log_likelihood(model))
    valid = [i for i, score in enumerate(scores) if score is not None]
    if not valid:
        raise ValueError('no candidate kernel admits a fit')
    winner = max(valid, key=lambda i: scores[i])
    return Calibration(models[winner], tuple(scores), winner)

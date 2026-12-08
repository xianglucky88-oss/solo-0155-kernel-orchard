from dataclasses import dataclass
from math import sqrt
from .confidence import confidence_interval
from .prediction import predict


@dataclass(frozen=True, slots=True)
class Contrast:
    mean_delta: float
    uncertainty_ratio: float | None
    intervals_intersect: bool


def contrast(left, right, location):
    a, b = predict(left, location), predict(right, location)
    la, ha = confidence_interval(left, location)
    lb, hb = confidence_interval(right, location)
    return Contrast(b.mean - a.mean, sqrt(b.variance / a.variance) if a.variance else None,
                    max(la, lb) <= min(ha, hb))

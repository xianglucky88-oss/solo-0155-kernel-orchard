from dataclasses import dataclass
from math import exp, isfinite, sqrt

from .point import scaled_distance


@dataclass(frozen=True, slots=True)
class Kernel:
    scales: tuple[float, ...]
    variance: float = 1.0
    family: str = 'matern32'

    def __post_init__(self):
        scales = tuple(map(float, self.scales))
        variance = float(self.variance)
        if (not scales or not all(isfinite(s) and s > 0 for s in scales)
                or not isfinite(variance) or variance <= 0
                or self.family not in ('rbf', 'matern32', 'matern52')):
            raise ValueError('invalid positive kernel parameters')
        object.__setattr__(self, 'scales', scales)
        object.__setattr__(self, 'variance', variance)

    def __call__(self, left, right):
        r = scaled_distance(left, right, self.scales)
        if r > 1000:
            return 0.0
        if self.family == 'rbf':
            return self.variance * exp(-0.5 * r * r)
        if self.family == 'matern32':
            t = sqrt(3) * r
            return self.variance * ((1 + t) * exp(-t))
        t = sqrt(5) * r
        return self.variance * ((1 + t + t * t / 3) * exp(-t))

from dataclasses import dataclass
from math import isfinite
from statistics import fmean, pstdev


@dataclass(frozen=True, slots=True)
class Scaling:
    center: float
    scale: float

    def __post_init__(self):
        if not isfinite(self.center) or not isfinite(self.scale) or self.scale <= 0:
            raise ValueError('invalid output scaling')

    @classmethod
    def from_values(cls, values, enabled):
        values = tuple(values)
        if not enabled or not values:
            return cls(0.0, 1.0)
        return cls(fmean(values), pstdev(values) or 1.0)

    def encode(self, value):
        return (value - self.center) / self.scale

    def decode(self, value):
        return self.center + value * self.scale

    def noise(self, variance):
        return variance / self.scale / self.scale

    def variance(self, normalized):
        return normalized * self.scale * self.scale

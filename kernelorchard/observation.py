from dataclasses import dataclass
from math import isfinite

from .point import point


@dataclass(frozen=True, slots=True)
class Observation:
    location: tuple[float, ...]
    value: float
    noise: float = 0.01

    def __post_init__(self):
        object.__setattr__(self, 'location', point(self.location))
        if not isfinite(self.value) or not isfinite(self.noise) or self.noise < 0:
            raise ValueError('measurement and noise variance must be finite, noise nonnegative')

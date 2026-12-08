from dataclasses import dataclass
from math import isfinite
from .point import point


@dataclass(frozen=True, slots=True)
class Candidate:
    key: str
    location: tuple[float, ...]
    cost: int
    noise: float = 0.01

    def __post_init__(self):
        if (not isinstance(self.key, str) or not self.key or type(self.cost) is not int or self.cost < 1
                or not isfinite(self.noise) or self.noise < 0):
            raise ValueError('candidate requires an ID, positive integer cost and valid noise variance')
        object.__setattr__(self, 'location', point(self.location))

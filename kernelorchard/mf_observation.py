from dataclasses import dataclass
from math import isfinite

from .point import point

COARSE = 'coarse'
FINE = 'fine'
FIDELITIES = (COARSE, FINE)


@dataclass(frozen=True, slots=True)
class MultiFidelityObservation:
    location: tuple[float, ...]
    value: float
    noise: float
    fidelity: str

    def __post_init__(self):
        object.__setattr__(self, 'location', point(self.location))
        if not isfinite(self.value):
            raise ValueError('measurement value must be finite')
        if not isfinite(self.noise) or self.noise <= 0:
            raise ValueError('measurement noise variance must be finite and positive')
        if self.fidelity not in FIDELITIES:
            raise ValueError('fidelity must be coarse or fine')

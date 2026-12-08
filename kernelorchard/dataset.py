from dataclasses import dataclass
from .observation import Observation


@dataclass(frozen=True, slots=True)
class Dataset:
    dimension: int
    records: tuple[Observation, ...] = ()

    def __post_init__(self):
        if type(self.dimension) is not int or self.dimension < 1:
            raise ValueError('dataset dimension must be positive')
        records = tuple(self.records)
        if any(not isinstance(r, Observation) or len(r.location) != self.dimension for r in records):
            raise ValueError('observation dimension mismatch')
        object.__setattr__(self, 'records', records)

    def extend(self, *records):
        return Dataset(self.dimension, self.records + records)

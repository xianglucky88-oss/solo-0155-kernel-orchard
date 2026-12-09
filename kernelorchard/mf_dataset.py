from dataclasses import dataclass

from .mf_observation import FIDELITIES, MultiFidelityObservation


@dataclass(frozen=True, slots=True)
class MultiFidelityDataset:
    dimension: int
    records: tuple[MultiFidelityObservation, ...] = ()

    def __post_init__(self):
        if type(self.dimension) is not int or self.dimension < 1:
            raise ValueError('dataset dimension must be positive')
        records = tuple(self.records)
        if any(not isinstance(r, MultiFidelityObservation)
               or len(r.location) != self.dimension
               or r.fidelity not in FIDELITIES for r in records):
            raise ValueError('observation dimension or fidelity mismatch')
        object.__setattr__(self, 'records', records)

    def extend(self, *records):
        return MultiFidelityDataset(self.dimension, self.records + records)

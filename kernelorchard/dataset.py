from dataclasses import dataclass

from .observation import Observation
from .receipts import Receipt


@dataclass(frozen=True, slots=True, init=False)
class Dataset:
    dimension: int
    records: tuple[Observation | Receipt, ...]

    def __init__(
        self,
        dimension: int,
        records=(),
        receipts=(),
        *,
        points=(),
        line_receipts=(),
        **extra,
    ):
        if extra:
            raise TypeError(f"unexpected Dataset arguments: {tuple(extra)}")
        if type(dimension) is not int or dimension < 1:
            raise ValueError('dataset dimension must be positive')

        all_records = tuple(records) + tuple(receipts) + tuple(points) + tuple(line_receipts)
        for record in all_records:
            if isinstance(record, Observation):
                locations = (record.location,)
            elif isinstance(record, Receipt):
                locations = tuple(location for location, _ in record.terms)
            else:
                raise ValueError('dataset records must be Observation or Receipt')
            if any(len(location) != dimension for location in locations):
                raise ValueError('observation dimension mismatch')

        object.__setattr__(self, 'dimension', dimension)
        object.__setattr__(self, 'records', all_records)

    def extend(self, *records):
        return Dataset(self.dimension, self.records + records)


# A Dataset may now contain both ordinary point measurements and receipts.
JointDataset = Dataset

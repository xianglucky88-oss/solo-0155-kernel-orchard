"""Centralized batches containing ordinary points and line receipts."""

from dataclasses import dataclass
from typing import Any

from .observation import Observation
from .point import point
from .receipts import Receipt
from .weighted import is_coordinate, _number


@dataclass(frozen=True, slots=True)
class StationArchive:
    """A station archive containing records that belong to one batch."""

    name: str
    records: tuple[Any, ...] = ()

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("station archive requires a nonempty name")
        object.__setattr__(self, "records", tuple(self.records))


def coerce_record(record):
    """Convert a small raw measurement representation to an API record."""
    if isinstance(record, (Observation, Receipt)):
        return record
    if isinstance(record, StationArchive):
        raise ValueError("pass station archives through SurveyBatch(stations=...)")
    if isinstance(record, dict):
        data = dict(record)
        if "terms" in data or ("weights" in data and ("locations" in data or "positions" in data)):
            return Receipt(**data)
        if "location" in data and "value" in data:
            location = point(data.pop("location"))
            value = float(data.pop("value"))
            noise = float(data.pop("noise", 0.01))
            weight = float(data.pop("weight", 1.0))
            key = data.pop("key", None)
            if data:
                raise TypeError(f"unsupported raw measurement fields: {tuple(data)}")
            if weight != 1.0:
                return Receipt(terms=[(location, weight)], value=value, noise=noise, key=key)
            return Observation(location, value, noise)
        return Receipt(**data)
    if isinstance(record, (tuple, list)) and record:
        # (location, value) or (location, value, noise) is an ordinary point.
        if is_coordinate(record[0]) and _number(record[1]):
            location = point(record[0])
            value = float(record[1])
            noise = float(record[2]) if len(record) > 2 else 0.01
            return Observation(location, value, noise)
        # Otherwise let Receipt parse (terms, value[, noise]).
        return Receipt(*record)
    raise TypeError(f"unsupported batch record: {type(record).__name__}")


def _station_records(stations):
    if stations is None:
        return ()
    if isinstance(stations, dict):
        for records in stations.values():
            yield from tuple(records)
        return
    for station in stations:
        if isinstance(station, StationArchive):
            yield from station.records
        elif isinstance(station, dict) and "records" in station:
            yield from tuple(station["records"])
        elif isinstance(station, tuple) and len(station) == 2 and isinstance(station[1], (tuple, list)):
            yield from station[1]
        else:
            yield station


@dataclass(frozen=True, slots=True, init=False)
class SurveyBatch:
    """Whole-batch survey data.

    Records may be :class:`Observation` point measurements and/or
    :class:`Receipt` line receipts.  Station partitioning is only an input
    grouping; all records are validated and fitted together.
    """

    dimension: int
    records: tuple[Any, ...]
    points: tuple[Observation, ...]
    receipts: tuple[Receipt, ...]

    def __init__(
        self,
        dimension=None,
        records=(),
        receipts=(),
        *,
        points=(),
        point_observations=(),
        line_receipts=(),
        stations=None,
        **extra,
    ):
        if extra:
            raise TypeError(f"unexpected SurveyBatch arguments: {tuple(extra)}")

        points = tuple(points) + tuple(point_observations)
        receipts = tuple(receipts) + tuple(line_receipts)

        groups = []
        if type(dimension) is int:
            batch_dimension = dimension
            groups.append(tuple(records))
            groups.append(tuple(receipts))
        else:
            # SurveyBatch(points_or_records, receipts_or_more_records) and
            # SurveyBatch(first_group, second_group) forms.
            batch_dimension = None
            groups.append(tuple(dimension) if dimension is not None else ())
            groups.append(tuple(records))
            groups.append(tuple(receipts))

        groups.append(tuple(points))
        groups.append(tuple(_station_records(stations)))

        raw_records = []
        for group in groups:
            for record in group:
                raw_records.append(coerce_record(record))

        if batch_dimension is None:
            if not raw_records:
                raise ValueError("SurveyBatch requires a positive dimension for an empty batch")
            first_terms = record_terms(raw_records[0])
            batch_dimension = len(first_terms[0][0])

        if type(batch_dimension) is not int or batch_dimension < 1:
            raise ValueError("batch dimension must be a positive integer")

        for record in raw_records:
            for location, _weight in record_terms(record):
                if len(location) != batch_dimension:
                    raise ValueError("measurement and batch dimensions differ")

        point_records = tuple(record for record in raw_records if isinstance(record, Observation))
        receipt_records = tuple(record for record in raw_records if isinstance(record, Receipt))

        object.__setattr__(self, "dimension", batch_dimension)
        object.__setattr__(self, "records", tuple(raw_records))
        object.__setattr__(self, "points", point_records)
        object.__setattr__(self, "receipts", receipt_records)

    def extend(self, *records):
        return SurveyBatch(self.dimension, self.records + records)

    @classmethod
    def from_stations(cls, dimension, stations):
        return cls(dimension, stations=stations)

    def __len__(self):
        return len(self.records)


def record_terms(record):
    """Return ``((location, weight), ...)`` for any supported measurement."""
    if isinstance(record, Observation):
        return ((record.location, 1.0),)
    if isinstance(record, Receipt):
        return record.terms
    if hasattr(record, "terms"):
        return record.terms
    raise TypeError(f"unsupported measurement record: {type(record).__name__}")


# Descriptive aliases for callers using joint-data/batch terminology.
JointDataset = SurveyBatch
JointBatch = SurveyBatch
JointData = SurveyBatch
Survey = SurveyBatch
SurveyData = SurveyBatch
Batch = SurveyBatch
ReceiptBatch = SurveyBatch
LineBatch = SurveyBatch

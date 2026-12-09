"""Station-local readings and candidate global placements.

A station keeps its raw measurements.  A candidate placement is a hypothesis for
the station's position in the unified map; every reading belonging to that
station uses the same selected placement.
"""

from dataclasses import dataclass
from math import isfinite
from typing import Any, Sequence

from .observation import Observation
from .point import point


@dataclass(frozen=True, slots=True)
class Placement:
    """One possible map coordinate for a station."""

    key: str
    location: tuple[float, ...]
    prior: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError('placement key must be a non-empty string')
        object.__setattr__(self, 'location', point(self.location))
        if not isfinite(self.prior) or self.prior < 0:
            raise ValueError('placement prior must be a finite nonnegative weight')


@dataclass(frozen=True, slots=True)
class StationReading:
    """A raw station measurement.

    The reading has no global coordinate: its coordinate is supplied by the
    station's selected :class:`Placement`.
    """

    value: float
    noise: float = 0.01
    key: str | None = None

    def __post_init__(self) -> None:
        value = float(self.value)
        noise = float(self.noise)
        if not isfinite(value) or not isfinite(noise) or noise < 0:
            raise ValueError('station measurement and noise variance must be finite, noise nonnegative')
        if self.key is not None and (not isinstance(self.key, str) or not self.key):
            raise ValueError('reading key must be a non-empty string when supplied')
        object.__setattr__(self, 'value', value)
        object.__setattr__(self, 'noise', noise)


@dataclass(frozen=True, slots=True, init=False)
class Station:
    """A measurement station with a shared discrete placement hypothesis."""

    station_id: str
    readings: tuple[StationReading, ...]
    placements: tuple[Placement, ...]

    def __init__(
        self,
        station_id: str | None = None,
        readings: Sequence[Any] | None = None,
        placements: Sequence[Any] | None = None,
        *,
        id: str | None = None,
        name: str | None = None,
        observations: Sequence[Any] | None = None,
        measurements: Sequence[Any] | None = None,
        candidates: Sequence[Any] | None = None,
    ) -> None:
        resolved_id = station_id if station_id is not None else (id if id is not None else name)
        if resolved_id is None:
            resolved_id = 'station'
        resolved_readings = readings if readings is not None else (
            observations if observations is not None else measurements
        )
        resolved_placements = placements if placements is not None else candidates
        if resolved_readings is None or resolved_placements is None:
            raise TypeError(
                'Station requires readings/observations/measurements and placements/candidates'
            )
        object.__setattr__(self, 'station_id', str(resolved_id))
        object.__setattr__(self, 'readings', tuple(resolved_readings))
        object.__setattr__(self, 'placements', tuple(resolved_placements))
        self.__post_init__()

    def __post_init__(self) -> None:
        if not isinstance(self.station_id, str) or not self.station_id:
            raise ValueError('station id must be a non-empty string')
        readings = tuple(coerce_reading(item) for item in self.readings)
        placements = tuple(coerce_placement(item) for item in self.placements)
        if not readings:
            raise ValueError(f'station {self.station_id!r} requires at least one reading')
        if not placements:
            raise ValueError(f'station {self.station_id!r} requires at least one placement candidate')
        if len({p.key for p in placements}) != len(placements):
            raise ValueError(f'station {self.station_id!r} has duplicate placement keys')
        dimensions = {len(p.location) for p in placements}
        if len(dimensions) != 1:
            raise ValueError(f'station {self.station_id!r} placement dimensions must agree')
        object.__setattr__(self, 'readings', readings)
        object.__setattr__(self, 'placements', placements)

    @property
    def dimension(self) -> int:
        return len(self.placements[0].location)

    @property
    def name(self) -> str:
        return self.station_id


def coerce_reading(value: Any) -> StationReading:
    """Accept :class:`StationReading`, :class:`Observation`, tuples and dicts."""
    if isinstance(value, StationReading):
        return value
    if isinstance(value, Observation):
        return StationReading(value.value, value.noise)
    if isinstance(value, dict):
        reading_value = value.get('value', value.get('y', value.get('measurement')))
        if reading_value is None:
            raise ValueError('reading dictionary requires value/y/measurement')
        noise = value.get('noise', value.get('variance', 0.01))
        key = value.get('key') or value.get('id')
        return StationReading(reading_value, noise, key)
    if isinstance(value, (tuple, list)):
        if not value:
            raise ValueError('reading tuple requires a value')
        if len(value) == 1:
            return StationReading(value[0])
        if len(value) == 2:
            return StationReading(value[0], value[1])
        if len(value) == 3 and isinstance(value[2], str):
            return StationReading(value[0], value[1], value[2])
        raise ValueError('reading tuple must be (value), (value, noise), or (value, noise, key)')
    raise TypeError('unsupported station reading representation')


def coerce_placement(value: Any) -> Placement:
    """Accept :class:`Placement`, tuples and common dictionary shapes."""
    if isinstance(value, Placement):
        return value
    if isinstance(value, dict):
        key = value.get('key', value.get('id', value.get('name')))
        location = value.get('location', value.get('position', value.get('coordinates')))
        if key is None or location is None:
            raise ValueError('placement dictionary requires key/id/name and location/position')
        prior = value.get('prior', value.get('probability', value.get('weight', 1.0)))
        return Placement(str(key), tuple(location), prior)
    if isinstance(value, (tuple, list)):
        if len(value) == 2:
            return Placement(str(value[0]), tuple(value[1]))
        if len(value) == 3:
            return Placement(str(value[0]), tuple(value[1]), value[2])
    raise TypeError('unsupported placement representation')


def coerce_station(value: Any) -> Station:
    if isinstance(value, Station):
        return value
    if isinstance(value, dict):
        station_id = value.get('station_id', value.get('id', value.get('name', 'station')))
        readings = value.get('readings', value.get('observations', value.get('measurements')))
        placements = value.get('placements', value.get('candidates'))
        if readings is None or placements is None:
            raise ValueError('station dictionary requires readings/observations and placements/candidates')
        return Station(str(station_id), tuple(readings), tuple(placements))
    raise TypeError('unsupported station representation')


def as_stations(stations: Sequence[Any]) -> tuple[Station, ...]:
    result = tuple(coerce_station(station) for station in stations)
    if not result:
        raise ValueError('at least one station is required')
    dimensions = {station.dimension for station in result}
    if len(dimensions) != 1:
        raise ValueError('all stations must use the same unified-map dimension')
    return result


# Domain-oriented aliases.
Reading = StationReading
Measurement = StationReading
PlacementCandidate = Placement
StationRecord = Station

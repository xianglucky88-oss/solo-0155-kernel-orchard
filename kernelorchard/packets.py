"""Station-local exchange packets for candidate placements.

The packet contains only additive sufficient statistics.  In the shared
finite-dimensional GP model all readings at one station/candidate use the same
feature vector ``phi``, so their precision contribution is rank one:

.. math::

    w_{sc} = \\sum_i \\sigma_{sci}^{-2},\\quad
    q_{sc} = \\sum_i y_{sci}\\sigma_{sci}^{-2},\\quad
    r_{sc} = \\sum_i y_{sci}^2\\sigma_{sci}^{-2}.

The coordinator reconstructs ``H += w phi phi^T`` and ``g += q phi``.  It never
receives the raw reading list.
"""

import json
from dataclasses import asdict, dataclass
from math import log
from typing import Sequence

from .features import FiniteGP
from .station import Placement, Station


@dataclass(frozen=True, slots=True)
class PlacementPacket:
    station_id: str
    key: str
    prior: float
    feature: tuple[float, ...]
    precision_weight: float
    weighted_value_sum: float
    weighted_square_sum: float

    def __post_init__(self) -> None:
        object.__setattr__(self, 'feature', tuple(map(float, self.feature)))

    @property
    def feature_dimension(self) -> int:
        return len(self.feature)


@dataclass(frozen=True, slots=True)
class StationPacket:
    station_id: str
    reading_count: int
    noise_log_determinant: float
    candidates: tuple[PlacementPacket, ...]

    def __post_init__(self) -> None:
        if not self.station_id:
            raise ValueError('station packet requires a station id')
        if self.reading_count < 1 or not self.candidates:
            raise ValueError('station packet must contain readings and candidates')
        keys = [candidate.key for candidate in self.candidates]
        if len(set(keys)) != len(keys):
            raise ValueError('station packet has duplicate candidate keys')
        dimensions = {candidate.feature_dimension for candidate in self.candidates}
        if len(dimensions) != 1:
            raise ValueError('candidate features in a packet must have one dimension')

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)

    @property
    def feature_dimension(self) -> int:
        return self.candidates[0].feature_dimension


@dataclass(frozen=True, slots=True)
class ExchangeReport:
    station_count: int
    candidate_count: int
    feature_dimension: int
    feature_scalars: int
    sufficient_scalars: int
    numeric_scalars: int

    @property
    def feature_units(self) -> int:
        """O(feature_dimension * candidate_count) feature payload units."""
        return self.feature_scalars


def build_placement_packet(
    station: Station,
    placement: Placement,
    gp: FiniteGP,
) -> PlacementPacket:
    feature = gp.features(placement.location)
    precision_weight = 0.0
    weighted_value_sum = 0.0
    weighted_square_sum = 0.0
    for reading in station.readings:
        if reading.noise == 0.0:
            raise ValueError(
                'summary packets require positive observation noise; '
                'use align_stations(..., gp=Kernel(...)) or a direct finite fit for exact zero noise'
            )
        inverse_variance = 1.0 / reading.noise
        precision_weight += inverse_variance
        weighted_value_sum += reading.value * inverse_variance
        weighted_square_sum += reading.value * reading.value * inverse_variance
    return PlacementPacket(
        station_id=station.station_id,
        key=placement.key,
        prior=placement.prior,
        feature=feature,
        precision_weight=precision_weight,
        weighted_value_sum=weighted_value_sum,
        weighted_square_sum=weighted_square_sum,
    )


def build_station_packet(station: Station, gp: FiniteGP) -> StationPacket:
    noise_log_determinant = 0.0
    for reading in station.readings:
        if reading.noise == 0.0:
            raise ValueError('summary packets require positive observation noise')
        noise_log_determinant += log(reading.noise)
    candidates = tuple(build_placement_packet(station, placement, gp)
                       for placement in station.placements)
    return StationPacket(
        station_id=station.station_id,
        reading_count=len(station.readings),
        noise_log_determinant=noise_log_determinant,
        candidates=candidates,
    )


def build_station_packets(stations: Sequence[Station], gp: FiniteGP) -> tuple[StationPacket, ...]:
    return tuple(build_station_packet(station, gp) for station in stations)


def candidate_feature_matrix(
    station: Station,
    gp: FiniteGP,
) -> tuple[tuple[str, ...], tuple[tuple[float, ...], ...]]:
    """Return ``(candidate_keys, feature_matrix)`` with one row per placement.

    The returned matrix has shape ``(candidate_count, feature_dimension)``;
    together with the additive summaries this makes the exchange size
    ``O(candidate_count * feature_dimension)``.
    """
    keys = tuple(placement.key for placement in station.placements)
    matrix = tuple(gp.features(placement.location) for placement in station.placements)
    return keys, matrix


def packet_feature_matrix(packet: StationPacket) -> tuple[tuple[str, ...], tuple[tuple[float, ...], ...]]:
    keys = tuple(candidate.key for candidate in packet.candidates)
    matrix = tuple(candidate.feature for candidate in packet.candidates)
    return keys, matrix


def packet_to_dict(packet: StationPacket) -> dict:
    """Convert a packet to a JSON-friendly plain dictionary."""
    return asdict(packet)


def packet_from_dict(data: dict) -> StationPacket:
    """Rebuild a packet produced by :func:`packet_to_dict`."""
    candidates = tuple(PlacementPacket(**candidate) for candidate in data['candidates'])
    return StationPacket(
        station_id=data['station_id'],
        reading_count=data['reading_count'],
        noise_log_determinant=data['noise_log_determinant'],
        candidates=candidates,
    )


def packets_to_json(packets: Sequence[StationPacket]) -> str:
    return json.dumps([packet_to_dict(packet) for packet in packets], allow_nan=False)


def packets_from_json(payload: str) -> tuple[StationPacket, ...]:
    return tuple(packet_from_dict(data) for data in json.loads(payload))


def exchange_report(packets: Sequence[StationPacket]) -> ExchangeReport:
    packets = tuple(packets)
    if not packets:
        raise ValueError('at least one station packet is required')
    candidate_count = sum(packet.candidate_count for packet in packets)
    feature_dimension = packets[0].feature_dimension
    if any(packet.feature_dimension != feature_dimension for packet in packets):
        raise ValueError('all packets must use the same feature dimension')
    feature_scalars = sum(
        len(candidate.feature)
        for packet in packets
        for candidate in packet.candidates
    )
    # Three additive scalars per candidate (w, q, r), plus reading count and
    # log noise determinant at station level.  IDs are metadata, not numeric
    # exchange payload.
    sufficient_scalars = sum(3 * packet.candidate_count + 2 for packet in packets)
    return ExchangeReport(
        station_count=len(packets),
        candidate_count=candidate_count,
        feature_dimension=feature_dimension,
        feature_scalars=feature_scalars,
        sufficient_scalars=sufficient_scalars,
        numeric_scalars=feature_scalars + sufficient_scalars,
    )

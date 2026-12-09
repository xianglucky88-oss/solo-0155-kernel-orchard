"""Public station-alignment workflow facade.

This module is the stable, domain-named entry point for the uncertain-placement
map merging feature.  The implementation lives in :mod:`kernelorchard.alignment`,
with station records in :mod:`kernelorchard.station`, finite features in
:mod:`kernelorchard.features`, and exchange packets in
:mod:`kernelorchard.packets`.
"""

from .alignment import (
    AlignmentResult,
    JointMapPrediction,
    StationAlignment,
    align,
    align_packets,
    align_stations,
    aligned_joint_prediction,
    aligned_map_prediction,
    infer_map_placements,
    joint_map_prediction,
    station_align,
    update_station_placements,
)
from .features import (
    FiniteGP,
    KernelAnchorFeatures,
    LinearFeatures,
    alignment_anchor_gp,
    as_finite_gp,
    finite_gp_from_kernel,
)
from .packets import (
    ExchangeReport,
    PlacementPacket,
    StationPacket,
    build_station_packet,
    build_station_packets,
    candidate_feature_matrix,
    exchange_report,
    packet_feature_matrix,
    packet_from_dict,
    packet_to_dict,
    packets_from_json,
    packets_to_json,
)
from .station import (
    Measurement,
    Placement,
    PlacementCandidate,
    Reading,
    Station,
    StationReading,
    StationRecord,
    as_stations,
    coerce_station,
)

# Domain-oriented aliases.
resolve_station_placements = align_stations
update_placement_probabilities = align_stations
infer_station_placements = align_stations
predict_aligned_map = aligned_joint_prediction
mixed_joint_prediction = aligned_joint_prediction
feature_gp_from_kernel = finite_gp_from_kernel
FeatureGP = FiniteGP
FiniteSpatialGP = FiniteGP

__all__ = (
    'AlignmentResult',
    'ExchangeReport',
    'FeatureGP',
    'FiniteGP',
    'FiniteSpatialGP',
    'JointMapPrediction',
    'KernelAnchorFeatures',
    'LinearFeatures',
    'Measurement',
    'Placement',
    'PlacementCandidate',
    'PlacementPacket',
    'Reading',
    'Station',
    'StationAlignment',
    'StationPacket',
    'StationReading',
    'StationRecord',
    'align',
    'align_packets',
    'align_stations',
    'aligned_joint_prediction',
    'aligned_map_prediction',
    'alignment_anchor_gp',
    'as_finite_gp',
    'as_stations',
    'build_station_packet',
    'build_station_packets',
    'candidate_feature_matrix',
    'coerce_station',
    'exchange_report',
    'feature_gp_from_kernel',
    'finite_gp_from_kernel',
    'infer_map_placements',
    'infer_station_placements',
    'joint_map_prediction',
    'mixed_joint_prediction',
    'packet_feature_matrix',
    'packet_from_dict',
    'packet_to_dict',
    'packets_from_json',
    'packets_to_json',
    'predict_aligned_map',
    'resolve_station_placements',
    'station_align',
    'update_placement_probabilities',
    'update_station_placements',
)

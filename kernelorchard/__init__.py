"""Small Gaussian process experiments and budgeted proposal campaigns."""
from .acquisition import Acquisition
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
from .calibration import calibrate
from .campaign import Campaign
from .candidate import Candidate
from .confidence import confidence_interval
from .dataset import Dataset
from .features import (
    FiniteGP,
    KernelAnchorFeatures,
    LinearFeatures,
    alignment_anchor_gp,
    as_finite_gp,
    finite_gp_from_kernel,
)
from .fit import fit
from .joint import joint_prediction
from .kernels import Kernel
from .likelihood import log_likelihood
from .loo import leave_one_out
from .observation import Observation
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
from .prediction import Prediction, predict
from .selection import select_batch
from .sensitivity import contrast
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
from .station_alignment import (
    FeatureGP,
    FiniteSpatialGP,
    feature_gp_from_kernel,
    infer_station_placements,
    mixed_joint_prediction,
    predict_aligned_map,
    resolve_station_placements,
    update_placement_probabilities,
)

__all__ = (
    'Acquisition',
    'AlignmentResult',
    'Campaign',
    'Candidate',
    'Dataset',
    'ExchangeReport',
    'FeatureGP',
    'FiniteGP',
    'FiniteSpatialGP',
    'JointMapPrediction',
    'Kernel',
    'KernelAnchorFeatures',
    'LinearFeatures',
    'Measurement',
    'Observation',
    'Placement',
    'PlacementCandidate',
    'PlacementPacket',
    'Prediction',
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
    'calibrate',
    'coerce_station',
    'confidence_interval',
    'contrast',
    'exchange_report',
    'feature_gp_from_kernel',
    'finite_gp_from_kernel',
    'fit',
    'infer_map_placements',
    'infer_station_placements',
    'joint_map_prediction',
    'joint_prediction',
    'leave_one_out',
    'log_likelihood',
    'mixed_joint_prediction',
    'packet_feature_matrix',
    'packet_from_dict',
    'packet_to_dict',
    'packets_from_json',
    'packets_to_json',
    'predict',
    'predict_aligned_map',
    'resolve_station_placements',
    'select_batch',
    'station_align',
    'update_placement_probabilities',
    'update_station_placements',
)

# Compatibility aliases for the finite-dimensional GP naming used in the
# station-alignment workflow.
FiniteSpatialGP = FiniteGP

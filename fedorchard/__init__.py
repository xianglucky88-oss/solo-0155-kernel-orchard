"""Federated Matern 3/2 calibration over split monitoring segments.

Each collection endpoint keeps its own readings. Endpoints and the
coordinator exchange only fixed-size two-dimensional state messages, so the
communication volume is independent of how many readings any single segment
holds. Ranking, posterior queries and leave-one-out reports reproduce the
centralized full-period Gaussian process exactly, and therefore stay
invariant when the monitoring period is re-partitioned.
"""
from .dense import DenseGP
from .federation import (CalibrationResult, Candidate, CandidateScore,
                         FederatedGP)
from .messages import GaussianMessage, InformationMessage
from .sde import Matern32
from .segment import Reading, Segment, zero_information

__all__ = (
    'CalibrationResult',
    'Candidate',
    'CandidateScore',
    'DenseGP',
    'FederatedGP',
    'GaussianMessage',
    'InformationMessage',
    'Matern32',
    'Reading',
    'Segment',
    'zero_information',
)

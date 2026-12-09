"""Small Gaussian process experiments and budgeted proposal campaigns."""
from .acquisition import Acquisition
from .calibration import calibrate
from .campaign import Campaign
from .candidate import Candidate
from .confidence import confidence_interval
from .dataset import Dataset
from .finite_basis import FiniteKernel
from .fit import fit
from .joint import joint_prediction
from .kernels import Kernel
from .likelihood import log_likelihood
from .loo import leave_one_out
from .mf_calibration import FederatedCalibration, calibrate_multifidelity, federated_calibrate
from .mf_dataset import MultiFidelityDataset
from .mf_kernels import MultiFidelityKernel
from .mf_local import StationSummary, local_statistics
from .mf_observation import COARSE, FINE, MultiFidelityObservation
from .mf_predict import (MultiFidelityFit, coarse_predict, fine_joint,
                         fine_predict, fit_multifidelity)
from .mf_station import Aggregate, Station, aggregate, pooled_summary
from .observation import Observation
from .prediction import predict
from .selection import select_batch
from .sensitivity import contrast

__all__ = [
    'Acquisition', 'Aggregate', 'COARSE', 'Campaign', 'Candidate', 'Dataset',
    'FederatedCalibration', 'FiniteKernel', 'FINE', 'Kernel',
    'MultiFidelityDataset', 'MultiFidelityFit', 'MultiFidelityKernel',
    'MultiFidelityObservation', 'Observation', 'Station', 'StationSummary',
    'aggregate', 'calibrate', 'calibrate_multifidelity', 'coarse_predict',
    'confidence_interval', 'contrast', 'federated_calibrate', 'fine_joint',
    'fine_predict', 'fit', 'fit_multifidelity', 'joint_prediction',
    'leave_one_out', 'local_statistics', 'log_likelihood', 'pooled_summary',
    'predict', 'select_batch',
]

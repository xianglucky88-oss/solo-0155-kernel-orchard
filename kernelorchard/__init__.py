"""Small Gaussian process experiments and budgeted proposal campaigns."""
from .acquisition import Acquisition
from .calibration import calibrate
from .campaign import Campaign
from .candidate import Candidate
from .confidence import confidence_interval
from .dataset import Dataset
from .fit import fit
from .joint import joint_prediction
from .kernels import Kernel
from .likelihood import log_likelihood
from .loo import leave_one_out
from .observation import Observation
from .federation import PreferenceStore
from .prediction import predict
from .preference_fit import PreferencePosterior, fit_federated, fit_preferences
from .preference_query import (WinProbability, joint_preference,
                               query_pairs, win_probability)
from .preferences import Preference
from .selection import select_batch
from .sensitivity import contrast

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
from .prediction import predict
from .selection import select_batch
from .sensitivity import contrast
from .trend import Trend

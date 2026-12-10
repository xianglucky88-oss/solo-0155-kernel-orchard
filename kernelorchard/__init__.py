"""Small Gaussian process experiments and budgeted proposal campaigns."""
from .acquisition import Acquisition
from .batch import JointBatch, JointDataset, StationArchive, SurveyBatch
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
from .prediction import Prediction, predict
from .receipts import (
    LineObservation,
    LineReceipt,
    SurveyLineReceipt,
    SurveyReceipt,
    Receipt,
    WeightedObservation,
    WeightedReceipt,
)
from .selection import select_batch
from .sensitivity import contrast
from .survey import (
    JointPosterior,
    calibrate_joint_batch,
    calibrate_receipts,
    calibrate_line_receipts,
    calibrate_survey,
    compare_receipt_kernels,
    fit_joint_batch,
    fit_line_receipts,
    fit_line_model,
    fit_receipts,
    fit_receipt_model,
    fit_survey,
    joint_posterior,
    joint_responses,
    log_receipt_likelihood,
    predict_combination,
    predict_joint,
    predict_mixed,
    predict_weighted,
    select_joint_kernel,
    select_receipt_kernel,
    survey_log_likelihood,
)
from .weighted import WeightedCombination, WeightedTerm


def __getattr__(name):
    """Lazy compatibility lookup for module-specific receipt terminology."""
    import importlib

    for module_name in ("receipts", "weighted", "batch", "survey", "linear_gp"):
        module = importlib.import_module(f".{module_name}", __name__)
        if hasattr(module, name):
            return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

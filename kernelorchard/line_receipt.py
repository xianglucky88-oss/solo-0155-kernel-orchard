"""Convenience facade for survey-line receipt GP workflows.

The canonical implementation lives in :mod:`kernelorchard.receipts`,
:mod:`kernelorchard.batch`, :mod:`kernelorchard.weighted`, and
:mod:`kernelorchard.survey`.  This module exposes the complete receipt workflow
under the domain-specific ``line_receipt`` import path.
"""

from .batch import JointBatch, JointDataset, SurveyBatch, StationArchive
from .receipts import (
    LineObservation,
    LineReceipt,
    Receipt,
    SurveyLineReceipt,
    SurveyReceipt,
    WeightedObservation,
    WeightedReceipt,
    checked_measurements,
)
from .survey import (
    JointPosterior,
    SurveyPosterior,
    calibrate_joint_batch,
    calibrate_line_receipts,
    calibrate_receipts,
    calibrate_survey,
    compare_receipt_kernels,
    fit_joint_batch,
    fit_line_model,
    fit_line_receipts,
    fit_receipt_model,
    fit_receipts,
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
from .weighted import WeightedCombination, WeightedTerm, parse_terms, coerce_terms

__all__ = [
    "Receipt", "LineReceipt", "SurveyReceipt", "WeightedReceipt",
    "WeightedObservation", "LineObservation", "SurveyLineReceipt",
    "WeightedCombination", "WeightedTerm", "parse_terms", "coerce_terms",
    "SurveyBatch", "JointDataset", "JointBatch", "StationArchive",
    "SurveyPosterior", "JointPosterior",
    "fit_survey", "fit_receipts", "fit_line_receipts", "fit_receipt_model",
    "fit_line_model", "fit_joint_batch",
    "calibrate_survey", "calibrate_receipts", "calibrate_line_receipts",
    "calibrate_joint_batch", "compare_receipt_kernels",
    "select_receipt_kernel", "select_joint_kernel",
    "survey_log_likelihood", "log_receipt_likelihood",
    "joint_posterior", "joint_responses", "predict_joint", "predict_mixed",
    "predict_weighted", "predict_combination", "checked_measurements",
]


def __getattr__(name):
    """Resolve additional terminology aliases from the implementation modules."""
    from . import batch, linear_gp, receipts, survey, weighted

    for module in (receipts, weighted, batch, survey, linear_gp):
        if hasattr(module, name):
            return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

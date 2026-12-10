"""Centralized Gaussian-process fitting and model selection for survey batches."""

from dataclasses import dataclass
from math import fsum, log, pi

from .batch import SurveyBatch
from .jitter import stabilized_factor
from .linear_gp import observation_matrix, posterior_queries, predict_functional
from .scaling import Scaling
from .triangular import lower_solve, transpose_solve


@dataclass(frozen=True, slots=True)
class SurveyPosterior:
    """Fitted GP over a joint batch of point and weighted receipt observations."""

    batch: SurveyBatch
    kernel: object
    scaling: Scaling
    factor: tuple
    alpha: tuple
    jitter: float
    max_jitter: float
    normalize: bool

    @property
    def data(self):
        """Compatibility alias for code expecting ``model.data``."""
        return self.batch


JointPosterior = SurveyPosterior
SurveyModel = SurveyPosterior
JointModel = SurveyPosterior


def fit_survey(data, kernel, *, normalize=False, max_jitter=1e-5, scaling=None):
    """Fit one GP to all ordinary point measurements and line receipts."""
    if not isinstance(data, SurveyBatch):
        raise TypeError("fit_survey requires a SurveyBatch")
    if data.dimension != len(kernel.scales):
        raise ValueError("dataset and kernel dimensions differ")

    values = tuple(record.value for record in data.records)
    output_scaling = scaling or Scaling.from_values(values, normalize)
    matrix = observation_matrix(data.records, kernel, output_scaling)
    factor, used_jitter = stabilized_factor(matrix, max_jitter=max_jitter)
    target = tuple(output_scaling.encode(value) for value in values)
    alpha = transpose_solve(factor, lower_solve(factor, target))
    return SurveyPosterior(
        data,
        kernel,
        output_scaling,
        factor,
        alpha,
        used_jitter,
        max_jitter,
        normalize,
    )


def survey_log_likelihood(model):
    """Joint marginal log likelihood of all receipts and point measurements."""
    target = tuple(model.scaling.encode(record.value) for record in model.batch.records)
    projected = lower_solve(model.factor, target)
    count = len(target)
    normalization = count * (0.5 * log(2.0 * pi) + log(model.scaling.scale))
    return (
        -0.5 * fsum(value * value for value in projected)
        - fsum(log(row[i]) for i, row in enumerate(model.factor))
        - normalization
    )


def calibrate_survey(data, kernels, *, normalize=False, max_jitter=1e-5):
    """Compare candidate kernels by the joint whole-batch marginal likelihood."""
    from .calibration import calibrate

    return calibrate(data, kernels, normalize=normalize, max_jitter=max_jitter)


def fit_station_archives(dimension, stations, kernel, *, normalize=False, max_jitter=1e-5):
    """Flatten station archives into one batch and fit that centralized model."""
    batch = SurveyBatch.from_stations(dimension, stations)
    return fit_survey(
        batch, kernel, normalize=normalize, max_jitter=max_jitter
    )


def calibrate_station_archives(dimension, stations, kernels, *, normalize=False, max_jitter=1e-5):
    """Select kernels after flattening station archives into one joint batch."""
    batch = SurveyBatch.from_stations(dimension, stations)
    return calibrate_survey(
        batch, kernels, normalize=normalize, max_jitter=max_jitter
    )


def joint_posterior(model, queries):
    """Posterior means and covariance for a mixed bundle of queries."""
    return posterior_queries(model, queries)


def predict_weighted(model, query):
    """Posterior mean and variance for one point or weighted combination."""
    mean, variance = predict_functional(model, query)
    from .prediction import Prediction

    return Prediction(mean, variance)


# Terminology aliases.
fit_receipts = fit_survey
fit_line_receipts = fit_survey
fit_receipt_model = fit_survey
fit_line_model = fit_survey
fit_joint_batch = fit_survey
calibrate_receipts = calibrate_survey
calibrate_line_receipts = calibrate_survey
calibrate_joint_batch = calibrate_survey
select_receipt_kernel = calibrate_survey
select_joint_kernel = calibrate_survey
compare_receipt_kernels = calibrate_survey
log_receipt_likelihood = survey_log_likelihood
joint_responses = joint_posterior
predict_joint = joint_posterior
predict_mixed = joint_posterior
predict_batch = joint_posterior
predict_combination = predict_weighted
fit_batch = fit_survey
calibrate_batch = calibrate_survey
fit_joint = fit_survey
calibrate_joint = calibrate_survey
fit_stations = fit_station_archives
calibrate_stations = calibrate_station_archives

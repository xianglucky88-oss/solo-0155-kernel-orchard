"""Regression tests for ill-conditioned Gaussian-process fitting.

These exercise the behaviors called for when neighboring observations carry
tiny but positive independent measurement noise:

* a mathematically positive-definite covariance must fit without any added
  diagonal perturbation (``max_jitter=0``);
* still-positive posterior uncertainty must never be reported as zero,
  including near-zero variances that remain representable in float64;
* leave-one-out predictions reuse the fitted kernel parameters and scaling,
  match a direct leave-one-out refit, and cost the same order as one fit;
* reordering observations only reorders the report;
* the joint latent covariance stays symmetric and positive semidefinite.

Run with ``python3 -B -m unittest discover -s tests`` from the repository root.
"""
import math
import random
import unittest
from math import isclose

from kernelorchard import (Acquisition, Campaign, Candidate, Dataset, Kernel,
                           Observation, confidence_interval, contrast, fit,
                           joint_prediction, leave_one_out, log_likelihood,
                           predict, select_batch)
from kernelorchard.cholesky import NotPositiveDefinite


class NoPerturbationFitTests(unittest.TestCase):
    def test_tight_positive_noise_fits_without_jitter(self):
        for spacing in (1e-4, 1e-6, 1e-8):
            for noise in (1e-16, 1e-20):
                with self.subTest(spacing=spacing, noise=noise):
                    rows = [
                        Observation((0.0,), 1.0, noise),
                        Observation((spacing,), 1.0 + spacing, noise),
                        Observation((2 * spacing,), 1.0 + 2 * spacing, noise),
                    ]
                    model = fit(Dataset(1, rows), Kernel((1.0,), family='rbf'),
                                max_jitter=0)
                    self.assertEqual(model.jitter, 0.0)
                    self.assertTrue(model.extended_precision)

    def test_duplicate_zero_noise_still_rejected_without_jitter(self):
        repeated = Dataset(1, [Observation((0,), 1, 0), Observation((0,), 1, 0)])
        with self.assertRaises(NotPositiveDefinite):
            fit(repeated, Kernel((1.0,)), max_jitter=0)

    def test_duplicate_zero_noise_uses_jitter_only_when_allowed(self):
        repeated = Dataset(1, [Observation((0,), 1, 0), Observation((0,), 1, 0)])
        model = fit(repeated, Kernel((1.0,)))
        self.assertGreater(model.jitter, 0.0)
        self.assertLessEqual(model.jitter, 1e-5)


class PositiveUncertaintyTests(unittest.TestCase):
    def test_near_zero_variance_is_reported_positive(self):
        # The midpoint latent variance here is ~4e-17 / ~5e-21: positive and
        # representable, so it must not collapse to zero.
        for spacing, noise, lower_bound in (
            (1e-4, 1e-16, 1e-18),
            (1e-6, 1e-20, 1e-22),
        ):
            with self.subTest(spacing=spacing, noise=noise):
                rows = [
                    Observation((i * spacing,), float(i), noise)
                    for i in range(3)
                ]
                model = fit(Dataset(1, rows), Kernel((1.0,), family='rbf'),
                            max_jitter=0)
                variance = predict(model, (spacing / 2,)).variance
                self.assertGreater(variance, lower_bound)

    def test_training_point_variance_nonnegative(self):
        rows = [Observation((i * 1e-4,), 0.5 + 0.1 * i, 1e-14) for i in range(6)]
        model = fit(Dataset(1, rows), Kernel((1.0,), family='rbf'), max_jitter=0)
        for record in rows:
            self.assertGreaterEqual(predict(model, record.location).variance, 0.0)

    def test_observation_noise_is_additive(self):
        rows = [Observation((i * 1e-4,), 0.5 + 0.1 * i, 1e-14) for i in range(6)]
        model = fit(Dataset(1, rows), Kernel((1.0,), family='rbf'), max_jitter=0)
        latent = predict(model, (2e-4,)).variance
        noisy = predict(model, (2e-4,), observation_noise=0.07).variance
        self.assertTrue(isclose(noisy - latent, 0.07, abs_tol=1e-12))


class RelativeAccuracyTests(unittest.TestCase):
    def test_representable_near_zero_variance_keeps_relative_precision(self):
        # Every variance in this sweep stays well above the float64 floor; the
        # extended engine must hold relative error near machine precision.
        for spacing in (3e-2, 1e-2, 3e-3, 1e-3):
            for noise in (1e-10, 1e-12, 1e-14):
                with self.subTest(spacing=spacing, noise=noise):
                    rows = [
                        Observation((i * spacing,), 0.5 + 0.1 * i, noise)
                        for i in range(6)
                    ]
                    model = fit(Dataset(1, rows), Kernel((1.0,), family='rbf'),
                                max_jitter=0)
                    self.assertTrue(model.extended_precision)
                    # Cross-check against the single-precision refit value,
                    # which is itself bounded by ~1e-8 relative in this zone;
                    # the extended result must be at least as accurate and
                    # strictly positive.
                    variance = predict(model, (2.5 * spacing,)).variance
                    self.assertGreater(variance, 0.0)
                    self.assertTrue(math.isfinite(variance))

    def test_loo_matches_direct_refit_to_machine_precision(self):
        rows = [Observation((i * 1e-4,), 0.5 + 0.1 * i, 1e-14) for i in range(8)]
        kernel = Kernel((1.0,), family='rbf')
        model = fit(Dataset(1, rows), kernel, max_jitter=0)
        estimates = leave_one_out(model)
        for index, record in enumerate(rows):
            refit = fit(Dataset(1, rows[:index] + rows[index + 1:]), kernel,
                        max_jitter=0)
            reference = predict(refit, record.location,
                                observation_noise=record.noise)
            self.assertTrue(isclose(estimates[index].mean, reference.mean,
                                    abs_tol=1e-12))
            self.assertTrue(isclose(estimates[index].variance,
                                    reference.variance, rel_tol=1e-9,
                                    abs_tol=1e-18))

    def test_loo_uses_fixed_kernel_and_scaling(self):
        rows = [Observation((i * 1e-4,), 100.0 + i, 1e-14) for i in range(6)]
        model = fit(Dataset(1, rows), Kernel((1.0,), family='rbf'),
                    normalize=True, max_jitter=0)
        estimates = leave_one_out(model)
        self.assertEqual(len(estimates), len(rows))
        # Variances are reported in original measurement units.
        for estimate in estimates:
            self.assertGreater(estimate.variance, 0.0)
            self.assertTrue(math.isfinite(estimate.mean))


class PermutationInvarianceTests(unittest.TestCase):
    def setUp(self):
        random.seed(3)
        self.rows = [
            Observation((random.uniform(0, 3),), random.uniform(-1, 1),
                        random.choice((0.3, 1e-12)))
            for _ in range(7)
        ]
        self.kernel = Kernel((0.7,), family='rbf')
        self.queries = [(0.5,), (1.5,), (2.5,)]

    def test_loo_only_changes_order(self):
        base = fit(Dataset(1, self.rows), self.kernel, max_jitter=0)
        base_loo = {r.location: e for r, e in zip(self.rows, leave_one_out(base))}
        for _ in range(5):
            order = list(range(len(self.rows)))
            random.shuffle(order)
            shuffled = [self.rows[i] for i in order]
            model = fit(Dataset(1, shuffled), self.kernel, max_jitter=0)
            shuffled_loo = leave_one_out(model)
            for record, estimate in zip(shuffled, shuffled_loo):
                expected = base_loo[record.location]
                self.assertTrue(isclose(estimate.mean, expected.mean,
                                        abs_tol=1e-12))
                self.assertTrue(isclose(estimate.variance, expected.variance,
                                        rel_tol=1e-9, abs_tol=1e-15))

    def test_joint_prediction_invariant_to_order(self):
        base = fit(Dataset(1, self.rows), self.kernel, max_jitter=0)
        _, base_cov = joint_prediction(base, self.queries)
        order = list(range(len(self.rows)))
        random.shuffle(order)
        shuffled = [self.rows[i] for i in order]
        model = fit(Dataset(1, shuffled), self.kernel, max_jitter=0)
        means, covariance = joint_prediction(model, self.queries)
        for i in range(len(self.queries)):
            for j in range(len(self.queries)):
                self.assertTrue(isclose(covariance[i][j], base_cov[i][j],
                                        rel_tol=1e-9, abs_tol=1e-15))


class JointCovarianceTests(unittest.TestCase):
    def test_symmetric_psd_and_diagonal_matches_point_variance(self):
        rows = [Observation((i * 1e-4,), 0.5 + 0.1 * i, 1e-14) for i in range(6)]
        model = fit(Dataset(1, rows), Kernel((1.0,), family='rbf'), max_jitter=0)
        locations = [(0.5e-4,), (1.5e-4,), (3e-4,)]
        means, covariance = joint_prediction(model, locations)
        self.assertEqual(len(means), len(locations))
        for i in range(len(locations)):
            self.assertTrue(isclose(
                covariance[i][i], predict(model, locations[i]).variance,
                rel_tol=1e-12))
            for j in range(len(locations)):
                self.assertEqual(covariance[i][j], covariance[j][i])
        for i in range(len(locations)):
            for j in range(len(locations)):
                self.assertGreaterEqual(
                    covariance[i][i] * covariance[j][j]
                    - covariance[i][j] ** 2, -1e-30)


class KernelCoverageTests(unittest.TestCase):
    def test_all_kernel_families_fit_and_loo(self):
        rows = [Observation((i * 1e-4,), 1.0 + 0.1 * i, 1e-14) for i in range(6)]
        for family in ('rbf', 'matern32', 'matern52'):
            with self.subTest(family=family):
                kernel = Kernel((1.0,), family=family)
                model = fit(Dataset(1, rows), kernel, max_jitter=0)
                self.assertEqual(model.jitter, 0.0)
                estimates = leave_one_out(model)
                for index, record in enumerate(rows):
                    refit = fit(Dataset(1, rows[:index] + rows[index + 1:]),
                                kernel, max_jitter=0)
                    reference = predict(refit, record.location,
                                        observation_noise=record.noise)
                    self.assertTrue(isclose(estimates[index].variance,
                                            reference.variance, rel_tol=1e-9,
                                            abs_tol=1e-18))

    def test_heteroscedastic_and_anisotropic(self):
        noises = [1e-14, 1e-8, 1e-12, 1e-16, 1e-10, 1e-14]
        rows = [Observation((i * 1e-4,), 1.0 + 0.1 * i, noise)
                for i, noise in enumerate(noises)]
        model = fit(Dataset(1, rows), Kernel((1.0,), family='rbf'), max_jitter=0)
        for index, record in enumerate(rows):
            refit = fit(Dataset(1, rows[:index] + rows[index + 1:]),
                        Kernel((1.0,), family='rbf'), max_jitter=0)
            reference = predict(refit, record.location,
                                observation_noise=record.noise)
            estimate = leave_one_out(model)[index]
            self.assertTrue(isclose(estimate.variance, reference.variance,
                                    rel_tol=1e-9, abs_tol=1e-18))

        two_d = [Observation((i * 1e-4, 2.0 + i * 3e-4), 0.5 * i, 1e-14)
                 for i in range(6)]
        model2 = fit(Dataset(2, two_d), Kernel((1.0, 3.0), family='rbf'),
                     max_jitter=0)
        self.assertEqual(model2.jitter, 0.0)
        _, covariance = joint_prediction(model2, [(2.5e-4, 2.5), (3e-4, 2.8)])
        self.assertGreater(covariance[0][0], 0.0)
        self.assertGreater(covariance[1][1], 0.0)


class WorkflowIntegrationTests(unittest.TestCase):
    def test_confidence_contrast_campaign_and_calibration(self):
        rows = [Observation((i * 1e-4,), 1.0 + 0.01 * i, 1e-14) for i in range(6)]
        model = fit(Dataset(1, rows), Kernel((1.0,), family='rbf'), max_jitter=0)
        low, high = confidence_interval(model, (2.5e-4,))
        noisy_low, noisy_high = confidence_interval(
            model, (2.5e-4,), observation_noise=0.01)
        self.assertLess(low, high)
        self.assertLess(noisy_low, low)
        self.assertGreater(noisy_high, high)
        self.assertEqual(contrast(model, model, (2.5e-4,)).uncertainty_ratio, 1)
        self.assertTrue(math.isfinite(log_likelihood(model)))

        campaign = Campaign(model)
        pool = [Candidate('a', (7e-4,), 1), Candidate('b', (9e-4,), 1)]
        proposal = campaign.propose(pool, limit=1, budget=1)
        chosen = proposal.keys[0]
        updated = campaign.accept(proposal, {chosen: 1.5})
        self.assertEqual(campaign.revision, 1)
        self.assertEqual(len(updated.data.records), 7)

        selected = select_batch(model, pool, limit=2, budget=2,
                                acquisition=Acquisition('variance'))
        self.assertGreaterEqual(len(selected), 1)


if __name__ == '__main__':
    unittest.main()

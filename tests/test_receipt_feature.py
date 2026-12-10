"""Regression tests for signed survey-line receipt GP support."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kernelorchard import (  # noqa: E402
    Dataset,
    Kernel,
    Observation,
    Receipt,
    SurveyBatch,
    WeightedCombination,
    calibrate,
    fit,
    fit_station_archives,
    joint_prediction,
    log_likelihood,
    predict,
)
from kernelorchard.linear_gp import (  # noqa: E402
    cross_matrix,
    observation_matrix,
    prior_matrix,
    query_terms,
)


def solve_dense(matrix, rhs):
    n = len(matrix)
    augmented = [
        [float(matrix[i][j]) for j in range(n)] + [float(rhs[i])]
        for i in range(n)
    ]
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(augmented[row][col]))
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        pivot_value = augmented[col][col]
        for j in range(col, n + 1):
            augmented[col][j] /= pivot_value
        for row in range(n):
            if row == col:
                continue
            factor = augmented[row][col]
            for j in range(col, n + 1):
                augmented[row][j] -= factor * augmented[col][j]
    return [augmented[i][n] for i in range(n)]


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.kernel = Kernel((1.0,), variance=1.0, family="rbf")
        self.point = Observation((0.0,), 2.0, 0.25)
        self.difference = Receipt(
            terms=[((0.0,), 1.0), ((1.0,), -1.0)],
            value=0.4,
            noise=0.1,
            key="difference",
        )
        self.sum_receipt = Receipt(
            locations=((1.0,), (2.0,)),
            weights=(1.0, 1.0),
            value=1.7,
            noise=0.2,
            key="sum",
        )
        self.batch = SurveyBatch(1, [self.point, self.difference, self.sum_receipt])

    def test_single_receipt_is_one_weighted_observation(self):
        receipt = Receipt(
            locations=((0.0,), (1.0,)), weights=(1.0, 1.0), value=3.0, noise=0.25
        )
        model = fit(SurveyBatch(1, [receipt]), self.kernel)
        k01 = math.exp(-0.5)
        prior_functional = 2.0 + 2.0 * k01
        covariance_observation = prior_functional + 0.25

        means, covariance = joint_prediction(model, [receipt])
        self.assertAlmostEqual(
            means[0], prior_functional / covariance_observation * 3.0, places=13
        )
        expected_variance = (
            prior_functional
            - prior_functional * prior_functional / covariance_observation
        )
        self.assertAlmostEqual(covariance[0][0], expected_variance, places=13)
        self.assertAlmostEqual(
            covariance[0][0],
            prior_functional * 0.25 / covariance_observation,
            places=13,
        )

    def test_mixed_predictions_match_direct_linear_gp(self):
        model = fit(self.batch, self.kernel)
        queries = [
            (0.2,),
            WeightedCombination(((0.0,), (1.0,)), (1.0, -1.0)),
            WeightedCombination(terms=[((1.0,), 1.0), ((2.0,), 1.0)]),
        ]
        means, covariance = joint_prediction(model, queries)

        terms = [query_terms(query, 1) for query in queries]
        cross = cross_matrix(self.batch.records, terms, self.kernel)
        prior = prior_matrix(terms, self.kernel)
        observation = observation_matrix(self.batch.records, self.kernel, model.scaling)

        for i in range(len(queries)):
            direct_mean = sum(cross[i][j] * model.alpha[j] for j in range(len(model.alpha)))
            self.assertAlmostEqual(means[i], direct_mean, places=11)
            point_prediction = predict(model, queries[i])
            self.assertAlmostEqual(covariance[i][i], point_prediction.variance, places=11)
            self.assertAlmostEqual(means[i], point_prediction.mean, places=11)

        for i in range(len(queries)):
            for j in range(len(queries)):
                solved_cross_j = solve_dense(observation, [cross[j][k] for k in range(3)])
                direct_covariance = prior[i][j] - sum(
                    cross[i][k] * solved_cross_j[k] for k in range(3)
                )
                self.assertAlmostEqual(
                    covariance[i][j], direct_covariance, places=9
                )
                self.assertAlmostEqual(covariance[i][j], covariance[j][i], places=14)

    def test_dataset_mixed_records_equivalent_to_survey_batch(self):
        dataset = Dataset(1, self.batch.records)
        dataset_model = fit(dataset, self.kernel)
        batch_model = fit(self.batch, self.kernel)
        self.assertEqual(dataset_model.factor, batch_model.factor)
        self.assertEqual(dataset_model.alpha, batch_model.alpha)

        queries = [(0.3,), self.difference.combination]
        dataset_means, dataset_cov = joint_prediction(dataset_model, queries)
        batch_means, batch_cov = joint_prediction(batch_model, queries)
        self.assertEqual(dataset_means, batch_means)
        self.assertEqual(dataset_cov, batch_cov)

    def test_calibration_uses_joint_marginal_likelihood(self):
        candidates = [
            Kernel((0.5,), family="rbf"),
            Kernel((1.0,), family="rbf"),
            Kernel((2.0,), family="rbf"),
        ]
        result = calibrate(self.batch, candidates)
        self.assertEqual(result.scores[result.winner], max(result.scores))
        self.assertAlmostEqual(
            log_likelihood(result.model), result.scores[result.winner], places=13
        )

        dataset_result = calibrate(Dataset(1, self.batch.records), candidates)
        self.assertEqual(dataset_result.winner, result.winner)
        self.assertEqual(dataset_result.scores, result.scores)

    def test_station_partition_does_not_change_central_fit(self):
        stations = {
            "north": [self.point, self.difference],
            "south": [self.sum_receipt],
        }
        grouped = SurveyBatch.from_stations(1, stations)
        grouped_model = fit(grouped, self.kernel)
        station_function_model = fit_station_archives(1, stations, self.kernel)
        central_model = fit(self.batch, self.kernel)
        self.assertEqual(len(grouped.records), len(self.batch.records))
        self.assertEqual(grouped_model.factor, central_model.factor)
        self.assertEqual(grouped_model.alpha, central_model.alpha)
        self.assertEqual(station_function_model.factor, central_model.factor)
        self.assertEqual(station_function_model.alpha, central_model.alpha)
        self.assertEqual(
            joint_prediction(grouped_model, [(0.4,), self.difference])[1],
            joint_prediction(central_model, [(0.4,), self.difference])[1],
        )

    def test_constructor_aliases_and_validation(self):
        positional = Receipt(
            [((0.0,), 1.0), ((1.0,), -1.0)], 0.4, 0.1, "id"
        )
        keyword = Receipt(
            terms=[((0.0,), 1.0), ((1.0,), -1.0)],
            value=0.4,
            noise=0.1,
            key="id",
        )
        self.assertEqual(positional.terms, keyword.terms)
        self.assertEqual(positional.value, keyword.value)
        self.assertEqual(positional.noise, keyword.noise)
        self.assertEqual(positional.as_query().terms, keyword.combination.terms)

        with self.assertRaises(ValueError):
            Receipt(value=1.0, noise=-0.1)
        with self.assertRaises(ValueError):
            Receipt(terms=[], value=1.0)
        with self.assertRaises(ValueError):
            Receipt(
                locations=((0.0,),), weights=(1.0, 2.0), value=1.0
            )
        with self.assertRaises(ValueError):
            SurveyBatch(2, [self.difference])
        with self.assertRaises(ValueError):
            joint_prediction(fit(self.batch, self.kernel), [(0.0, 1.0)])

    def test_point_only_workflow_remains_exact(self):
        model = fit(Dataset(1, [Observation((0,), 2, 0.25)]), Kernel((1,), family="rbf"))
        estimate = predict(model, (0,))
        self.assertAlmostEqual(estimate.mean, 1.6, places=14)
        self.assertAlmostEqual(estimate.variance, 0.2, places=14)


if __name__ == "__main__":
    unittest.main(verbosity=2)

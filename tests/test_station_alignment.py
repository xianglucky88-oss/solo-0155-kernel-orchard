import math
import unittest

from kernelorchard import (
    AlignmentResult,
    Dataset,
    FiniteGP,
    Kernel,
    Observation,
    Placement,
    PlacementCandidate,
    Reading,
    Station,
    StationAlignment,
    StationReading,
    align_packets,
    align_stations,
    alignment_anchor_gp,
    build_station_packets,
    candidate_feature_matrix,
    exchange_report,
    packets_from_json,
    packets_to_json,
    fit,
    joint_prediction,
    log_likelihood,
)
from kernelorchard.cholesky import cholesky
from kernelorchard.features import LinearFeatures
from kernelorchard.triangular import lower_solve, transpose_solve


def close_sequence(testcase, actual, expected, tol=1e-10):
    testcase.assertEqual(len(actual), len(expected))
    for a, e in zip(actual, expected, strict=True):
        testcase.assertAlmostEqual(a, e, delta=tol)


def close_matrix(testcase, actual, expected, tol=1e-10):
    testcase.assertEqual(len(actual), len(expected))
    for row_a, row_e in zip(actual, expected, strict=True):
        close_sequence(testcase, row_a, row_e, tol)


class StationAlignmentTests(unittest.TestCase):
    def kernel_scenario(self):
        kernel = Kernel((1.0,), variance=1.0, family='rbf')
        stations = [
            Station(
                'anchor',
                [StationReading(1.0, 0.01)],
                [Placement('fixed', (0.0,), 1.0)],
            ),
            Station(
                'mobile',
                [StationReading(0.90, 0.05), StationReading(0.92, 0.05)],
                [
                    Placement('near', (0.1,), 0.5),
                    Placement('far', (5.0,), 0.5),
                ],
            ),
        ]
        queries = [(0.0,), (0.1,), (1.0,), (5.0,)]
        return kernel, stations, queries

    def test_all_readings_update_placement_probabilities(self):
        kernel, stations, queries = self.kernel_scenario()
        result = align_stations(stations, kernel, queries)

        self.assertIsInstance(result, AlignmentResult)
        self.assertEqual(result.station_ids, ('anchor', 'mobile'))
        self.assertEqual(result.candidate_keys[1], ('near', 'far'))
        close_sequence(self, result.probabilities[0], (1.0,), 1e-12)
        self.assertAlmostEqual(sum(result.probabilities[1]), 1.0, places=12)
        self.assertGreater(result.probability('mobile', 'near'), 0.85)
        self.assertLess(result.probability('mobile', 'far'), 0.15)
        self.assertAlmostEqual(sum(result.weights), 1.0, places=12)
        self.assertEqual(result.assignments, ((0, 0), (0, 1)))
        self.assertIsNotNone(result.means)
        self.assertIsNotNone(result.covariance)

        near_records = (
            Observation((0.0,), 1.0, 0.01),
            Observation((0.1,), 0.90, 0.05),
            Observation((0.1,), 0.92, 0.05),
        )
        far_records = (
            Observation((0.0,), 1.0, 0.01),
            Observation((5.0,), 0.90, 0.05),
            Observation((5.0,), 0.92, 0.05),
        )
        near_model = fit(Dataset(1, near_records), kernel)
        far_model = fit(Dataset(1, far_records), kernel)
        odds = math.exp(log_likelihood(near_model) - log_likelihood(far_model))
        expected_near = odds / (1.0 + odds)
        self.assertAlmostEqual(result.probability('mobile', 'near'), expected_near, places=10)

    def test_single_candidate_is_exact_existing_joint_prediction(self):
        kernel = Kernel((1.0,), family='matern52')
        stations = [
            Station('s1', [StationReading(2.0, 0.1)], [Placement('p1', (0.0,), 1.0)]),
            Station(
                's2',
                [StationReading(3.0, 0.2), StationReading(3.2, 0.2)],
                [Placement('p2', (2.0,), 1.0)],
            ),
        ]
        queries = [(-1.0,), (0.5,), (2.0,), (4.0,)]
        result = align_stations(stations, kernel, queries)

        expected_records = (
            Observation((0.0,), 2.0, 0.1),
            Observation((2.0,), 3.0, 0.2),
            Observation((2.0,), 3.2, 0.2),
        )
        expected_model = fit(Dataset(1, expected_records), kernel)
        expected_means, expected_cov = joint_prediction(expected_model, queries)

        self.assertEqual(result.weights, (1.0,))
        self.assertEqual(result.probabilities, ((1.0,), (1.0,)))
        close_sequence(self, result.means, expected_means, 1e-12)
        close_matrix(self, result.covariance, expected_cov, 1e-12)
        means, covariance = result.joint_prediction(queries)
        close_sequence(self, means, expected_means, 1e-12)
        close_matrix(self, covariance, expected_cov, 1e-12)

    def test_mixture_covariance_includes_between_placement_variance(self):
        kernel, stations, queries = self.kernel_scenario()
        result = align_stations(stations, kernel, queries)
        means, covariance = result.joint_prediction(queries)

        for i in range(len(queries)):
            for j in range(len(queries)):
                self.assertAlmostEqual(covariance[i][j], covariance[j][i], places=14)
        cholesky(covariance)

        conditional = []
        for assignment in result.assignments:
            records = []
            for station_index, candidate_index in enumerate(assignment):
                location = stations[station_index].placements[candidate_index].location
                for reading in stations[station_index].readings:
                    records.append(Observation(location, reading.value, reading.noise))
            model = fit(Dataset(1, tuple(records)), kernel)
            conditional.append(joint_prediction(model, queries))

        expected_cov = [[0.0] * len(queries) for _ in queries]
        for i in range(len(queries)):
            for j in range(len(queries)):
                within = sum(
                    weight * cov_ij[i][j]
                    for weight, (_, cov_ij) in zip(result.weights, conditional, strict=True)
                )
                between = sum(
                    weight * (conditional_means[i] - means[i])
                    * (conditional_means[j] - means[j])
                    for weight, (conditional_means, _) in zip(
                        result.weights, conditional, strict=True
                    )
                )
                expected_cov[i][j] = within + between
        close_matrix(self, covariance, expected_cov, 1e-12)

        far_index = queries.index((5.0,))
        average_within_far = sum(
            weight * cov[far_index][far_index]
            for weight, (_, cov) in zip(result.weights, conditional, strict=True)
        )
        self.assertGreater(covariance[far_index][far_index], average_within_far)

    def test_anchor_feature_packets_reproduce_kernel_alignment(self):
        kernel, stations, queries = self.kernel_scenario()
        kernel_result = align_stations(stations, kernel, queries)
        anchor_gp = alignment_anchor_gp(kernel, stations, queries, jitter=1e-12)
        packet_result = align_stations(stations, anchor_gp, queries, jitter=1e-12)

        self.assertEqual(anchor_gp.feature_dimension, 4)
        close_sequence(self, packet_result.probabilities[1],
                       kernel_result.probabilities[1], 1e-10)
        close_sequence(self, packet_result.weights, kernel_result.weights, 1e-10)
        close_sequence(self, packet_result.means, kernel_result.means, 1e-10)
        close_matrix(self, packet_result.covariance, kernel_result.covariance, 1e-9)

    def test_finite_packets_match_in_process_alignment_and_bound_exchange(self):
        features = LinearFeatures(dimension=1, include_intercept=True)
        gp = FiniteGP(2, features, prior_precision=[[1.0, 0.0], [0.0, 1.0]])
        stations = [
            Station(
                's1',
                [StationReading(0.0, 0.05), StationReading(0.0, 0.05)],
                [Placement('zero', (0.0,), 0.5), Placement('two', (2.0,), 0.5)],
            ),
            Station(
                's2',
                [StationReading(1.0, 0.05)],
                [Placement('zero', (0.0,), 0.5), Placement('two', (2.0,), 0.5)],
            ),
        ]
        queries = [(0.0,), (1.0,), (2.0,)]

        packets = build_station_packets(stations, gp)
        report = exchange_report(packets)
        keys, matrix = candidate_feature_matrix(stations[0], gp)
        self.assertEqual(keys, ('zero', 'two'))
        self.assertEqual((len(matrix), len(matrix[0])), (2, 2))
        self.assertEqual(matrix[0], (1.0, 0.0))
        self.assertEqual(matrix[1], (1.0, 2.0))
        self.assertEqual(report.station_count, 2)
        self.assertEqual(report.candidate_count, 4)
        self.assertEqual(report.feature_dimension, 2)
        # One feature vector per candidate: O(m * K_total).
        self.assertEqual(report.feature_scalars, 2 * 4)
        self.assertEqual(packets[0].candidates[0].precision_weight, 40.0)
        self.assertEqual(packets[0].candidates[0].weighted_value_sum, 0.0)
        self.assertAlmostEqual(packets[1].candidates[1].weighted_value_sum, 20.0)

        packet_result = align_packets(packets, gp, queries)
        direct_result = align_stations(stations, gp, queries)
        close_sequence(self, packet_result.probabilities, direct_result.probabilities, 1e-14)
        close_sequence(self, packet_result.weights, direct_result.weights, 1e-14)
        close_sequence(self, packet_result.means, direct_result.means, 1e-14)
        close_matrix(self, packet_result.covariance, direct_result.covariance, 1e-14)
        self.assertEqual(packet_result.exchange, report)

        restored = packets_from_json(packets_to_json(packets))
        self.assertEqual(restored, packets)
        restored_result = align_packets(restored, gp, queries)
        close_sequence(self, restored_result.probabilities, packet_result.probabilities, 1e-14)

    def test_finite_single_assignment_matches_linear_gaussian_formula(self):
        features = LinearFeatures(1)
        q_precision = [[2.0, 0.0], [0.0, 0.5]]
        gp = FiniteGP(2, features, prior_precision=q_precision)
        stations = [
            Station(
                's1',
                [StationReading(1.0, 0.2), StationReading(1.4, 0.2)],
                [Placement('only', (1.0,), 1.0)],
            )
        ]
        queries = [(0.0,), (1.0,), (3.0,)]
        result = align_stations(stations, gp, queries)

        weight = 2.0 * (1.0 / 0.2)
        weighted_value = (1.0 + 1.4) / 0.2
        phi = (1.0, 1.0)  # intercept + x at x=1
        precision = [
            [q_precision[0][0] + weight * phi[0] ** 2,
             q_precision[0][1] + weight * phi[0] * phi[1]],
            [q_precision[1][0] + weight * phi[1] * phi[0],
             q_precision[1][1] + weight * phi[1] ** 2],
        ]
        linear = (weighted_value * phi[0], weighted_value * phi[1])
        factor = cholesky(precision)
        beta_mean = transpose_solve(factor, lower_solve(factor, linear))

        query_features = [(1.0, float(x)) for x in (0.0, 1.0, 3.0)]
        expected_means = tuple(
            phi_q[0] * beta_mean[0] + phi_q[1] * beta_mean[1] for phi_q in query_features
        )
        bases = [lower_solve(factor, phi_q) for phi_q in query_features]
        expected_covariance = tuple(
            tuple(sum(a * b for a, b in zip(bases[i], bases[j], strict=True))
                  for j in range(len(queries)))
            for i in range(len(queries))
        )

        self.assertEqual(result.weights, (1.0,))
        close_sequence(self, result.means, expected_means, 1e-12)
        close_matrix(self, result.covariance, expected_covariance, 1e-12)

    def test_flexible_constructor_and_function_aliases(self):
        station = Station(
            id='alias-station',
            observations=[(1.0, 0.1)],
            candidates=[{'id': 'candidate-a', 'location': (0.0,), 'prior': 1.0}],
        )
        self.assertEqual(station.station_id, 'alias-station')
        self.assertIsInstance(station.readings[0], StationReading)
        self.assertEqual(station.placements[0].key, 'candidate-a')

        reading = Reading(2.0, 0.2)
        self.assertIsInstance(reading, StationReading)
        aliased = align_stations(
            [Station(name='other', readings=[reading], placements=[PlacementCandidate('p', (1.0,))])],
            Kernel((1,)),
        )
        self.assertEqual(aliased.probabilities, ((1.0,),))
        self.assertIs(StationAlignment, AlignmentResult)

    def test_prior_normalization_zero_prior_and_validation(self):
        kernel = Kernel((1,))
        stations = [
            Station(
                's1',
                [StationReading(1.0)],
                [Placement('zero', (0.0,), 0.0), Placement('one', (1.0,), 3.0)],
            ),
        ]
        result = align_stations(stations, kernel)
        self.assertEqual(result.probabilities[0], (0.0, 1.0))
        self.assertEqual(result.assignments, ((1,),))

        with self.assertRaises(ValueError):
            align_stations(
                [
                    Station(
                        'bad',
                        [StationReading(1.0)],
                        [Placement('a', (0.0,), 0.0), Placement('b', (1.0,), 0.0)],
                    )
                ],
                kernel,
            )
        with self.assertRaises(ValueError):
            Station(
                'bad-dim',
                [StationReading(1.0)],
                [Placement('a', (0.0,), 1.0), Placement('b', (0.0, 1.0), 1.0)],
            )
        with self.assertRaises(ValueError):
            align_stations(stations, Kernel((1.0, 1.0)), [(0.0,)])
        with self.assertRaises(ValueError):
            align_stations(stations, kernel, [(0.0, 1.0)])
        with self.assertRaises(ValueError):
            Placement('x', (0.0,), prior=-0.1)
        with self.assertRaises(ValueError):
            StationReading(1.0, noise=-0.1)


if __name__ == '__main__':
    unittest.main(verbosity=2)

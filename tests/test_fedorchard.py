"""Acceptance checks for the federated Matern 3/2 calibration.

Run from the repository root:

    python3 -B tests/test_fedorchard.py

Every check compares the message-passing path against the centralized dense
Gaussian process, so correctness is established without any third-party
dependency.
"""
import math
import os
import sys
from random import Random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fedorchard import (Candidate, DenseGP, FederatedGP, Matern32, Reading,
                        Segment)

TOLERANCE = 1e-8


def assert_close(actual, expected, label, tolerance=TOLERANCE):
    if not math.isfinite(actual) or abs(actual - expected) > tolerance * max(
            1.0, abs(expected)):
        raise AssertionError(f'{label}: {actual!r} != {expected!r}')


def sample_period(seed=20261210, count=24):
    rng = Random(seed)
    times = []
    cursor = 0.0
    for _ in range(count):
        cursor += 0.4 + rng.random() * 0.8
        times.append(cursor)
    values = [math.sin(0.5 * t) + 0.15 * rng.gauss(0.0, 1.0) for t in times]
    noises = [0.02 + 0.01 * rng.random() for _ in times]
    return tuple(Reading(t, y, r) for t, y, r in zip(times, values, noises))


def split(readings, cuts):
    cuts = (0,) + tuple(cuts) + (len(readings),)
    return tuple(Segment(f'endpoint-{index}', readings[cuts[index]:cuts[index + 1]])
                 for index in range(len(cuts) - 1))


def test_stationary_process_noise():
    model = Matern32(lengthscale=1.7, signal_variance=2.3)
    stationary = model.stationary_covariance()
    for delta in (0.001, 0.05, 0.5, 2.0, 10.0):
        transition, noise = model.transition(delta)
        from fedorchard.linalg import matmul, symmetrize, transpose
        evolved = matmul(matmul(transition, stationary), transpose(transition))
        recreated = symmetrize((
            (evolved[0][0] + noise[0][0], evolved[0][1] + noise[0][1]),
            (evolved[1][0] + noise[1][0], evolved[1][1] + noise[1][1]),
        ))
        for i in range(2):
            for j in range(2):
                assert_close(recreated[i][j], stationary[i][j],
                             f'stationary Q d={delta}[{i},{j}]', 1e-9)


def test_transition_matches_kernel():
    model = Matern32(lengthscale=1.3, signal_variance=1.9)
    stationary = model.stationary_covariance()
    for delta in (0.1, 0.7, 2.5):
        transition, _ = model.transition(delta)
        # Cov(f(t+delta), f(t)) = first row of A * P_inf.
        cross = transition[0][0] * stationary[0][0]
        assert_close(cross, model.kernel(delta, 0.0),
                     f'A-Pinf kernel d={delta}', 1e-10)


def test_marginal_likelihood_matches_dense():
    readings = sample_period()
    segments = split(readings, (7, 15))
    for lengthscale, signal in ((0.8, 1.0), (1.5, 0.7), (3.0, 2.0)):
        model = Matern32(lengthscale, signal)
        federation = FederatedGP(segments)
        _, federated_lml = federation.forward_sweep(model)
        dense = DenseGP.from_segments(segments, model)
        assert_close(federated_lml, dense.log_marginal_likelihood(),
                     f'LML ls={lengthscale}', 1e-9)


def test_ranking_matches_centralized():
    readings = sample_period()
    segments = split(readings, (7, 15))
    candidates = (Candidate(0.6, 1.0, 'short'),
                  Candidate(1.5, 0.7, 'mid'),
                  Candidate(3.5, 2.0, 'long'))
    result = FederatedGP(segments).calibrate(candidates)
    dense_lmls = [DenseGP.from_segments(segments, c.model())
                  .log_marginal_likelihood() for c in candidates]
    dense_order = sorted(range(len(candidates)), key=lambda i: -dense_lmls[i])
    federated_order = [next(i for i, c in enumerate(candidates)
                            if c is score.candidate)
                       for score in result.ranking]
    assert federated_order == dense_order, 'ranking order differs'
    assert result.winner is candidates[dense_order[0]]
    for score, dense_lml in zip(result.ranking,
                                (dense_lmls[i] for i in federated_order)):
        assert_close(score.log_marginal_likelihood, dense_lml,
                     f'ranked LML {score.candidate.key}', 1e-9)


def test_smoothed_predictions_match_dense():
    readings = sample_period()
    segments = split(readings, (7, 15))
    model = Matern32(1.5, 0.7)
    result = FederatedGP(segments).calibrate((Candidate(1.5, 0.7),))
    dense = DenseGP.from_segments(segments, model)
    flat_index = 0
    for segment_index, segment in enumerate(result.federation.segments):
        for reading_index, reading in enumerate(segment.readings):
            mean, variance = result.query(segment_index, reading.time)
            dense_mean, dense_variance = dense.predict(reading.time)
            assert_close(mean, dense_mean,
                         f'smoothed mean {flat_index}', 1e-8)
            assert_close(variance, dense_variance,
                         f'smoothed variance {flat_index}', 1e-8)
            noisy_mean, noisy_variance = result.query(
                segment_index, reading.time, include_noise=reading.noise)
            _, dense_noisy = dense.predict(reading.time,
                                           include_noise=reading.noise)
            assert_close(noisy_variance, dense_noisy,
                         f'noisy variance {flat_index}', 1e-8)
            flat_index += 1


def test_interior_queries_match_dense():
    readings = sample_period()
    segments = split(readings, (7, 15))
    result = FederatedGP(segments).calibrate((Candidate(1.5, 0.7),))
    dense = DenseGP.from_segments(segments, result.model)
    for segment_index, segment in enumerate(result.federation.segments):
        first = segment.readings[0].time
        last = segment.readings[-1].time
        for fraction in (0.25, 0.5, 0.75):
            time = first + fraction * (last - first)
            mean, variance = result.query(segment_index, time)
            dense_mean, dense_variance = dense.predict(time)
            assert_close(mean, dense_mean,
                         f'interior mean s{segment_index} f{fraction}', 1e-8)
            assert_close(variance, dense_variance,
                         f'interior variance s{segment_index} f{fraction}',
                         1e-8)


def test_leave_one_out_matches_dense():
    readings = sample_period()
    segments = split(readings, (7, 15))
    result = FederatedGP(segments).calibrate((Candidate(1.5, 0.7),))
    dense = DenseGP.from_segments(segments, result.model)
    dense_loo = dense.leave_one_out()
    flat_index = 0
    for segment_index, segment in enumerate(result.federation.segments):
        for reading_index, reading in enumerate(segment.readings):
            mean, variance = result.leave_one_out(segment_index, reading_index)
            dense_mean, dense_variance = dense_loo[flat_index]
            # Dense LOO variance is the predictive variance including noise.
            assert_close(mean, dense_mean,
                         f'LOO mean {flat_index}', 1e-7)
            assert_close(variance, dense_variance,
                         f'LOO variance {flat_index}', 1e-7)
            flat_index += 1


def test_repartition_invariance():
    readings = sample_period()
    candidates = (Candidate(0.6, 1.0), Candidate(1.5, 0.7),
                  Candidate(3.5, 2.0))
    partitions = (split(readings, (7, 15)),
                  split(readings, (3, 10, 19, 22)),
                  split(readings, (12,)),
                  (Segment('solo', readings),))
    reference = FederatedGP(partitions[0]).calibrate(candidates)
    reference_lmls = [s.log_marginal_likelihood for s in reference.ranking]
    reference_loo = reference.leave_one_out_report()
    for partition in partitions[1:]:
        result = FederatedGP(partition).calibrate(candidates)
        lmls = {s.candidate: s.log_marginal_likelihood for s in result.ranking}
        for score in reference.ranking:
            assert_close(lmls[score.candidate],
                         score.log_marginal_likelihood,
                         'repartition LML', 1e-9)
        assert result.winner is reference.winner
        flat_a = [item for part in reference_loo for item in part]
        flat_b = [item for part in result.leave_one_out_report() for item in part]
        assert len(flat_a) == len(flat_b) == len(readings)
        for index, ((mean_a, var_a), (mean_b, var_b)) in enumerate(
                zip(flat_a, flat_b)):
            assert_close(mean_a, mean_b, f'repartition LOO mean {index}', 1e-8)
            assert_close(var_a, var_b, f'repartition LOO var {index}', 1e-8)


def test_message_size_independent_of_segment_length():
    candidates = (Candidate(1.5, 0.7),)
    sizes = set()
    for count in (8, 16, 32, 64):
        readings = sample_period(seed=7, count=count)
        segments = split(readings, (count // 2,))
        federation = FederatedGP(segments)
        result = federation.calibrate(candidates)
        forward, _ = federation.forward_sweep(result.model)
        backward = result.backward_boundaries
        for message in forward:
            sizes.add((len(message.mean), len(message.covariance),
                       len(message.covariance[0])))
        for message in backward:
            sizes.add((len(message.info_vector), len(message.info_matrix),
                       len(message.info_matrix[0])))
    assert sizes == {(2, 2, 2)}, f'unexpected message shapes: {sizes}'


def test_edge_cases():
    # Single-point segments, including an endpoint with one reading, and a
    # zero-noise reading are all representable.
    readings = sample_period(count=10)
    noisy = tuple(Reading(r.time, r.value, r.noise if i else 0.001)
                  for i, r in enumerate(readings))
    segments = split(noisy, (1, 2, 9))
    candidates = (Candidate(1.1, 0.9), Candidate(2.5, 1.3))
    result = FederatedGP(segments).calibrate(candidates)
    dense = DenseGP.from_segments(segments, result.model)
    dense_loo = dense.leave_one_out()
    flat = 0
    for segment_index, segment in enumerate(result.federation.segments):
        for reading_index in range(len(segment)):
            mean, variance = result.leave_one_out(segment_index,
                                                  reading_index)
            assert_close(mean, dense_loo[flat][0],
                         f'edge LOO mean {flat}', 1e-7)
            assert_close(variance, dense_loo[flat][1],
                         f'edge LOO variance {flat}', 1e-7)
            flat += 1
    assert flat == len(readings)


def test_single_segment_matches_dense():
    readings = sample_period(count=15)
    segment = Segment('only', readings)
    result = FederatedGP((segment,)).calibrate((Candidate(1.4, 0.8),))
    dense = DenseGP.from_segments((segment,), result.model)
    assert_close(result.ranking[0].log_marginal_likelihood,
                 dense.log_marginal_likelihood(), 'single LML', 1e-9)
    for index, reading in enumerate(readings):
        mean, variance = result.leave_one_out(0, index)
        dense_loo = dense.leave_one_out()[index]
        assert_close(mean, dense_loo[0], f'single LOO mean {index}', 1e-7)
        assert_close(variance, dense_loo[1],
                     f'single LOO variance {index}', 1e-7)


def test_rejects_bad_segment_layout():
    good = Reading(1.0, 0.0, 0.01)
    duplicate_time = Reading(1.0, 1.0, 0.01)
    try:
        Segment('bad', (good, duplicate_time))
    except ValueError:
        pass
    else:
        raise AssertionError('non-strict time ordering must be rejected')
    first = Segment('a', (Reading(1.0, 0.0, 0.01), Reading(2.0, 0.0, 0.01)))
    second = Segment('b', (Reading(1.5, 0.0, 0.01),))
    try:
        FederatedGP((first, second))
    except ValueError:
        pass
    else:
        raise AssertionError('overlapping segments must be rejected')


def test_local_data_never_leaves_segment():
    """The forward sweep only exposes means/covariances, never readings."""
    readings = sample_period(count=12)
    segments = split(readings, (6,))
    federation = FederatedGP(segments)
    outbound, _ = federation.forward_sweep(Matern32(1.5, 0.7))
    for message in outbound:
        assert len(message.mean) == 2
        assert len(message.covariance) == 2
        for row in message.covariance:
            assert len(row) == 2
        assert not hasattr(message, 'values')


TESTS = (
    test_stationary_process_noise,
    test_transition_matches_kernel,
    test_marginal_likelihood_matches_dense,
    test_ranking_matches_centralized,
    test_smoothed_predictions_match_dense,
    test_interior_queries_match_dense,
    test_leave_one_out_matches_dense,
    test_repartition_invariance,
    test_edge_cases,
    test_single_segment_matches_dense,
    test_rejects_bad_segment_layout,
    test_message_size_independent_of_segment_length,
    test_local_data_never_leaves_segment,
)


def main():
    for test in TESTS:
        test()
        print(f'PASS {test.__name__}')
    print(f'\nAll {len(TESTS)} federated checks passed.')


if __name__ == '__main__':
    main()

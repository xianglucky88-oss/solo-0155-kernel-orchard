"""Runnable demonstration of federated Matern 3/2 calibration.

The monitoring period is split across three collection endpoints. Each
endpoint keeps its own readings; the coordinator only ever sees two-element
vectors and 2x2 matrices. The script prints the candidate ranking, a
posterior query answered locally, per-reading leave-one-out reports, and a
re-partition check proving the centralized numbers do not move.

Run:

    python3 -B example_fedorchard.py
"""
import json
from math import sin

from fedorchard import (Candidate, DenseGP, FederatedGP, Reading, Segment)


def build_segments(cuts):
    readings = (
        Reading(0.5, 0.42, 0.030), Reading(1.1, 0.91, 0.025),
        Reading(1.8, 1.05, 0.040), Reading(2.4, 0.80, 0.020),
        Reading(3.0, 0.31, 0.035), Reading(3.7, -0.42, 0.030),
        Reading(4.3, -0.84, 0.025), Reading(5.0, -0.96, 0.050),
        Reading(5.8, -0.55, 0.020), Reading(6.5, 0.05, 0.030),
        Reading(7.2, 0.63, 0.035), Reading(8.0, 0.98, 0.025),
        Reading(8.7, 0.79, 0.040), Reading(9.4, 0.20, 0.030),
        Reading(10.2, -0.50, 0.025), Reading(11.0, -0.90, 0.035),
    )
    cuts = (0,) + cuts + (len(readings),)
    return tuple(
        Segment(f'endpoint-{index}', readings[cuts[index]:cuts[index + 1]])
        for index in range(len(cuts) - 1))


def main():
    candidates = (
        Candidate(0.8, 1.0, key='short'),
        Candidate(2.0, 0.8, key='medium'),
        Candidate(5.0, 1.2, key='long'),
    )
    federation = FederatedGP(build_segments((5, 10)))
    result = federation.calibrate(candidates)

    ranking = [
        {'candidate': score.candidate.key,
         'rank': score.rank,
         'log_marginal_likelihood': round(score.log_marginal_likelihood, 10)}
        for score in result.ranking]

    # A query inside endpoint-1's window, answered using all-period data.
    query_time = 6.0
    mean, variance = result.query(1, query_time)
    dense = DenseGP.from_segments(federation.segments, result.model)
    dense_mean, dense_variance = dense.predict(query_time)

    # Leave-one-out report for one endpoint's readings.
    loo = [
        {'time': reading.time,
         'loo_mean': round(mean_value, 8),
         'loo_variance': round(variance_value, 8)}
        for reading, (mean_value, variance_value) in zip(
            federation.segments[0].readings,
            result.leave_one_out_report()[0])]

    # Re-partition the same period; every centralized number must persist.
    re_partitioned = FederatedGP(build_segments((3, 7, 12)))
    re_result = re_partitioned.calibrate(candidates)
    repartition = {
        score.candidate.key: round(score.log_marginal_likelihood, 12)
        for score in re_result.ranking}
    original = {
        score.candidate.key: round(score.log_marginal_likelihood, 12)
        for score in result.ranking}

    payload = {
        'winner': result.winner.key,
        'ranking': ranking,
        'local_query': {
            'time': query_time,
            'federated_mean': round(mean, 12),
            'centralized_mean': round(dense_mean, 12),
            'federated_variance': round(variance, 12),
            'centralized_variance': round(dense_variance, 12),
        },
        'leave_one_out_endpoint_0': loo,
        'repartition_lml': repartition,
        'repartition_matches': repartition == original,
        'message_shape': {
            'forward_vector': 2, 'forward_matrix': [2, 2],
            'backward_vector': 2, 'backward_matrix': [2, 2]},
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()

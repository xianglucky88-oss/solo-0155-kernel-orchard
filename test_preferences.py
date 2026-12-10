"""Numerical checks for Bradley-Terry preference Gaussian-process fitting."""
from math import isclose

from kernelorchard import (Kernel, Preference, PreferenceStore,
                           fit_federated, fit_preferences, joint_preference,
                           query_pairs, win_probability)


def build_records():
    # Latent utility rises from left (low) to right (high) along x.
    records = []
    for left, right in [(-2.0, -1.0), (-1.0, 0.0), (0.0, 1.0),
                        (1.0, 2.0), (-2.0, 0.0), (0.0, 2.0),
                        (2.0, -2.0), (-1.0, 1.0)]:
        # right has the higher utility, so right wins except one upset record.
        records.append(Preference((right,), (left,)))
    return records


def test_smoke_and_ordering():
    model = fit_preferences(build_records(), Kernel((1.0,), family='rbf'))
    strong = win_probability(model, (2.0,), (-2.0,))
    weak = win_probability(model, (-2.0,), (2.0,))
    assert strong.win_probability > 0.5, strong
    assert isclose(strong.win_probability, weak.win_probability) is False
    assert isclose(strong.win_probability, 1.0 - weak.win_probability, abs_tol=1e-12)
    print('ordering/symmetry:', round(strong.win_probability, 6),
          round(weak.win_probability, 6))


def test_partition_invariance():
    records = build_records()
    central = fit_preferences(records, Kernel((1.0,), family='rbf'))
    # Partition A: two stations split by record order.
    station_a = PreferenceStore(1, tuple(records[:4]), 'a')
    station_b = PreferenceStore(1, tuple(records[4:]), 'b')
    split_two = fit_federated([station_a, station_b], Kernel((1.0,), family='rbf'))
    # Partition B: three stations, interleaved records, different coordinate order.
    stations = [PreferenceStore(1, tuple(records[i::3]), f's{i}') for i in range(3)]
    split_three = fit_federated(stations, Kernel((1.0,), family='rbf'))

    pairs = [((2.0,), (-2.0,)), ((0.5,), (-0.5,)), ((3.0,), (0.0,))]
    ref = query_pairs(central, pairs)
    ref_mode = dict(zip(central.coordinates, central.mode))
    for label, model in [('two-station', split_two), ('three-station', split_three)]:
        # Coordinates may be indexed in a different order, so compare the mode
        # attached to each physical location rather than by vector position.
        got_mode = dict(zip(model.coordinates, model.mode))
        assert set(got_mode) == set(ref_mode), label
        for location, value in ref_mode.items():
            assert isclose(value, got_mode[location], rel_tol=1e-9, abs_tol=1e-10), label
        got = query_pairs(model, pairs)
        for r, g in zip(ref, got):
            assert isclose(r.win_probability, g.win_probability, abs_tol=1e-12), (label, r, g)
            assert isclose(r.margin_variance, g.margin_variance, abs_tol=1e-12), label
        assert isclose(central.log_evidence, model.log_evidence, rel_tol=1e-9), label
    print('partition invariance: central = 2 stations = 3 stations')
    print('  win probs:', [round(x.win_probability, 9) for x in ref])
    print('  evidence:', round(central.log_evidence, 9))


def test_joint_consistency():
    model = fit_preferences(build_records(), Kernel((1.0,), family='matern32'))
    means, covariance = joint_preference(model, [(0.0,), (1.0,)])
    assert isclose(covariance[0][1], covariance[1][0])
    single = win_probability(model, (0.0,), (1.0,))
    margin_v = covariance[0][0] + covariance[1][1] - 2 * covariance[0][1]
    assert isclose(single.margin_variance, margin_v, abs_tol=1e-12)
    assert covariance[0][0] >= 0 and covariance[1][1] >= 0
    print('joint covariance symmetric and consistent:', covariance)


def test_spatial_smoothing():
    records = [Preference((0.0,), (-1.0,)), Preference((1.0,), (0.0,))]
    model = fit_preferences(records, Kernel((0.5,), family='rbf'))
    near = win_probability(model, (0.6,), (0.4,))
    far = win_probability(model, (3.0,), (-3.0,))
    # With little evidence, an unseen close pair is near 50/50.
    assert 0.2 < near.win_probability < 0.8, near
    assert 0.0 < far.win_probability < 1.0
    print('close unseen pair near even:', round(near.win_probability, 6))


def test_validation():
    kernel = Kernel((1.0,),)
    try:
        fit_preferences([], kernel)
    except ValueError:
        pass
    else:
        raise AssertionError('empty preferences accepted')
    bad = Preference((0.0,), (1.0,))
    try:
        fit_preferences([bad], Kernel((1.0, 2.0)))
    except ValueError:
        pass
    else:
        raise AssertionError('dimension mismatch accepted')
    try:
        win_probability(fit_preferences([bad], kernel), (0.0, 0.0), (1.0, 1.0))
    except ValueError:
        pass
    else:
        raise AssertionError('query dimension mismatch accepted')
    print('validation rejects empty data and dimension mismatches')


if __name__ == '__main__':
    test_smoke_and_ordering()
    test_partition_invariance()
    test_joint_consistency()
    test_spatial_smoothing()
    test_validation()
    print('ALL PREFERENCE TESTS PASSED')

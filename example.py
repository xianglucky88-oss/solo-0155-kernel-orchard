"""Reference workflows for spatial experiment design."""
from math import isclose
import json
import sys

from kernelorchard import (Acquisition, Campaign, Candidate, Dataset, Kernel, Observation,
                           Trend, calibrate, confidence_interval, contrast, fit, joint_prediction,
                           leave_one_out, log_likelihood, predict, select_batch)


def one_point():
    model = fit(Dataset(1, [Observation((0,), 2, 0.25)]), Kernel((1,), family='rbf'))
    estimate = predict(model, (0,))
    assert isclose(estimate.mean, 1.6) and isclose(estimate.variance, 0.2)
    try:
        predict(model, (0,), observation_noise=-1)
    except ValueError:
        return [estimate.mean, estimate.variance]
    raise AssertionError('negative observation variance was accepted')


def duplicate_noise():
    repeated = Dataset(1, [Observation((0,), 1, 0), Observation((0,), 1, 0)])
    model = fit(repeated, Kernel((1,)))
    assert 0 < model.jitter <= 1e-5 and predict(model, (0,)).variance < 1e-9
    try:
        fit(repeated, Kernel((1,)), max_jitter=0)
    except ValueError:
        return model.jitter
    raise AssertionError('singular system passed zero-jitter fit')


def multidimension():
    model = fit(Dataset(2, [Observation((0, 0), 1, 0.01)]), Kernel((1, 3), family='matern52'))
    near = predict(model, (0, 1))
    far = predict(model, (1, 0))
    assert near.mean > far.mean and near.variance < far.variance
    return [near.variance, far.variance]


def joint():
    model = fit(Dataset(1, [Observation((0,), 1)]), Kernel((1,)))
    means, matrix = joint_prediction(model, [(-1,), (1,)])
    assert isclose(means[0], means[1]) and matrix[0][1] == matrix[1][0]
    assert isclose(matrix[0][0], predict(model, (-1,)).variance)
    return matrix


def calibration():
    data = Dataset(1, [Observation((i,), 2.0 + 0.1 * i, 0.001) for i in range(4)])
    result = calibrate(data, [Kernel((1,)), Kernel((3,)), Kernel((0.25,))], normalize=True)
    assert result.scores[result.winner] == max(result.scores)
    assert isclose(log_likelihood(result.model), max(result.scores))
    return [result.winner, result.scores]


def leave_out():
    rows = [Observation((i,), float(i * i), .2) for i in range(4)]
    kernel = Kernel((1.5,))
    model = fit(Dataset(1, rows), kernel)
    estimates = leave_one_out(model)
    for i, row in enumerate(rows):
        other = fit(Dataset(1, rows[:i] + rows[i + 1:]), kernel)
        reference = predict(other, row.location, observation_noise=row.noise)
        assert isclose(reference.mean, estimates[i].mean, abs_tol=1e-12)
        assert isclose(reference.variance, estimates[i].variance, abs_tol=1e-12)
    return [e.mean for e in estimates]


def interval():
    data = Dataset(1, [Observation((0,), 100, 2), Observation((1,), 105, 2)])
    model = fit(data, Kernel((1,)), normalize=True)
    low, high = confidence_interval(model, (0.4,))
    noisy_low, noisy_high = confidence_interval(model, (0.4,), observation_noise=2)
    difference = contrast(model, model, (0.4,))
    assert noisy_low < low < high < noisy_high and difference.uncertainty_ratio == 1
    return [low, high, noisy_low, noisy_high]


def proposed_batch():
    model = fit(Dataset(1, [Observation((0,), 0, .1)]), Kernel((1,)))
    pool = [Candidate('far', (4,), 2), Candidate('almost', (3.9,), 2), Candidate('left', (-2,), 1)]
    selected = select_batch(model, pool, limit=3, budget=3, acquisition=Acquisition('variance'), minimum_distance=0.3)
    keys = tuple(s.candidate.key for s in selected)
    assert 'left' in keys and len(keys) == 2 and sum(s.candidate.cost for s in selected) == 3
    return keys


def acquisition_modes():
    model = fit(Dataset(1, [Observation((0,), -3, .01)]), Kernel((1,)))
    pool = [Candidate('east', (2,), 2), Candidate('west', (-2,), 2)]
    choices = {kind: select_batch(model, pool, limit=1, budget=2, acquisition=Acquisition(kind, .5))
               for kind in ('ei', 'pi', 'ucb', 'variance')}
    assert all(rows[0].candidate.key == 'east' for rows in choices.values())
    return {kind: rows[0].utility for kind, rows in choices.items()}


def campaign_receipt():
    model = fit(Dataset(1), Kernel((1,)))
    campaign = Campaign(model)
    pool = [Candidate('one', (3,), 1)]
    expired = campaign.propose(pool, limit=1, budget=1)
    campaign.cancel(expired)
    active = campaign.propose(pool, limit=1, budget=1)
    for item, values in [(expired, {'one': 2}), (active, {})]:
        try:
            campaign.accept(item, values)
        except ValueError:
            assert campaign.revision == 0 and campaign.model is model
        else:
            raise AssertionError('invalid proposal was accepted')
    assert campaign.accept(active, {'one': 2}).data.records[0].value == 2
    assert campaign.revision == 1
    return campaign.revision


def background_trend():
    wiggle = (0.3, -0.2, 0.25, -0.15, 0.1, -0.05)
    rows = [Observation((float(i),), 3.0 + 0.5 * i + wiggle[i], 0.02) for i in range(6)]
    data = Dataset(1, rows)
    trend = Trend.linear(1)
    candidates = [Kernel((0.5,)), Kernel((1.5,)), Kernel((4.0,))]
    result = calibrate(data, candidates, trend=trend)
    scored = [s for s in result.scores if s is not None]
    assert result.scores[result.winner] == max(scored)
    assert isclose(log_likelihood(result.model), result.scores[result.winner])
    model, kernel = result.model, candidates[result.winner]

    estimate = predict(model, (2.5,))
    means, matrix = joint_prediction(model, [(1.5,), (2.5,)])
    assert isclose(means[0], predict(model, (1.5,)).mean)
    assert isclose(means[1], estimate.mean)
    assert isclose(matrix[0][0], predict(model, (1.5,)).variance)
    assert isclose(matrix[1][1], estimate.variance)
    assert estimate.variance > predict(fit(data, kernel), (2.5,)).variance

    def same_scores(left, right):
        return all((a is None) == (b is None) and (a is None or isclose(a, b, abs_tol=1e-9))
                   for a, b in zip(left, right))

    rewritten = Trend((lambda location: 1.0, lambda location: 2.0 * location[0] - 1.0))
    again = calibrate(data, candidates, trend=rewritten)
    assert again.winner == result.winner and same_scores(result.scores, again.scores)
    reestimated = predict(again.model, (2.5,))
    assert isclose(reestimated.mean, estimate.mean, abs_tol=1e-9)
    assert isclose(reestimated.variance, estimate.variance, abs_tol=1e-9)

    offset = lambda location: 1.25 - 0.75 * location[0]
    shifted = Dataset(1, [Observation(r.location, r.value + offset(r.location), r.noise)
                          for r in rows])
    moved = calibrate(shifted, candidates, trend=trend)
    assert moved.winner == result.winner and same_scores(result.scores, moved.scores)
    moved_estimate = predict(moved.model, (2.5,))
    assert isclose(moved_estimate.mean, estimate.mean + offset((2.5,)), abs_tol=1e-9)
    assert isclose(moved_estimate.variance, estimate.variance, abs_tol=1e-12)
    _, moved_matrix = joint_prediction(moved.model, [(1.5,), (2.5,)])
    assert all(isclose(a, b, abs_tol=1e-12) for ra, rb in zip(matrix, moved_matrix)
               for a, b in zip(ra, rb))

    estimates = leave_one_out(model)
    assert len(estimates) == len(rows) and all(e is not None for e in estimates)
    for i, row in enumerate(rows):
        rest = fit(Dataset(1, rows[:i] + rows[i + 1:]), kernel, trend=trend)
        reference = predict(rest, row.location, observation_noise=row.noise)
        assert isclose(reference.mean, estimates[i].mean, abs_tol=1e-9)
        assert isclose(reference.variance, estimates[i].variance, abs_tol=1e-9)
    for row, kept, moved_estimate in zip(rows, estimates, leave_one_out(moved.model)):
        assert isclose(moved_estimate.mean, kept.mean + offset(row.location), abs_tol=1e-9)
        assert isclose(moved_estimate.variance, kept.variance, abs_tol=1e-9)

    mixed_rows = [Observation((0.0,), 1.0, 0.1), Observation((0.0,), 1.2, 0.1),
                  Observation((1.0,), 2.0, 0.1)]
    mixed = leave_one_out(fit(Dataset(1, mixed_rows), Kernel((1.0,)), trend=trend))
    assert mixed[0] is not None and mixed[1] is not None and mixed[2] is None
    rest = fit(Dataset(1, mixed_rows[1:]), Kernel((1.0,)), trend=trend)
    reference = predict(rest, (0.0,), observation_noise=0.1)
    assert isclose(reference.mean, mixed[0].mean, abs_tol=1e-9)
    assert isclose(reference.variance, mixed[0].variance, abs_tol=1e-9)
    pair_rows = [Observation((0.0,), 1.0, 0.1), Observation((1.0,), 2.0, 0.1)]
    pair = leave_one_out(fit(Dataset(1, pair_rows), Kernel((1.0,)), trend=trend))
    assert pair == (None, None)
    drift = Dataset(1, [Observation((float(i),), 0.9 * i + (0.4 if i % 2 else -0.4), 0.05)
                        for i in range(8)])
    pool = [Kernel((0.6,)), Kernel((2.0,)), Kernel((6.0,))]
    plain_winner = calibrate(drift, pool).winner
    trend_winner = calibrate(drift, pool, trend=trend).winner
    assert plain_winner != trend_winner
    report = lambda entries: [None if e is None else [e.mean, e.variance] for e in entries]
    return {'winner': result.winner, 'restricted_scores': result.scores,
            'estimate': [estimate.mean, estimate.variance], 'joint': matrix,
            'leave_one_out': report(estimates), 'mixed_leave_one_out': report(mixed),
            'pair_leave_one_out': report(pair),
            'winner_change': [plain_winner, trend_winner]}


WORKFLOWS = {work.__name__: work for work in (one_point, duplicate_noise, multidimension, joint,
    calibration, leave_out, interval, proposed_batch, acquisition_modes, campaign_receipt,
    background_trend)}

if __name__ == '__main__':
    selected = sys.argv[1:] or WORKFLOWS
    print(json.dumps({name: WORKFLOWS[name]() for name in selected}, allow_nan=False))

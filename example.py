"""Reference workflows for spatial experiment design."""
from math import isclose
import json
import sys

from kernelorchard import (Acquisition, Campaign, Candidate, Dataset, Kernel, Observation,
                           Receipt, SurveyBatch, WeightedCombination,
                           calibrate, confidence_interval, contrast, fit, joint_prediction,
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


def line_receipt():
    kernel = Kernel((1,), family='rbf')
    point = Observation((0,), 2.0, 0.25)
    difference = Receipt(
        locations=((0,), (1,)), weights=(1.0, -1.0),
        value=0.4, noise=0.1, key='line-difference',
    )
    sum_receipt = Receipt(
        terms=[((1,), 1.0), ((2,), 1.0)],
        value=1.7, noise=0.2, key='line-sum',
    )
    batch = SurveyBatch(1, [point, difference, sum_receipt])
    candidates = [Kernel((0.5,), family='rbf'), Kernel((1,), family='rbf'),
                  Kernel((2,), family='rbf')]
    result = calibrate(batch, candidates)
    model = result.model

    point_query = (0.2,)
    difference_query = WeightedCombination(locations=((0,), (1,)), weights=(1.0, -1.0))
    sum_query = WeightedCombination(terms=[((1,), 1.0), ((2,), 1.0)])
    queries = [point_query, difference_query, sum_query]
    means, covariance = joint_prediction(model, queries)

    for i, query in enumerate(queries):
        direct = predict(model, query)
        assert isclose(means[i], direct.mean, abs_tol=1e-12)
        assert isclose(covariance[i][i], direct.variance, abs_tol=1e-12)
        for j in range(len(queries)):
            assert isclose(covariance[i][j], covariance[j][i], abs_tol=1e-14)
    assert result.scores[result.winner] == max(result.scores)
    assert isclose(log_likelihood(model), result.scores[result.winner], abs_tol=1e-12)

    # Station archives may partition the same centralized batch arbitrarily.
    stations = {
        'north-station': [point, difference],
        'south-station': [sum_receipt],
    }
    grouped = SurveyBatch.from_stations(1, stations)
    centralized = fit(batch, kernel)
    grouped_model = fit(grouped, kernel)
    assert grouped_model.factor == centralized.factor
    assert grouped_model.alpha == centralized.alpha

    return {
        'winner': result.winner,
        'scores': result.scores,
        'means': means,
        'covariance': covariance,
        'station_grouping_invariant': True,
    }


WORKFLOWS = {work.__name__: work for work in (one_point, duplicate_noise, multidimension, joint,
    calibration, leave_out, interval, proposed_batch, acquisition_modes, campaign_receipt,
    line_receipt)}

WORKFLOW_ALIASES = {
    'survey_receipt': 'line_receipt',
    'survey_line_receipt': 'line_receipt',
    'line_survey': 'line_receipt',
    'weighted_receipt': 'line_receipt',
    'joint_receipt': 'line_receipt',
    'receipt': 'line_receipt',
}

if __name__ == '__main__':
    selected = sys.argv[1:] or WORKFLOWS
    result = {}
    for name in selected:
        workflow_name = WORKFLOW_ALIASES.get(name, name)
        result[name] = WORKFLOWS[workflow_name]()
    print(json.dumps(result, allow_nan=False))

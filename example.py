"""Reference workflows for spatial experiment design."""
from math import cos, isclose, sin
import json
import sys

from kernelorchard import (COARSE, FINE, Acquisition, Campaign, Candidate, Dataset,
                           FiniteKernel, Kernel, MultiFidelityDataset, MultiFidelityKernel,
                           MultiFidelityObservation, Observation, Station,
                           calibrate, calibrate_multifidelity, confidence_interval,
                           contrast, federated_calibrate, fine_joint, fine_predict, fit,
                           joint_prediction, leave_one_out, local_statistics,
                           log_likelihood, predict, select_batch)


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


def _two_fidelity_kernel(rho=1.4):
    anchors = ((-2.5,), (-1.0,), (0.5,), (2.0,))
    coarse = FiniteKernel(Kernel((1.2,), family='matern32'), anchors, variance=1.0)
    fine = FiniteKernel(Kernel((0.8,), family='rbf'), anchors, variance=0.4)
    return MultiFidelityKernel(coarse, fine, rho=rho)


def _two_fidelity_records():
    records = []
    for i in range(24):
        x = -3.0 + 6.0 * i / 23
        records.append(MultiFidelityObservation((x,), sin(x) + 0.15 * cos(2 * x),
                                                0.05 + 0.002 * (i % 3), COARSE))
    for i in range(6):
        x = -2.4 + 4.8 * i / 5
        records.append(MultiFidelityObservation((x,), 1.4 * sin(x) + 0.21 * cos(2 * x),
                                                0.01 + 0.003 * (i % 2), FINE))
    return records


def multifidelity_joint():
    """Coarse and fine readings are pooled through one joint marginal model."""
    kernel = _two_fidelity_kernel()
    dataset = MultiFidelityDataset(1, _two_fidelity_records())
    result = calibrate_multifidelity(dataset, [kernel])
    fit = result.fit
    mean, variance = fine_predict(fit, (0.3,))
    means, matrix = fine_joint(fit, [(-1.0,), (0.3,), (1.6,)])
    assert isclose(matrix[1][1], fine_predict(fit, (0.3,))[1], abs_tol=1e-12)
    assert isclose(means[1], mean, abs_tol=1e-12) and variance > 0
    # The fine response borrows the shared coarse trend: variance below prior.
    assert variance < kernel.fine.variance + kernel.rho ** 2 * kernel.coarse.variance
    return {'fine_mean': mean, 'fine_variance': variance,
            'joint_diagonal': [matrix[i][i] for i in range(3)],
            'cross_covariance': matrix[0][1]}


def federated_stations():
    """Station summaries re-partition to the same centralized calibration."""
    kernel = _two_fidelity_kernel()
    records = _two_fidelity_records()
    split = len(records) // 2
    stations_three = [
        Station('north', MultiFidelityDataset(1, records[:split])),
        Station('south', MultiFidelityDataset(1, records[split:])),
    ]
    stations_two = [
        Station('even', MultiFidelityDataset(1, records[0::2])),
        Station('odd', MultiFidelityDataset(1, records[1::2])),
    ]
    first = federated_calibrate(stations_three, [kernel])
    second = federated_calibrate(stations_two, [kernel])
    assert isclose(first.fit.log_likelihood, second.fit.log_likelihood, abs_tol=1e-10)
    mean_first, _ = fine_predict(first.fit, (0.3,))
    mean_second, _ = fine_predict(second.fit, (0.3,))
    assert isclose(mean_first, mean_second, abs_tol=1e-10)
    # Exchange size stays fixed while the reading count grows.
    small = local_statistics(MultiFidelityDataset(1, records[:6]), kernel)
    large = local_statistics(MultiFidelityDataset(1, records), kernel)
    assert small.rank == large.rank == kernel.rank
    return {'log_likelihood': first.fit.log_likelihood,
            'feature_rank': kernel.rank,
            'readings': len(records),
            'exchanged_gram_shape': [large.rank, large.rank]}


def multifidelity_ranking():
    """Candidates with different coupling strengths rank on joint likelihood."""
    records = _two_fidelity_records()
    dataset = MultiFidelityDataset(1, records)
    candidates = [_two_fidelity_kernel(rho=rho) for rho in (0.6, 1.4, 2.5)]
    result = calibrate_multifidelity(dataset, candidates)
    scores = [score for score in result.scores if score is not None]
    assert result.scores[result.winner] == max(scores)
    return {'winner': result.winner, 'scores': list(result.scores)}


WORKFLOWS = {work.__name__: work for work in (one_point, duplicate_noise, multidimension, joint,
    calibration, leave_out, interval, proposed_batch, acquisition_modes, campaign_receipt,
    multifidelity_joint, federated_stations, multifidelity_ranking)}

if __name__ == '__main__':
    selected = sys.argv[1:] or WORKFLOWS
    print(json.dumps({name: WORKFLOWS[name]() for name in selected}, allow_nan=False))

"""Independent numerical checks for the two-fidelity federated GP."""
import math
import random

from kernelorchard import (COARSE, FINE, FiniteKernel, Kernel, MultiFidelityDataset,
                           MultiFidelityKernel, MultiFidelityObservation, Station,
                           aggregate, federated_calibrate, fine_joint, fine_predict,
                           fit_multifidelity, local_statistics, pooled_summary)
from kernelorchard.cholesky import cholesky
from kernelorchard.triangular import lower_solve, transpose_solve


def dense_reference(dataset, kernel):
    phi, (n_c, n_f) = kernel_design(dataset, kernel)
    n = len(phi)
    rank = kernel.rank
    records = ordered(dataset)
    noise = [r.noise for r in records]
    values = [r.value for r in records]
    cov = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            cov[i][j] = sum(phi[i][q] * phi[j][q] for q in range(rank))
            if i == j:
                cov[i][j] += noise[i]
    factor = cholesky(tuple(map(tuple, cov)))
    alpha = transpose_solve(factor, lower_solve(factor, tuple(values)))
    projected = lower_solve(factor, tuple(values))
    log_det = 2.0 * sum(math.log(factor[i][i]) for i in range(n))
    ll = -0.5 * (sum(x * x for x in projected) + log_det + n * math.log(2 * math.pi))
    # Posterior weight mean and covariance from the dense y-space solution:
    # m = Phi^T alpha ; Cov(w) = I - Phi^T K_y^-1 Phi.
    mean_w = tuple(sum(phi[t][q] * alpha[t] for t in range(n)) for q in range(rank))
    solve_phi = [transpose_solve(factor, lower_solve(factor, tuple(phi[t][q] for t in range(n))))
                 for q in range(rank)]
    cov_w = [[(1.0 if q == s else 0.0)
              - sum(phi[t][q] * solve_phi[s][t] for t in range(n))
              for s in range(rank)] for q in range(rank)]
    return ll, mean_w, tuple(map(tuple, cov_w)), phi


def kernel_design(dataset, kernel):
    from kernelorchard.mf_matrices import design_matrix
    return design_matrix(dataset, kernel)


def ordered(dataset):
    coarse = tuple(r for r in dataset.records if r.fidelity == COARSE)
    fine = tuple(r for r in dataset.records if r.fidelity == FINE)
    return coarse + fine


def make_dataset(seed, n_coarse, n_fine):
    rng = random.Random(seed)
    records = []
    for i in range(n_coarse):
        x = rng.uniform(-3, 3)
        records.append(MultiFidelityObservation((x,), math.sin(x) + rng.gauss(0, 0.2),
                                                0.04 + 0.01 * (i % 3), COARSE))
    for i in range(n_fine):
        x = rng.uniform(-3, 3)
        records.append(MultiFidelityObservation((x,), 1.5 * math.sin(x) + rng.gauss(0, 0.1),
                                                0.01 + 0.005 * (i % 2), FINE))
    return MultiFidelityDataset(1, records)


def build_kernel(rho=1.5):
    base_c = Kernel((1.2,), variance=1.0, family='matern32')
    base_f = Kernel((0.8,), variance=0.5, family='rbf')
    anchors = tuple((x,) for x in (-2.5, -1.0, 0.5, 2.0))
    coarse = FiniteKernel(base_c, anchors, variance=1.0)
    fine = FiniteKernel(base_f, anchors, variance=0.5)
    return MultiFidelityKernel(coarse, fine, rho=rho)


def test_likelihood_and_posterior_match_dense():
    dataset = make_dataset(7, 20, 8)
    kernel = build_kernel()
    summary = pooled_summary(dataset, kernel)
    fit = fit_multifidelity(summary, kernel)
    ll_ref, mean_ref, cov_ref, phi = dense_reference(dataset, kernel)
    assert math.isclose(fit.log_likelihood, ll_ref, rel_tol=1e-12, abs_tol=1e-10), \
        (fit.log_likelihood, ll_ref)
    assert all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-10)
               for a, b in zip(fit.weight_mean, mean_ref))
    cov = fit.weight_covariance()
    assert all(math.isclose(cov[q][s], cov_ref[q][s], rel_tol=1e-12, abs_tol=1e-10)
               for q in range(kernel.rank) for s in range(kernel.rank))
    # Fine prediction mean/variance at a query against a direct weight product.
    query = (0.7,)
    mean, variance = fine_predict(fit, query)
    feature = kernel.fine_feature(query)
    mean_ref2 = sum(w * x for w, x in zip(mean_ref, feature))
    var_ref2 = sum(feature[q] * cov_ref[q][s] * feature[s]
                   for q in range(kernel.rank) for s in range(kernel.rank))
    assert math.isclose(mean, mean_ref2, abs_tol=1e-12)
    assert math.isclose(variance, var_ref2, abs_tol=1e-12) and variance > 0
    print('PASS likelihood + posterior + fine prediction match dense reference')


def test_joint_diagonal_matches_single():
    dataset = make_dataset(3, 15, 6)
    kernel = build_kernel()
    fit = fit_multifidelity(pooled_summary(dataset, kernel), kernel)
    queries = [(x,) for x in (-1.5, 0.0, 1.2, 2.6)]
    means, matrix = fine_joint(fit, queries)
    for i, query in enumerate(queries):
        single_mean, single_var = fine_predict(fit, query)
        assert math.isclose(means[i], single_mean, abs_tol=1e-12)
        assert math.isclose(matrix[i][i], single_var, abs_tol=1e-12)
    assert all(matrix[i][j] == matrix[j][i] for i in range(len(queries))
               for j in range(len(queries)))
    print('PASS joint covariance diagonal equals single-point variance')


def test_repartition_invariant():
    dataset = make_dataset(11, 30, 10)
    kernel = build_kernel()
    records = dataset.records
    # Partition A: three stations by index thirds.
    stations_a = [
        Station('a1', MultiFidelityDataset(1, records[:13])),
        Station('a2', MultiFidelityDataset(1, records[13:27])),
        Station('a3', MultiFidelityDataset(1, records[27:])),
    ]
    # Partition B: two stations by parity.
    stations_b = [
        Station('b1', MultiFidelityDataset(1, records[0::2])),
        Station('b2', MultiFidelityDataset(1, records[1::2])),
    ]
    agg_a = aggregate([s.summarize(kernel) for s in stations_a])
    agg_b = aggregate([s.summarize(kernel) for s in stations_b])
    agg_pool = pooled_summary(dataset, kernel)
    for agg in (agg_a, agg_b):
        assert agg.rank == agg_pool.rank
        assert agg.count == agg_pool.count
        assert math.isclose(agg.quadratic, agg_pool.quadratic, abs_tol=1e-10)
        assert math.isclose(agg.log_det_r, agg_pool.log_det_r, abs_tol=1e-10)
        assert all(math.isclose(agg.cross[q], agg_pool.cross[q], abs_tol=1e-10)
                   for q in range(agg.rank))
        assert all(math.isclose(agg.gram[q][s], agg_pool.gram[q][s], abs_tol=1e-10)
                   for q in range(agg.rank) for s in range(agg.rank))
    fit_a = fit_multifidelity(agg_a, kernel)
    fit_b = fit_multifidelity(agg_b, kernel)
    assert math.isclose(fit_a.log_likelihood, fit_b.log_likelihood, abs_tol=1e-10)
    print('PASS re-partitioning yields identical centralized calibration')


def test_exchange_size_constant():
    kernel = build_kernel()
    shapes = set()
    for n in (10, 40, 160):
        dataset = make_dataset(5, n, n // 4)
        summary = local_statistics(dataset, kernel)
        shapes.add((summary.rank, len(summary.gram), len(summary.gram[0]), len(summary.cross)))
    assert len(shapes) == 1, shapes
    rank = next(iter(shapes))[0]
    assert rank == kernel.rank
    print(f'PASS exchanged gram/cross size fixed at rank {rank} regardless of reading count')


def test_calibration_ranking():
    dataset = make_dataset(9, 25, 9)
    candidates = [build_kernel(rho=rho) for rho in (0.5, 1.5, 3.0)]
    stations = [Station('only', dataset)]
    result = federated_calibrate(stations, candidates)
    valid_scores = [s for s in result.scores if s is not None]
    assert result.scores[result.winner] == max(valid_scores)
    # Winner likelihood agrees with a direct pooled fit.
    direct = fit_multifidelity(pooled_summary(dataset, candidates[result.winner]),
                               candidates[result.winner])
    assert math.isclose(direct.log_likelihood, result.fit.log_likelihood, abs_tol=1e-12)
    mean, _ = fine_predict(result.fit, (0.3,))
    assert math.isfinite(mean)
    print(f'PASS federated calibration ranks {len(candidates)} candidates, winner={result.winner}')


def test_positive_noise_required():
    try:
        MultiFidelityObservation((0,), 1.0, 0.0, COARSE)
    except ValueError:
        pass
    else:
        raise AssertionError('zero noise was accepted')
    try:
        MultiFidelityObservation((0,), 1.0, -0.1, FINE)
    except ValueError:
        print('PASS non-positive measurement variance rejected')
        return
    raise AssertionError('negative noise was accepted')


def test_cross_fidelity_covariance_structure():
    kernel = build_kernel(rho=2.0)
    # Fine variance at a point equals rho^2 k_c + k_f from the feature split.
    x = (0.4,)
    kc = kernel.coarse_covariance(x, x)
    kf = kernel.fine_covariance(x, x)
    expected = 4.0 * kc + kernel.fine(x, x)
    assert math.isclose(kf, expected, abs_tol=1e-12)
    assert math.isclose(kernel.cross_covariance(x, x), 2.0 * kc, abs_tol=1e-12)
    print('PASS fine latent = rho*coarse + independent deviation covariance structure')


if __name__ == '__main__':
    test_positive_noise_required()
    test_cross_fidelity_covariance_structure()
    test_likelihood_and_posterior_match_dense()
    test_joint_diagonal_matches_single()
    test_repartition_invariant()
    test_exchange_size_constant()
    test_calibration_ranking()
    print('\nAll multi-fidelity federated checks passed.')

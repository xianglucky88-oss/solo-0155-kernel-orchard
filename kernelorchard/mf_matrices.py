from .mf_observation import COARSE, FINE


def _ordered(records):
    coarse = tuple(r for r in records if r.fidelity == COARSE)
    fine = tuple(r for r in records if r.fidelity == FINE)
    return coarse, fine


def counts(dataset):
    coarse, fine = _ordered(dataset.records)
    return len(coarse), len(fine)


def design_matrix(dataset, kernel):
    """Fixed-column design matrix Phi with rows ordered coarse then fine.

    Coarse rows contribute the coarse feature block; fine rows contribute
    ``(rho * phi_c, phi_f)`` so that Phi Phi^T reproduces the joint latent
    covariance. Column count equals the fixed feature rank of the kernel.
    """
    if dataset.dimension != kernel.dimension:
        raise ValueError('dataset and kernel dimensions differ')
    coarse, fine = _ordered(dataset.records)
    rows = []
    for record in coarse:
        feature = kernel.coarse_feature(record.location)
        rows.append(feature + tuple(0.0 for _ in range(kernel.fine.rank)))
    for record in fine:
        rows.append(kernel.fine_feature(record.location))
    return tuple(map(tuple, rows)), (len(coarse), len(fine))


def noise_diagonal(dataset):
    coarse, fine = _ordered(dataset.records)
    return tuple(r.noise for r in (coarse + fine))


def values(dataset):
    coarse, fine = _ordered(dataset.records)
    return tuple(r.value for r in (coarse + fine))

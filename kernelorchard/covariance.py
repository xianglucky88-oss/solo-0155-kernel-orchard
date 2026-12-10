from .batch import record_terms
from .linear_gp import functional_kernel
from .observation import Observation


def training_covariance(dataset, kernel, scaling):
    records = dataset.records
    matrix = [[0.0] * len(records) for _ in records]

    # Keep the original bit-for-bit path for ordinary point-only datasets.
    if all(isinstance(record, Observation) for record in records):
        for i, a in enumerate(records):
            for j, b in enumerate(records[:i + 1]):
                entry = kernel(a.location, b.location)
                if i == j:
                    entry += scaling.noise(a.noise)
                matrix[i][j] = matrix[j][i] = entry
        return tuple(map(tuple, matrix))

    for i, record_a in enumerate(records):
        terms_a = record_terms(record_a)
        for j, record_b in enumerate(records[:i + 1]):
            entry = functional_kernel(terms_a, record_terms(record_b), kernel)
            if i == j:
                entry += scaling.noise(record_a.noise)
            matrix[i][j] = matrix[j][i] = entry
    return tuple(map(tuple, matrix))


def cross_covariance(dataset, kernel, location):
    records = dataset.records
    if all(isinstance(record, Observation) for record in records):
        return tuple(kernel(record.location, location) for record in records)
    query_terms = ((location, 1.0),)
    return tuple(
        functional_kernel(record_terms(record), query_terms, kernel)
        for record in records
    )

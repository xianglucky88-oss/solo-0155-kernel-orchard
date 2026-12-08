def training_covariance(dataset, kernel, scaling):
    records = dataset.records
    matrix = [[0.0] * len(records) for _ in records]
    for i, a in enumerate(records):
        for j, b in enumerate(records[:i + 1]):
            entry = kernel(a.location, b.location)
            if i == j:
                entry += scaling.noise(a.noise)
            matrix[i][j] = matrix[j][i] = entry
    return tuple(map(tuple, matrix))


def cross_covariance(dataset, kernel, location):
    return tuple(kernel(r.location, location) for r in dataset.records)

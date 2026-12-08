from math import fsum, isfinite, sqrt


class NotPositiveDefinite(ValueError):
    pass


def cholesky(matrix, diagonal_shift=0.0):
    lower = [[0.0] * len(matrix) for _ in matrix]
    for i, row in enumerate(matrix):
        for j in range(i + 1):
            remainder = row[j] - fsum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                pivot = remainder + diagonal_shift
                if not isfinite(pivot) or pivot <= 0:
                    raise NotPositiveDefinite(f'invalid pivot at row {i}')
                lower[i][i] = sqrt(pivot)
            else:
                lower[i][j] = remainder / lower[j][j]
    return tuple(map(tuple, lower))

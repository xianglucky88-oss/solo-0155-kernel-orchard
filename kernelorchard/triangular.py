from math import fsum


def lower_solve(lower, rhs):
    result = []
    for i, (row, value) in enumerate(zip(lower, rhs, strict=True)):
        remainder = value - fsum(row[j] * result[j] for j in range(i))
        result.append(remainder / row[i])
    return tuple(result)


def transpose_solve(lower, rhs):
    n = len(lower)
    if len(rhs) != n:
        raise ValueError('right-hand side size mismatch')
    result = [0.0] * n
    for i in reversed(range(n)):
        rest = fsum(lower[j][i] * result[j] for j in range(i + 1, n))
        result[i] = (rhs[i] - rest) / lower[i][i]
    return tuple(result)

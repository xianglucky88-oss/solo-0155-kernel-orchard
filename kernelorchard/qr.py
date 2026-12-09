"""Thin QR factorization for tall trend design matrices."""
from math import fsum, sqrt


def qr(matrix):
    """Factor row-shaped matrix into (q, r) with orthonormal q columns.

    Uses modified Gram-Schmidt with a reorthogonalization pass so the factors
    depend only on the spanned column space. A zero diagonal entry in r marks
    a rank-deficient column.
    """
    rows = [tuple(map(float, row)) for row in matrix]
    n = len(rows)
    m = len(rows[0]) if rows else 0
    columns = [[row[j] for row in rows] for j in range(m)]
    q_columns = []
    r = [[0.0] * m for _ in range(m)]
    for j in range(m):
        v = columns[j]
        for _ in range(2):
            for i, qi in enumerate(q_columns):
                t = fsum(a * b for a, b in zip(qi, v))
                r[i][j] += t
                v = [a - t * b for a, b in zip(v, qi)]
        norm = sqrt(fsum(a * a for a in v))
        r[j][j] = norm
        q_columns.append(tuple(a / norm for a in v) if norm else tuple(0.0 for _ in v))
    q = tuple(tuple(column[i] for column in q_columns) for i in range(n))
    return q, tuple(map(tuple, r))

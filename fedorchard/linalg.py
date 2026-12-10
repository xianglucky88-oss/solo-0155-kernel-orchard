"""Small dense linear algebra used by the federated state-space solver.

Everything here is deliberately dimension-generic so the same routines back
both the two-dimensional Kalman messages and the dense Gaussian-process
reference used in the acceptance checks.
"""
from math import fsum, isfinite, sqrt


def identity(size):
    return tuple(tuple(1.0 if i == j else 0.0 for j in range(size)) for i in range(size))


def zeros(size):
    return tuple(tuple(0.0 for _ in range(size)) for _ in range(size))


def add(left, right):
    return tuple(tuple(left[i][j] + right[i][j] for j in range(len(left[0])))
                 for i in range(len(left)))


def subtract(left, right):
    return tuple(tuple(left[i][j] - right[i][j] for j in range(len(left[0])))
                 for i in range(len(left)))


def matmul(left, right):
    inner = len(right)
    cols = len(right[0])
    return tuple(tuple(fsum(left[i][k] * right[k][j] for k in range(inner))
                       for j in range(cols)) for i in range(len(left)))


def transpose(matrix):
    return tuple(tuple(matrix[i][j] for i in range(len(matrix)))
                 for j in range(len(matrix[0])))


def matvec(matrix, vector):
    return tuple(fsum(matrix[i][k] * vector[k] for k in range(len(vector)))
                 for i in range(len(matrix)))


def outer(left, right):
    return tuple(tuple(left[i] * right[j] for j in range(len(right)))
                 for i in range(len(left)))


def scale(matrix, factor):
    return tuple(tuple(matrix[i][j] * factor for j in range(len(matrix[0])))
                 for i in range(len(matrix)))


def symmetrize(matrix):
    size = len(matrix)
    return tuple(tuple(0.5 * (matrix[i][j] + matrix[j][i]) for j in range(size))
                 for i in range(size))


def determinant(matrix):
    if len(matrix) == 2:
        return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
    total = 0.0
    for column in range(len(matrix)):
        minor = tuple(row[:column] + row[column + 1:]
                      for r, row in enumerate(matrix) if r != 0)
        sign = 1.0 if column % 2 == 0 else -1.0
        total += sign * matrix[0][column] * determinant(minor)
    return total


def inverse(matrix):
    """Invert via a Cholesky factor; keeps symmetric matrices symmetric."""
    factor = cholesky(symmetrize(matrix))
    size = len(matrix)
    columns = []
    for target in range(size):
        rhs = tuple(1.0 if i == target else 0.0 for i in range(size))
        columns.append(lower_solve(factor, rhs))
    inverted = [[0.0] * size for _ in range(size)]
    for j, column in enumerate(columns):
        solved = transpose_solve(factor, column)
        for i, value in enumerate(solved):
            inverted[i][j] = value
    return symmetrize(tuple(map(tuple, inverted)))


def cholesky(matrix):
    size = len(matrix)
    lower = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(i + 1):
            remainder = matrix[i][j] - fsum(lower[i][k] * lower[j][k]
                                            for k in range(j))
            if i == j:
                if not isfinite(remainder) or remainder <= 0.0:
                    raise ValueError('matrix is not positive definite')
                lower[i][i] = sqrt(remainder)
            else:
                lower[i][j] = remainder / lower[j][j]
    return tuple(map(tuple, lower))


def lower_solve(factor, rhs):
    size = len(factor)
    solved = [0.0] * size
    for i in range(size):
        solved[i] = (rhs[i] - fsum(factor[i][j] * solved[j] for j in range(i))
                     ) / factor[i][i]
    return tuple(solved)


def transpose_solve(factor, rhs):
    size = len(factor)
    solved = [0.0] * size
    for i in range(size - 1, -1, -1):
        solved[i] = (rhs[i] - fsum(factor[j][i] * solved[j]
                                   for j in range(i + 1, size))) / factor[i][i]
    return tuple(solved)


def quadratic(matrix, vector):
    return fsum(vector[i] * fsum(matrix[i][j] * vector[j]
                                 for j in range(len(vector)))
                for i in range(len(vector)))

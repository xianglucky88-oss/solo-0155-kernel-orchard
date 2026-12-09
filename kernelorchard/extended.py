"""Extended-precision linear algebra for nearly singular Gaussian models.

Near-coincident design points with tiny measurement noise produce covariance
matrices whose smallest pivots can be smaller than one floating-point ulp of
the kernel entries.  Ordinary Cholesky factorization then reports a
non-positive pivot even though the matrix is mathematically positive definite,
and subtractive variance formulas round still-positive uncertainty down to
zero.

This module keeps every sensitive quantity as a *double-double* pair
``(hi, lo)`` where ``hi + lo`` carries roughly twice the working precision.
All transforms are error-free algorithms that do not rely on fused multiply
add, so the module stays within the standard library.  The asymptotic cost
matches an ordinary factorization; only the constant factor grows.
"""
from math import sqrt

# ---------------------------------------------------------------------------
# Error-free transforms (Knuth / Dekker), valid without a fused multiply-add.
# ---------------------------------------------------------------------------

_SPLIT_FACTOR = 134217729.0  # 2**27 + 1


def two_sum(left, right):
    total = left + right
    estimate = total - left
    error = (left - (total - estimate)) + (right - estimate)
    return total, error


def quick_two_sum(left, right):
    """Two-sum when ``|left| >= |right|`` is known."""
    total = left + right
    return total, right - (total - left)


def _two_split(value):
    temporary = value * _SPLIT_FACTOR
    high = temporary - (temporary - value)
    return high, value - high


def two_product(left, right):
    product = left * right
    left_hi, left_lo = _two_split(left)
    right_hi, right_lo = _two_split(right)
    error = (((left_hi * right_hi - product) + left_hi * right_lo)
             + left_lo * right_hi) + left_lo * right_lo
    return product, error


# ---------------------------------------------------------------------------
# Double-double arithmetic.  A value is the tuple ``(hi, lo)`` with
# ``|lo| <= 0.5 * ulp(hi)``.
# ---------------------------------------------------------------------------

ZERO = (0.0, 0.0)
ONE = (1.0, 0.0)


def dd_add(left, right):
    total, error = two_sum(left[0], right[0])
    error += left[1] + right[1]
    return quick_two_sum(total, error)


def dd_sub(left, right):
    return dd_add(left, dd_negate(right))


def dd_negate(value):
    return (-value[0], -value[1])


def dd_multiply(left, right):
    product, error = two_product(left[0], right[0])
    error += left[0] * right[1] + left[1] * right[0]
    return quick_two_sum(product, error)


def dd_divide(left, right):
    quotient = left[0] / right[0]
    remainder = dd_sub(left, dd_multiply((quotient, 0.0), right))
    correction = (remainder[0] + remainder[1]) / right[0]
    return quick_two_sum(quotient, correction)


def dd_square_root(value):
    if value[0] == 0.0 and value[1] == 0.0:
        return ZERO
    root = sqrt(value[0])
    remainder = dd_sub(value, dd_multiply((root, 0.0), (root, 0.0)))
    correction = (remainder[0] + remainder[1]) / (2.0 * root)
    return quick_two_sum(root, correction)


def dd_exponent(value):
    """exp of a double-double, evaluated to double-double accuracy.

    The argument is split as ``m * ln(2) + r`` with a bounded remainder using
    an integer range reduction; ``exp(r)`` comes from a cancellation-free
    Taylor series and the power of two is restored by :func:`math.ldexp`.
    """
    from math import ldexp, log
    head, low = value
    ln2_high = log(2.0)
    m = int(head / ln2_high + (0.5 if head >= 0.0 else -0.5))
    # ln(2) as a double-double so the range-reduction subtraction stays exact.
    ln2 = quick_two_sum(ln2_high, 2.3190468138462996e-17)
    reduced = dd_sub(value, dd_multiply((float(m), 0.0), ln2))
    # The first subtraction can leave a remainder slightly outside the
    # convergence band; normalize it once more if needed.
    if abs(reduced[0]) > ln2_high:
        step = 1 if reduced[0] > 0.0 else -1
        m += step
        reduced = dd_sub(reduced, dd_multiply((float(step), 0.0), ln2))
    term = ONE
    total = ONE
    for degree in range(1, 23):
        term = dd_divide(dd_multiply(term, reduced), (float(degree), 0.0))
        total = dd_add(total, term)
    return (ldexp(total[0], m), ldexp(total[1], m))


def dd_value(value):
    return value[0] + value[1]


def dd_sum(terms):
    accumulator = ZERO
    for term in terms:
        accumulator = dd_add(accumulator, term)
    return accumulator


# ---------------------------------------------------------------------------
# Compensated kernel evaluation.  Distances, squared distances and the
# exponential all retain their rounding remainder so that near-identical
# locations still produce distinguishable, positive Schur pivots.
# ---------------------------------------------------------------------------

def kernel_pair(kernel, left, right):
    scales = kernel.scales
    squared = ZERO
    for x, y, scale in zip(left, right, scales):
        delta, delta_error = two_sum(float(x), -float(y))
        inverse = 1.0 / float(scale)
        scaled, scaled_error = two_product(delta, inverse)
        scaled_error += delta_error * inverse
        square, square_error = two_product(scaled, scaled)
        square_error += 2.0 * scaled * scaled_error
        squared = dd_add(squared, (square, square_error))
    radius = dd_square_root(squared)
    family = kernel.family
    if family == 'rbf':
        # 1 + expm1 keeps the small deviation from one observable.
        exponent = dd_multiply(squared, (-0.5, 0.0))
        result = dd_add(ONE, dd_exponent_minus_one(exponent))
    elif family == 'matern32':
        argument = dd_multiply(radius, (sqrt(3.0), 0.0))
        result = dd_multiply(dd_add(ONE, argument), dd_exponent(dd_negate(argument)))
    else:
        argument = dd_multiply(radius, (sqrt(5.0), 0.0))
        polynomial = dd_add(
            dd_add(ONE, argument),
            dd_divide(dd_multiply(argument, argument), (3.0, 0.0)))
        result = dd_multiply(polynomial, dd_exponent(dd_negate(argument)))
    return dd_multiply(result, (float(kernel.variance), 0.0))


def dd_exponent_minus_one(value):
    """Double-double evaluation of ``exp(value) - 1``.

    A dedicated Taylor series ``sum_{k>=1} value**k / k!`` avoids subtracting
    two near-equal numbers, so the tiny deviation produced by a small argument
    keeps full double-double precision instead of collapsing into the ulp of
    one.
    """
    head, low = value
    magnitude = abs(head) + abs(low)
    if magnitude <= 0.5:
        term = ONE
        total = ZERO
        for degree in range(1, 24):
            term = dd_divide(dd_multiply(term, value), (float(degree), 0.0))
            total = dd_add(total, term)
            if abs(term[0]) + abs(term[1]) < 1e-34:
                break
        return total
    return dd_sub(dd_exponent(value), ONE)


# ---------------------------------------------------------------------------
# LDL^T factorization and Cholesky conversion.
# ---------------------------------------------------------------------------

def ldl_factor(matrix):
    """Factor a symmetric positive definite double-double matrix.

    Raises ``ValueError`` if a pivot is non-positive; no diagonal perturbation
    is ever introduced here.
    """
    size = len(matrix)
    lower = [[ZERO for _ in range(size)] for _ in range(size)]
    diagonal = [ZERO for _ in range(size)]
    for i in range(size):
        for j in range(i):
            accumulator = matrix[i][j]
            for k in range(j):
                accumulator = dd_sub(
                    accumulator,
                    dd_multiply(dd_multiply(lower[i][k], lower[j][k]),
                                diagonal[k]))
            lower[i][j] = dd_divide(accumulator, diagonal[j])
        accumulator = matrix[i][i]
        for j in range(i):
            accumulator = dd_sub(
                accumulator,
                dd_multiply(dd_multiply(lower[i][j], lower[i][j]),
                            diagonal[j]))
        if accumulator[0] < 0.0 or (accumulator[0] == 0.0 and accumulator[1] <= 0.0):
            raise ValueError(f'non-positive extended pivot at row {i}')
        diagonal[i] = accumulator
        lower[i][i] = ONE
    return lower, diagonal


def cholesky_from_ldl(lower, diagonal):
    """Return the lower Cholesky factor ``C = L diag(sqrt(d))``."""
    size = len(lower)
    roots = [dd_square_root(diagonal[i]) for i in range(size)]
    factor = [[ZERO for _ in range(size)] for _ in range(size)]
    for i in range(size):
        for j in range(i + 1):
            factor[i][j] = dd_multiply(lower[i][j], roots[j])
    return tuple(tuple(row) for row in factor)


def lower_solve(factor, rhs):
    """Solve ``factor x = rhs`` for a lower triangular double-double factor."""
    size = len(factor)
    result = [ZERO for _ in range(size)]
    for i in range(size):
        accumulator = rhs[i]
        for j in range(i):
            accumulator = dd_sub(accumulator,
                                 dd_multiply(factor[i][j], result[j]))
        result[i] = dd_divide(accumulator, factor[i][i])
    return tuple(result)


def transpose_solve(factor, rhs):
    """Solve ``factor^T x = rhs`` for a lower triangular double-double factor."""
    size = len(factor)
    result = [ZERO for _ in range(size)]
    for i in range(size - 1, -1, -1):
        accumulator = rhs[i]
        for j in range(i + 1, size):
            accumulator = dd_sub(accumulator,
                                 dd_multiply(factor[j][i], result[j]))
        result[i] = dd_divide(accumulator, factor[i][i])
    return tuple(result)


def precision_diagonal(factor):
    """Diagonal of ``(C C^T)^-1`` in one back-substitution sweep per column.

    For ``C`` lower triangular the inverse precision entry is
    ``sum_k v[k]^2`` where ``v`` solves ``C v = e_i``.
    """
    size = len(factor)
    diagonal = []
    for column in range(size):
        unit = tuple(ONE if i == column else ZERO for i in range(size))
        solved = lower_solve(factor, unit)
        diagonal.append(dd_sum(dd_multiply(entry, entry) for entry in solved))
    return tuple(diagonal)


# ---------------------------------------------------------------------------
# Gaussian-process facing helpers.  Matrices carry per-record measurement
# variances (heteroscedastic data) and every entry stays double-double.
# ---------------------------------------------------------------------------

def extended_training_matrix(dataset, kernel, noise_transform):
    """Build the double-double covariance matrix plus diagonal noise."""
    records = dataset.records
    size = len(records)
    matrix = [[ZERO for _ in range(size)] for _ in range(size)]
    for i, record_a in enumerate(records):
        for j in range(i + 1):
            entry = kernel_pair(kernel, record_a.location, records[j].location)
            if i == j:
                entry = dd_add(entry, (noise_transform(record_a.noise), 0.0))
            matrix[i][j] = entry
            matrix[j][i] = entry
    return matrix


def extended_factor(dataset, kernel, noise_transform):
    """Return a lower Cholesky double-double factor without perturbation."""
    matrix = extended_training_matrix(dataset, kernel, noise_transform)
    lower, diagonal = ldl_factor(matrix)
    return cholesky_from_ldl(lower, diagonal)


def extended_cross_covariance(dataset, kernel, location):
    """Double-double cross-covariance vector for a query location."""
    return tuple(kernel_pair(kernel, record.location, location)
                 for record in dataset.records)


def extended_alpha(factor, encoded_targets):
    """Solve ``C C^T alpha = y`` for double-double targets."""
    rhs = tuple((value, 0.0) for value in encoded_targets)
    return transpose_solve(factor, lower_solve(factor, rhs))


def dot_product(left, right):
    """Double-double inner product of two basis vectors."""
    return dd_sum(dd_multiply(a, b) for a, b in zip(left, right))


def joint_covariance(kernel, location_a, location_b, basis_a, basis_b):
    """Posterior cross-covariance ``K(a, b) - basis_a . basis_b`` in DD."""
    direct = kernel_pair(kernel, location_a, location_b)
    return dd_sub(direct, dot_product(basis_a, basis_b))

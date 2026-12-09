"""Finite-dimensional spatial Gaussian process.

A finite-dimensional GP is represented by spatial features ``phi(x)`` and a
Gaussian prior over feature weights::

    f(x) = phi(x)^T beta,       beta ~ N(0, Q^{-1})

Here ``Q`` is the prior precision.  Using precision rather than covariance
makes the station sufficient statistics additive and keeps the exchange
payload proportional to ``feature_dimension * candidate_count``.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isfinite, log
from typing import Any

from .cholesky import cholesky
from .jitter import stabilized_factor
from .kernels import Kernel
from .point import point
from .triangular import lower_solve, transpose_solve


FeatureFunction = Callable[[tuple[float, ...]], Sequence[float]]


@dataclass(frozen=True, slots=True)
class LinearFeatures:
    """Features ``(1, x_1, ..., x_d)`` for a linear spatial field."""

    dimension: int
    include_intercept: bool = True

    def __post_init__(self) -> None:
        if type(self.dimension) is not int or self.dimension < 1:
            raise ValueError('feature map dimension must be positive')

    @property
    def feature_dimension(self) -> int:
        return self.dimension + int(self.include_intercept)

    def __call__(self, location: Sequence[float]) -> tuple[float, ...]:
        coordinates = tuple(map(float, location))
        if len(coordinates) != self.dimension or not all(map(isfinite, coordinates)):
            raise ValueError('linear feature location dimension mismatch')
        return ((1.0,) if self.include_intercept else ()) + coordinates


@dataclass(frozen=True, slots=True)
class KernelAnchorFeatures:
    """Kernel cross-covariance features against fixed anchor locations.

    With ``Q = K(anchors, anchors)`` this is the finite-rank/Nystrom GP whose
    covariance is ``k(x, A) K(A, A)^{-1} k(A, x')``.
    """

    kernel: Kernel
    anchors: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        anchors = tuple(point(anchor) for anchor in self.anchors)
        if not anchors:
            raise ValueError('kernel anchor features require at least one anchor')
        if any(len(anchor) != len(self.kernel.scales) for anchor in anchors):
            raise ValueError('kernel anchor dimension mismatch')
        object.__setattr__(self, 'anchors', anchors)

    @property
    def feature_dimension(self) -> int:
        return len(self.anchors)

    @property
    def dimension(self) -> int:
        return len(self.kernel.scales)

    def __call__(self, location: Sequence[float]) -> tuple[float, ...]:
        coordinates = point(location)
        if len(coordinates) != len(self.kernel.scales):
            raise ValueError('kernel feature location dimension mismatch')
        return tuple(self.kernel(anchor, coordinates) for anchor in self.anchors)


class FiniteGP:
    """A finite-dimensional feature-space Gaussian process."""

    def __init__(
        self,
        feature_dimension: int,
        feature_map: FeatureFunction | Any,
        *,
        prior_precision: Sequence[Sequence[float]] | None = None,
        prior_covariance: Sequence[Sequence[float]] | None = None,
        jitter: float = 1e-10,
    ) -> None:
        if type(feature_dimension) is not int or feature_dimension < 1:
            raise ValueError('feature dimension must be a positive integer')
        if not callable(feature_map):
            raise TypeError('feature_map must be callable')
        if not isfinite(jitter) or jitter < 0:
            raise ValueError('jitter limit must be finite and nonnegative')

        precision = None
        if prior_precision is not None and prior_covariance is not None:
            raise ValueError('provide either prior_precision or prior_covariance, not both')
        if prior_precision is not None:
            precision = _matrix(prior_precision, feature_dimension, 'prior precision')
        elif prior_covariance is not None:
            covariance = _matrix(prior_covariance, feature_dimension, 'prior covariance')
            covariance_factor = cholesky(covariance)
            inverse_columns = []
            for index in range(feature_dimension):
                identity_column = tuple(float(index == row) for row in range(feature_dimension))
                whitened = lower_solve(covariance_factor, identity_column)
                inverse_columns.append(transpose_solve(covariance_factor, whitened))
            precision = tuple(
                tuple(inverse_columns[column][row] for column in range(feature_dimension))
                for row in range(feature_dimension)
            )
            # Symmetrize to remove round-off asymmetry.
            precision = tuple(
                tuple(0.5 * (precision[i][j] + precision[j][i]) for j in range(feature_dimension))
                for i in range(feature_dimension)
            )

        self.feature_dimension = feature_dimension
        self.feature_map = feature_map
        self.prior_precision = precision
        self.jitter = jitter
        self._prior_factor: tuple[tuple[float, ...], ...] | None = None

    def features(self, location: Sequence[float]) -> tuple[float, ...]:
        values = tuple(map(float, self.feature_map(location)))
        if len(values) != self.feature_dimension:
            raise ValueError(
                f'feature map returned {len(values)} values, expected {self.feature_dimension}'
            )
        if not all(isfinite(value) for value in values):
            raise ValueError('feature values must be finite')
        return values

    def __call__(self, location: Sequence[float]) -> tuple[float, ...]:
        return self.features(location)

    @property
    def dimension(self) -> int | None:
        dimension = getattr(self.feature_map, 'dimension', None)
        return dimension if type(dimension) is int else None

    def prior_factor(self) -> tuple[tuple[float, ...], ...]:
        """Return a Cholesky factor of Q = prior precision (or identity)."""
        if self._prior_factor is None:
            if self.prior_precision is None:
                self._prior_factor = tuple(
                    tuple(1.0 if i == j else 0.0 for j in range(self.feature_dimension))
                    for i in range(self.feature_dimension)
                )
            else:
                self._prior_factor, _ = stabilized_factor(
                    self.prior_precision, max_jitter=self.jitter
                )
        return self._prior_factor

    def prior_log_determinant(self) -> float:
        return 2.0 * sum(log(row[i]) for i, row in enumerate(self.prior_factor()))


def finite_gp_from_kernel(
    kernel: Kernel,
    anchors: Sequence[Sequence[float]],
    *,
    jitter: float = 1e-10,
) -> FiniteGP:
    """Build the finite-rank GP induced by kernel features at ``anchors``."""
    anchor_points = tuple(point(anchor) for anchor in anchors)
    features = KernelAnchorFeatures(kernel, anchor_points)
    precision = tuple(
        tuple(kernel(left, right) for right in anchor_points)
        for left in anchor_points
    )
    return FiniteGP(len(anchor_points), features, prior_precision=precision, jitter=jitter)


def alignment_anchor_gp(
    kernel: Kernel,
    stations: Sequence[Any],
    query_locations: Sequence[Sequence[float]] = (),
    *,
    include_queries: bool = True,
    jitter: float = 1e-10,
) -> FiniteGP:
    """Create kernel anchor features covering all placements and queries.

    When every candidate placement and every query is an anchor, the finite
    feature model reproduces the original kernel covariance exactly at all
    locations used by the alignment and prediction.  Its feature dimension is
    the number of unique anchor points, making the packet exchange size
    explicit as ``feature_dimension * candidate_count``.
    """
    anchors: list[tuple[float, ...]] = []

    def add(location: Sequence[float]) -> None:
        coordinates = point(location)
        if coordinates not in anchors:
            anchors.append(coordinates)

    for station in stations:
        if isinstance(station, dict):
            placements = station.get('placements', station.get('candidates', ()))
        else:
            placements = getattr(station, 'placements', ())
        for placement in placements:
            if isinstance(placement, dict):
                location = placement.get('location', placement.get('position', placement.get('coordinates')))
            else:
                location = getattr(placement, 'location', None)
            if location is not None:
                add(location)
    if include_queries:
        for location in query_locations:
            add(location)
    if not anchors:
        raise ValueError('alignment anchor GP requires candidate placements or queries')
    return finite_gp_from_kernel(kernel, anchors, jitter=jitter)


def as_finite_gp(gp: Any) -> FiniteGP:
    """Adapt a FiniteGP or a compatible feature-GP protocol object."""
    if isinstance(gp, FiniteGP):
        return gp

    feature_dimension = getattr(gp, 'feature_dimension', None)
    if feature_dimension is None:
        feature_dimension = getattr(gp, 'n_features', getattr(gp, 'feature_count', None))

    feature_map = getattr(gp, 'features', None)
    if not callable(feature_map):
        for attribute in ('feature_vector', 'phi', 'basis', 'feature_map'):
            candidate = getattr(gp, attribute, None)
            if callable(candidate):
                feature_map = candidate
                break
            if candidate is not None and hasattr(candidate, '__call__'):
                feature_map = candidate
                break
    if feature_map is None and callable(gp) and feature_dimension is not None:
        feature_map = gp

    if feature_dimension is not None and feature_map is not None:
        prior_precision = getattr(gp, 'prior_precision', None)
        prior_covariance = getattr(gp, 'prior_covariance', None)
        return FiniteGP(
            int(feature_dimension),
            feature_map,
            prior_precision=prior_precision,
            prior_covariance=prior_covariance,
            jitter=float(getattr(gp, 'jitter', 1e-10)),
        )
    raise TypeError('expected a FiniteGP or an object with feature_dimension and features()')


def _matrix(value: Sequence[Sequence[float]], size: int, label: str) -> tuple[tuple[float, ...], ...]:
    rows = tuple(tuple(map(float, row)) for row in value)
    if len(rows) != size or any(len(row) != size for row in rows):
        raise ValueError(f'{label} must be a {size}x{size} matrix')
    if any(not all(isfinite(item) for item in row) for row in rows):
        raise ValueError(f'{label} must contain finite values')
    return rows

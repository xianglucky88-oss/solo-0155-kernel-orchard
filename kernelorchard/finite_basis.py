from dataclasses import dataclass
from math import isfinite, sqrt

from .cholesky import NotPositiveDefinite
from .jitter import stabilized_factor
from .kernels import Kernel
from .point import point
from .triangular import lower_solve


@dataclass(frozen=True, slots=True)
class FiniteKernel:
    """Finite-dimensional stationary kernel expressed in a fixed Nystrom basis.

    A set of ``anchors`` fixes the feature scale. The Nystrom feature map
    ``feature`` satisfies, for the represented finite-rank process,

        k(u, v) = feature(u)^T feature(v)

    with the kernel ``variance`` absorbed into the features. The feature size
    depends only on the anchors, never on the number of readings, which makes
    per-station exchange volume constant as readings grow.
    """

    base: Kernel
    anchors: tuple
    variance: float = 1.0
    basis: tuple = None

    def __post_init__(self):
        if not isinstance(self.base, Kernel):
            raise ValueError('FiniteKernel requires a stationary base Kernel')
        anchors = tuple(point(a) for a in self.anchors)
        if not anchors or any(len(a) != len(self.base.scales) for a in anchors):
            raise ValueError('anchors must match kernel dimension and be non-empty')
        variance = float(self.variance)
        if not isfinite(variance) or variance <= 0:
            raise ValueError('finite kernel variance must be positive')
        basis = self._build_basis(anchors)
        object.__setattr__(self, 'anchors', anchors)
        object.__setattr__(self, 'variance', variance)
        object.__setattr__(self, 'basis', basis)

    @property
    def dimension(self):
        return len(self.base.scales)

    @property
    def rank(self):
        return len(self.anchors)

    def _build_basis(self, anchors):
        size = len(anchors)
        anchor_kernel = [[self.base(anchors[i], anchors[j]) for j in range(size)]
                         for i in range(size)]
        try:
            factor, _ = stabilized_factor(tuple(map(tuple, anchor_kernel)))
        except NotPositiveDefinite as failure:
            raise ValueError('anchor kernel basis is degenerate; choose distinct anchors') from failure
        # Nystrom basis B = K_uu^{1/2}; rows correspond to anchors.
        return factor

    def _anchor_vector(self, location):
        return tuple(self.base(location, anchor) for anchor in self.anchors)

    def feature(self, location):
        location = point(location)
        # phi(x) = sqrt(variance) * K_uu^{-1/2} k_u(x)
        kernel_vector = self._anchor_vector(location)
        solved = lower_solve(self.basis, kernel_vector)
        scale = sqrt(self.variance)
        return tuple(scale * value for value in solved)

    def __call__(self, left, right):
        left_feature = self.feature(left)
        right_feature = self.feature(right)
        return sum(a * b for a, b in zip(left_feature, right_feature))

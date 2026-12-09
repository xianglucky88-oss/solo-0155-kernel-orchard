from dataclasses import dataclass
from math import isfinite

from .finite_basis import FiniteKernel
from .point import point


@dataclass(frozen=True, slots=True)
class MultiFidelityKernel:
    """Finite-dimensional two-fidelity kernel.

    Coarse latent process::

        g(x) = phi_c(x)^T w_c,  w_c ~ N(0, I)

    Fine latent process with a shared proportional term and an independent
    spatial deviation::

        f(x) = rho * g(x) + delta(x),
        delta(x) = phi_f(x)^T w_f,  w_f ~ N(0, I), independent of w_c.

    The stacked weight vector ``w = (w_c, w_f)`` has identity prior covariance
    and fixed size ``rank_c + rank_f`` independent of the number of readings.
    """

    coarse: FiniteKernel
    fine: FiniteKernel
    rho: float = 1.0

    def __post_init__(self):
        if not isinstance(self.coarse, FiniteKernel) or not isinstance(self.fine, FiniteKernel):
            raise ValueError('fidelity kernels must be FiniteKernel instances')
        if self.coarse.dimension != self.fine.dimension:
            raise ValueError('coarse and fine kernel dimensions differ')
        rho = float(self.rho)
        if not isfinite(rho):
            raise ValueError('coupling rho must be finite')
        object.__setattr__(self, 'rho', rho)

    @property
    def dimension(self):
        return self.coarse.dimension

    @property
    def rank(self):
        return self.coarse.rank + self.fine.rank

    def coarse_feature(self, location):
        return self.coarse.feature(point(location))

    def fine_feature(self, location):
        # f maps to weights (w_c, w_f) as (rho * phi_c, phi_f).
        return tuple(self.rho * value for value in self.coarse.feature(location)) \
            + self.fine.feature(location)

    def coarse_covariance(self, left, right):
        return self.coarse(left, right)

    def fine_covariance(self, left, right):
        feature = self.fine_feature(left)
        other = self.fine_feature(right)
        return sum(a * b for a, b in zip(feature, other))

    def cross_covariance(self, fine_location, coarse_location):
        # Cov(f(x), g(x')) = rho * k_c(x, x').
        left = self.coarse.feature(fine_location)
        right = self.coarse.feature(coarse_location)
        return self.rho * sum(a * b for a, b in zip(left, right))

"""Exact two-dimensional state-space representation of the Matern 3/2 kernel.

The one-dimensional process with kernel

    k(t, s) = sigma**2 * (1 + sqrt(3) * |t-s| / ell)
              * exp(-sqrt(3) * |t-s| / ell)

is the stationary solution of the stochastic differential equation

    d| f   |   |  0        1     | | f   | dt + | 0 | dW
     | f'  | = | -lambda**2 -2lambda| | f'  |    | L |

with lambda = sqrt(3) / ell and L = 2 * sigma * lambda**(3/2). The state
dimension is two, so every message exchanged between segments is a pair of
floats plus a 2x2 matrix, regardless of how many readings the segment holds.
"""
from dataclasses import dataclass
from math import exp, isfinite, sqrt

from .linalg import add, matmul, scale, symmetrize, transpose

OBSERVATION = ((1.0, 0.0),)
STATE_DIMENSION = 2


@dataclass(frozen=True, slots=True)
class Matern32:
    lengthscale: float
    signal_variance: float

    def __post_init__(self):
        lengthscale = float(self.lengthscale)
        signal_variance = float(self.signal_variance)
        if not isfinite(lengthscale) or lengthscale <= 0.0:
            raise ValueError('lengthscale must be a positive finite number')
        if not isfinite(signal_variance) or signal_variance <= 0.0:
            raise ValueError('signal variance must be a positive finite number')
        object.__setattr__(self, 'lengthscale', lengthscale)
        object.__setattr__(self, 'signal_variance', signal_variance)

    @property
    def rate(self):
        return sqrt(3.0) / self.lengthscale

    def kernel(self, left_time, right_time):
        distance = sqrt(3.0) * abs(left_time - right_time) / self.lengthscale
        if distance > 700.0:
            return 0.0
        return self.signal_variance * (1.0 + distance) * exp(-distance)

    def stationary_covariance(self):
        rate_squared = self.rate ** 2
        return ((self.signal_variance, 0.0),
                (0.0, self.signal_variance * rate_squared))

    def transition(self, delta):
        """Return the discrete transition A(delta) and process noise Q(delta)."""
        rate = self.rate
        x = rate * delta
        decay = exp(-x)
        transition_matrix = (
            (decay * (1.0 + x), decay * delta),
            (-decay * rate * rate * delta, decay * (1.0 - x)),
        )
        double_decay = exp(-2.0 * x)
        if x < 1e-4:
            # Series form avoids cancelling nearly equal terms in q11.
            q11 = self.signal_variance * (
                (4.0 / 3.0) * x ** 3 - (2.0 / 3.0) * x ** 4
                + (8.0 / 5.0) * x ** 5 - (8.0 / 9.0) * x ** 6)
        else:
            q11 = self.signal_variance * (
                1.0 - double_decay * (1.0 + 2.0 * x + 2.0 * x * x))
        q12 = 2.0 * self.signal_variance * rate * x * x * double_decay
        q22 = self.signal_variance * rate * rate * (
            1.0 - double_decay * (1.0 - 2.0 * x + 2.0 * x * x))
        noise = symmetrize(((q11, q12), (q12, q22)))
        return transition_matrix, noise

    def predict_covariance(self, covariance, delta):
        transition, noise = self.transition(delta)
        evolved = matmul(matmul(transition, covariance), transpose(transition))
        return symmetrize(add(evolved, noise))

    def predict_mean(self, mean, delta):
        transition, _ = self.transition(delta)
        from .linalg import matvec
        return matvec(transition, mean)

    def initial_state(self):
        return (0.0, 0.0), self.stationary_covariance()

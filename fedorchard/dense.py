"""Centralized dense Gaussian-process reference.

This module deliberately ignores the federation boundaries: it stacks every
segment's readings and solves the full covariance system directly. The
acceptance checks assert that the fixed-size-message federation path
reproduces these numbers, and that re-partitioning the same monitoring
period changes nothing. It is a reference, not the production data path.
"""
from dataclasses import dataclass
from math import fsum, log, pi

from .linalg import cholesky, lower_solve, transpose_solve
from .sde import Matern32


@dataclass(frozen=True, slots=True)
class DenseGP:
    times: tuple
    values: tuple
    noises: tuple
    model: Matern32

    @classmethod
    def from_segments(cls, segments, model):
        readings = tuple(reading for segment in segments
                         for reading in segment.readings)
        return cls(tuple(r.time for r in readings),
                   tuple(r.value for r in readings),
                   tuple(r.noise for r in readings), model)

    def _gram(self):
        size = len(self.times)
        matrix = [[0.0] * size for _ in range(size)]
        for i in range(size):
            for j in range(i + 1):
                entry = self.model.kernel(self.times[i], self.times[j])
                if i == j:
                    entry += self.noises[i]
                matrix[i][j] = entry
                matrix[j][i] = entry
        return tuple(map(tuple, matrix))

    def _solve(self):
        gram = self._gram()
        factor = cholesky(gram)
        alpha = transpose_solve(factor, lower_solve(factor, self.values))
        return gram, factor, alpha

    def log_marginal_likelihood(self):
        gram, factor, alpha = self._solve()
        quadratic = fsum(self.values[i] * alpha[i]
                         for i in range(len(self.values)))
        logdet = fsum(log(factor[i][i]) for i in range(len(factor))) * 2.0
        size = len(self.values)
        return -0.5 * quadratic - 0.5 * logdet - 0.5 * size * log(2.0 * pi)

    def predict(self, time, *, include_noise=0.0):
        _, factor, alpha = self._solve()
        cross = tuple(self.model.kernel(time, t) for t in self.times)
        mean = fsum(cross[i] * alpha[i] for i in range(len(cross)))
        solved = lower_solve(factor, cross)
        variance = self.model.kernel(time, time) - fsum(
            value * value for value in solved)
        return mean, variance + include_noise

    def leave_one_out(self):
        """Standard dense GP LOO identities (kernel parameters held fixed)."""
        gram, factor, alpha = self._solve()
        size = len(self.values)
        results = []
        for index in range(size):
            unit = tuple(1.0 if i == index else 0.0 for i in range(size))
            column = transpose_solve(factor, lower_solve(factor, unit))
            precision = column[index]
            mean = self.values[index] - alpha[index] / precision
            variance = 1.0 / precision
            results.append((mean, variance))
        return tuple(results)

"""Pairwise preference records and the Bradley-Terry logistic likelihood.

A comparison stores the two locations that were compared and the index of
the winner (``0`` for the first location, ``1`` for the second). The records
never carry numerical readings: the only signal is which side won.
"""
from dataclasses import dataclass
from math import exp, log

from .point import point


@dataclass(frozen=True, slots=True)
class Preference:
    winner: tuple[float, ...]
    loser: tuple[float, ...]

    def __post_init__(self):
        object.__setattr__(self, 'winner', point(self.winner))
        object.__setattr__(self, 'loser', point(self.loser))
        if len(self.winner) != len(self.loser):
            raise ValueError('preference locations must share one dimension')

    def endpoints(self):
        return self.winner, self.loser


def log_logistic(value):
    """Stable ``log(sigmoid(value))`` for either sign of ``value``."""
    if value >= 0:
        return -log1p_exp(-value)
    return value - log1p_exp(value)


def log1p_exp(value):
    """Stable ``log(1 + exp(value))``."""
    if value <= 0:
        return log(1.0 + exp(value))
    return value + log(1.0 + exp(-value))


def logistic(value):
    """Numerically stable sigmoid."""
    if value >= 0:
        return 1.0 / (1.0 + exp(-value))
    shifted = exp(value)
    return shifted / (1.0 + shifted)

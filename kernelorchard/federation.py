"""Federated preference stations and their additive likelihood contributions.

A :class:`PreferenceStore` is one station. Its win/loss records never leave the
station: a station only reports the coordinates it references and, on every
Laplace iteration, a gradient and Hessian expressed in its own local indices.
The central coordinator remaps those local indices onto the shared global
latent vector. Both statistics are plain additive sums, so concatenating
stations is numerically identical to pooling their records regardless of how
the comparisons are partitioned.
"""
from dataclasses import dataclass

from .preferences import Preference, logistic


@dataclass(frozen=True, slots=True)
class SiteContribution:
    """Likelihood statistics in the reporting station's local indices."""
    gradient: tuple[float, ...]
    weights: tuple[float, ...]
    winner_rows: tuple[int, ...]
    loser_rows: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PreferenceStore:
    dimension: int
    records: tuple[Preference, ...] = ()
    name: str = 'station'

    def __post_init__(self):
        if type(self.dimension) is not int or self.dimension < 1:
            raise ValueError('store dimension must be positive')
        records = tuple(self.records)
        if any(not isinstance(item, Preference)
               or len(item.winner) != self.dimension for item in records):
            raise ValueError('preference dimension mismatch')
        object.__setattr__(self, 'records', records)

    def extend(self, *records):
        return PreferenceStore(self.dimension, self.records + tuple(records), self.name)

    def coordinates(self):
        """Distinct locations referenced by this station, in first-seen order."""
        seen = set()
        ordered = []
        for record in self.records:
            for location in record.endpoints():
                if location not in seen:
                    seen.add(location)
                    ordered.append(location)
        return tuple(ordered)

    def contribution(self, latent):
        """Local gradient and Hessian contribution in local indices.

        ``latent`` holds the current utility values for this station's own
        :meth:`coordinates`, in that same order. Only the additive gradient and
        the symmetric Hessian entries are returned; the raw comparisons stay on
        the station.
        """
        local_index = {location: i for i, location in enumerate(self.coordinates())}
        size = len(local_index)
        if len(latent) != size:
            raise ValueError('local latent vector does not match station coordinates')
        gradient = [0.0] * size
        weights, winner_rows, loser_rows = [], [], []
        for record in self.records:
            win = local_index[record.winner]
            lose = local_index[record.loser]
            probability = logistic(latent[win] - latent[lose])
            weight = probability * (1.0 - probability)
            gradient[win] += 1.0 - probability
            gradient[lose] -= 1.0 - probability
            weights.append(weight)
            winner_rows.append(win)
            loser_rows.append(lose)
        return SiteContribution(tuple(gradient), tuple(weights),
                                tuple(winner_rows), tuple(loser_rows))

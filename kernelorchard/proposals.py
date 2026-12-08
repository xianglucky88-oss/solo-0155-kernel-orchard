from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Proposal:
    revision: int
    scores: tuple

    @property
    def total_cost(self):
        return sum(score.candidate.cost for score in self.scores)

    @property
    def keys(self):
        return tuple(score.candidate.key for score in self.scores)

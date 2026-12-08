from dataclasses import dataclass
from .candidate import Candidate
from .prediction import Prediction, predict


@dataclass(frozen=True, slots=True)
class Score:
    candidate: Candidate
    posterior: Prediction
    utility: float


def rank(model, candidates, acquisition, incumbent):
    scores = []
    for candidate in candidates:
        posterior = predict(model, candidate.location)
        scores.append(Score(candidate, posterior, acquisition.score(posterior, incumbent)))
    return tuple(sorted(scores, key=lambda s: (-s.utility / s.candidate.cost, s.candidate.key)))

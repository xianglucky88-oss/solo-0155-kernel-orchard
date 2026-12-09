from .acquisition import Acquisition
from .fit import fit
from .observation import Observation
from .proposals import Proposal
from .receipts import checked_measurements
from .selection import select_batch


class Campaign:
    """A single-process experiment campaign with at most one pending batch."""

    def __init__(self, model):
        self._model = model
        self._revision = 0
        self._pending = None

    @property
    def model(self):
        return self._model

    @property
    def revision(self):
        return self._revision

    def propose(self, candidates, *, limit, budget, acquisition=Acquisition(), minimum_distance=0.0):
        if self._pending is not None:
            raise ValueError('a proposal is already pending')
        scores = select_batch(self._model, candidates, limit=limit, budget=budget,
                              acquisition=acquisition, minimum_distance=minimum_distance)
        proposal = Proposal(self.revision, scores)
        if scores:
            self._pending = proposal
        return proposal

    def cancel(self, proposal):
        self._require_pending(proposal)
        self._pending = None

    def accept(self, proposal, measurements):
        self._require_pending(proposal)
        values = checked_measurements(proposal, measurements)
        records = [Observation(s.candidate.location, values[s.candidate.key], s.candidate.noise)
                   for s in proposal.scores]
        old = self._model
        new = fit(old.data.extend(*records), old.kernel, normalize=old.normalize,
                  max_jitter=old.max_jitter, trend=old.trend)
        self._model = new
        self._revision += 1
        self._pending = None
        return new

    def _require_pending(self, proposal):
        if self._pending is None or proposal is not self._pending:
            raise ValueError('proposal is outside this campaign pending revision')

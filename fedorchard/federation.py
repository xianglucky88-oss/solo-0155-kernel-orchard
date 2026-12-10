"""Coordinator-side orchestration of the federated calibration.

The center never sees a reading. For each Matern 3/2 candidate it threads one
fixed-size Gaussian boundary forward through the ordered segments, sums the
local log marginal likelihood contributions, and ranks candidates by the
full-period marginal likelihood. After a winner is chosen the center threads
one fixed-size information boundary backward so each endpoint can answer
posterior queries and per-reading leave-one-out requests locally.
"""
from dataclasses import dataclass

from .messages import InformationMessage, information_predict
from .sde import Matern32
from .segment import zero_information


@dataclass(frozen=True, slots=True)
class Candidate:
    lengthscale: float
    signal_variance: float
    key: str = ''

    def model(self):
        return Matern32(self.lengthscale, self.signal_variance)


@dataclass(frozen=True, slots=True)
class CandidateScore:
    candidate: Candidate
    log_marginal_likelihood: float
    rank: int


class FederatedGP:
    """Message-passing view of a monitoring period split across endpoints."""

    def __init__(self, segments):
        self.segments = tuple(segments)
        if not self.segments:
            raise ValueError('at least one segment is required')
        for segment, following in zip(self.segments, self.segments[1:]):
            if following.readings[0].time <= segment.readings[-1].time:
                raise ValueError('segments must be ordered and non-overlapping')

    # -- forward sweep: the only data movement needed for ranking --------

    def forward_sweep(self, model):
        inbound = None
        outbound_messages = []
        total_loglik = 0.0
        for segment in self.segments:
            outbound, _, local_loglik = segment.forward(model, inbound)
            outbound_messages.append(outbound)
            total_loglik += local_loglik
            inbound = outbound
        return tuple(outbound_messages), total_loglik

    # -- backward sweep: run once for the winning model ------------------

    def backward_sweep(self, model):
        last_time = self.segments[-1].readings[-1].time
        current = zero_information(last_time)
        boundaries = [None] * len(self.segments)
        for index in range(len(self.segments) - 1, -1, -1):
            segment = self.segments[index]
            boundaries[index] = current
            if index > 0:
                potentials = segment.backward(model, current)
                earliest = potentials[0]
                previous_time = self.segments[index - 1].readings[-1].time
                delta = segment.readings[0].time - previous_time
                transition, process_noise = model.transition(delta)
                current = InformationMessage(
                    earliest.info_vector, earliest.info_matrix,
                    segment.readings[0].time)
                current = information_predict(current, transition,
                                              process_noise)
                current = InformationMessage(current.info_vector,
                                             current.info_matrix,
                                             previous_time)
        return tuple(boundaries)

    def forward_boundaries(self, forward_messages):
        return (None,) + forward_messages[:-1]

    # -- calibration ------------------------------------------------------

    def calibrate(self, candidates):
        scores = []
        sweeps = {}
        for candidate in candidates:
            model = candidate.model()
            forward_messages, loglik = self.forward_sweep(model)
            sweeps[candidate] = (model, forward_messages)
            scores.append((candidate, loglik))
        ordered = sorted(enumerate(scores),
                         key=lambda item: (-item[1][1], item[0]))
        ranked = tuple(CandidateScore(candidate, loglik, rank + 1)
                       for rank, (_, (candidate, loglik)) in enumerate(ordered))
        winner = ordered[0][1][0]
        model, forward_messages = sweeps[winner]
        return CalibrationResult(self, model, winner, ranked,
                                 self.forward_boundaries(forward_messages),
                                 self.backward_sweep(model))


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    federation: FederatedGP
    model: Matern32
    winner: Candidate
    ranking: tuple
    forward_boundaries: tuple
    backward_boundaries: tuple

    def query(self, segment_index, time, *, include_noise=0.0):
        segment = self.federation.segments[segment_index]
        return segment.query(self.model,
                             self.forward_boundaries[segment_index],
                             self.backward_boundaries[segment_index],
                             time, include_noise=include_noise)

    def leave_one_out(self, segment_index, reading_index):
        segment = self.federation.segments[segment_index]
        return segment.leave_one_out(
            self.model, self.forward_boundaries[segment_index],
            self.backward_boundaries[segment_index], reading_index)

    def leave_one_out_report(self):
        report = []
        for index, segment in enumerate(self.federation.segments):
            report.append(segment.leave_one_out_all(
                self.model, self.forward_boundaries[index],
                self.backward_boundaries[index]))
        return tuple(report)

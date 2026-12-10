"""Collection endpoint: keeps its own readings, exchanges only boundaries.

A segment owns an ordered, non-empty run of timestamped noisy readings.
Given a fixed-size inbound Gaussian boundary (the forward prior from the
preceding segment) or information boundary (the backward likelihood from
the following segment) it produces an equally small outbound boundary.
Nothing in the message sizes depends on the number of local readings.

Smoothing uses the two-filter form. At reading time t_i the forward message
is the prior N(m_i, P_i) containing observations before t_i and the
backward message is the information potential of observations at and after
t_i. Fusing the two gives the full-period posterior without double counting.
"""
from dataclasses import dataclass
from math import log, pi

from .linalg import add, inverse, matvec, symmetrize
from .messages import (GaussianMessage, InformationMessage,
                       information_predict, information_update,
                       kalman_update)
from .sde import Matern32


@dataclass(frozen=True, slots=True)
class Reading:
    time: float
    value: float
    noise: float

    def __post_init__(self):
        if not all(isinstance(v, (int, float)) for v in
                   (self.time, self.value, self.noise)):
            raise ValueError('reading fields must be numeric')
        if self.noise < 0.0:
            raise ValueError('measurement noise variance must be nonnegative')


def _check_ordered(readings):
    ordered = tuple(readings)
    for previous, current in zip(ordered, ordered[1:]):
        if current.time <= previous.time:
            raise ValueError('segment readings must be strictly ordered in time')
    return ordered


def fuse(forward, backward):
    """Fuse a Gaussian prior with an information-form likelihood potential."""
    precision = inverse(forward.covariance)
    fused_matrix = add(precision, backward.info_matrix)
    fused_covariance = inverse(fused_matrix)
    prior_vector = matvec(precision, forward.mean)
    fused_vector = tuple(prior_vector[i] + backward.info_vector[i]
                         for i in range(len(prior_vector)))
    return GaussianMessage(tuple(matvec(fused_covariance, fused_vector)),
                           symmetrize(fused_covariance), forward.time)


class Segment:
    def __init__(self, key, readings):
        self.key = key
        self.readings = _check_ordered(readings)
        if not self.readings:
            raise ValueError('a segment must hold at least one reading')

    def __len__(self):
        return len(self.readings)

    # -- forward pass -----------------------------------------------------

    def forward(self, model, inbound=None):
        """Kalman filter over local readings.

        Returns the outbound post-update boundary, per-point prior states
        before each local update, and the local log marginal likelihood.
        """
        if not isinstance(model, Matern32):
            raise ValueError('federated calibration supports Matern 3/2 models')
        if inbound is None:
            mean, covariance = model.initial_state()
            state = GaussianMessage(mean, covariance, self.readings[0].time)
        else:
            state = inbound
        priors = []
        loglik = 0.0
        for reading in self.readings:
            delta = reading.time - state.time
            if delta > 0.0:
                state = GaussianMessage(
                    model.predict_mean(state.mean, delta),
                    model.predict_covariance(state.covariance, delta),
                    reading.time)
            priors.append(state)
            state, innovation, innovation_variance = kalman_update(
                state, reading.value, reading.noise)
            loglik += (-0.5 * log(2.0 * pi * innovation_variance)
                       - 0.5 * innovation * innovation / innovation_variance)
        return state, tuple(priors), loglik

    # -- backward pass ----------------------------------------------------

    def backward(self, model, boundary):
        """Per-point information potentials of observations at/after t_i.

        ``boundary`` is timed at this segment's last reading; use
        :func:`zero_information` for the final segment's open boundary.
        """
        if boundary.time != self.readings[-1].time:
            raise ValueError('backward boundary must be timed at the last reading')
        potentials = [None] * len(self.readings)
        current = boundary
        for index in range(len(self.readings) - 1, -1, -1):
            reading = self.readings[index]
            current = InformationMessage(current.info_vector,
                                         current.info_matrix, reading.time)
            current = information_update(current, reading.value, reading.noise)
            potentials[index] = current
            if index > 0:
                delta = reading.time - self.readings[index - 1].time
                transition, process_noise = model.transition(delta)
                current = information_predict(current, transition, process_noise)
                current = InformationMessage(current.info_vector,
                                             current.info_matrix,
                                             self.readings[index - 1].time)
        return tuple(potentials)

    # -- queries ----------------------------------------------------------

    def smooth_states(self, model, inbound, boundary):
        outbound, priors, _ = self.forward(model, inbound)
        potentials = self.backward(model, boundary)
        return tuple(fuse(prior, potential)
                     for prior, potential in zip(priors, potentials)), outbound

    def query(self, model, inbound, boundary, time, *, include_noise=0.0):
        if not (self.readings[0].time <= time <= self.readings[-1].time):
            raise ValueError('query time lies outside this segment')
        forward = _forward_prior_at(model, inbound, time, self.readings)
        backward = _backward_potential_at(model, boundary, time,
                                          self.readings)
        state = fuse(forward, backward)
        return state.mean[0], state.covariance[0][0] + include_noise

    def leave_one_out(self, model, inbound, boundary, index):
        """LOO for reading ``index``; only that reading is excluded."""
        if not 0 <= index < len(self.readings):
            raise IndexError('leave-one-out index out of range')
        target = self.readings[index]
        prior = _forward_prior_at(model, inbound, target.time,
                                  self.readings, stop_before=index)
        following = _backward_potential_at(model, boundary, target.time,
                                           self.readings, skip_index=index)
        state = fuse(prior, following)
        return state.mean[0], state.covariance[0][0] + target.noise

    def leave_one_out_all(self, model, inbound, boundary):
        return tuple(self.leave_one_out(model, inbound, boundary, index)
                     for index in range(len(self.readings)))


def zero_information(time):
    return InformationMessage((0.0, 0.0), ((0.0, 0.0), (0.0, 0.0)), time)


def _forward_prior_at(model, inbound, time, readings, *, stop_before=None):
    """Kalman prior at ``time`` using only readings strictly before it."""
    if inbound is None:
        mean, covariance = model.initial_state()
        state = GaussianMessage(mean, covariance, readings[0].time)
    else:
        state = inbound
    limit = len(readings) if stop_before is None else stop_before
    for reading in readings[:limit]:
        if reading.time >= time:
            break
        delta = reading.time - state.time
        if delta > 0.0:
            state = GaussianMessage(
                model.predict_mean(state.mean, delta),
                model.predict_covariance(state.covariance, delta),
                reading.time)
        state, _, _ = kalman_update(state, reading.value, reading.noise)
    delta = time - state.time
    if delta > 0.0:
        state = GaussianMessage(
            model.predict_mean(state.mean, delta),
            model.predict_covariance(state.covariance, delta), time)
    return state


def _backward_potential_at(model, boundary, time, readings, *,
                           skip_index=None):
    """Information potential at ``time`` from observations at/after it."""
    current = boundary
    index = len(readings) - 1
    while index >= 0 and readings[index].time >= time:
        reading = readings[index]
        current = InformationMessage(current.info_vector,
                                     current.info_matrix, reading.time)
        if index != skip_index:
            current = information_update(current, reading.value,
                                         reading.noise)
        if index > 0 and readings[index - 1].time >= time:
            delta = reading.time - readings[index - 1].time
            transition, process_noise = model.transition(delta)
            current = information_predict(current, transition, process_noise)
            current = InformationMessage(current.info_vector,
                                         current.info_matrix,
                                         readings[index - 1].time)
        elif readings[index].time > time:
            # Last hop lands on the (non-reading) query time.
            delta = reading.time - time
            transition, process_noise = model.transition(delta)
            current = information_predict(current, transition, process_noise)
            current = InformationMessage(current.info_vector,
                                         current.info_matrix, time)
        index -= 1
    return InformationMessage(current.info_vector, current.info_matrix, time)

"""Fixed-size boundary messages exchanged between segments and the center.

Two equivalent Gaussian representations are used:

* :class:`GaussianMessage` carries ``N(m, P)`` and is used by the forward
  Kalman filter.
* :class:`InformationMessage` carries the information-form potential
  ``exp(-1/2 x' J x + h' x)`` and is used by the backward (two-filter)
  pass. An all-zero potential is the natural open boundary at the end of
  the monitoring period.

Every message is a length-two vector plus a 2x2 matrix, independently of how
many readings a segment holds.
"""
from dataclasses import dataclass

from .linalg import add, inverse, matmul, matvec, subtract, symmetrize, transpose


@dataclass(frozen=True, slots=True)
class GaussianMessage:
    mean: tuple
    covariance: tuple
    time: float


@dataclass(frozen=True, slots=True)
class InformationMessage:
    info_vector: tuple
    info_matrix: tuple
    time: float


def kalman_update(message, value, noise_variance):
    """Incorporate y = H x + eps with H = (1, 0)."""
    innovation_variance = message.covariance[0][0] + noise_variance
    gain = tuple(message.covariance[i][0] / innovation_variance
                 for i in range(len(message.mean)))
    innovation = value - message.mean[0]
    mean = tuple(message.mean[i] + gain[i] * innovation
                 for i in range(len(message.mean)))
    dimension = len(message.mean)
    covariance = [list(row) for row in message.covariance]
    for i in range(dimension):
        for j in range(dimension):
            covariance[i][j] -= gain[i] * message.covariance[0][j]
    return (GaussianMessage(tuple(mean),
                            symmetrize(tuple(map(tuple, covariance))),
                            message.time),
            innovation, innovation_variance)


def information_update(message, value, noise_variance):
    """Add the likelihood of y = H x + eps with H = (1, 0)."""
    precision = 1.0 / noise_variance
    info_matrix = add(message.info_matrix,
                      ((precision, 0.0), (0.0, 0.0)))
    info_vector = (message.info_vector[0] + precision * value,
                   message.info_vector[1])
    return InformationMessage(tuple(info_vector), info_matrix, message.time)


def information_predict(message, transition, process_noise):
    """Push a backward information potential at t_{k+1} back to t_k.

    With x_{k+1} = A x_k + q, q ~ N(0, Q), assemble the joint precision of
    (x_k, x_{k+1}) under the transition and take its Schur complement::

        S11 = A' Q^{-1} A          S12 = -A' Q^{-1}
        S22 = Q^{-1} + J
        J_k = S11 - S12 S22^{-1} S21
        h_k = -S12 S22^{-1} h
    """
    inverse_noise = inverse(process_noise)
    s11 = matmul(matmul(transpose(transition), inverse_noise), transition)
    s12 = matmul(transpose(transition), _negate(inverse_noise))
    s22 = add(inverse_noise, message.info_matrix)
    s22_inverse = inverse(s22)
    info_matrix = subtract(
        s11, matmul(matmul(s12, s22_inverse), transpose(s12)))
    info_vector = matvec(matmul(_negate(s12), s22_inverse),
                         message.info_vector)
    return InformationMessage(tuple(info_vector), symmetrize(info_matrix),
                              message.time)


def _negate(matrix):
    return tuple(tuple(-value for value in row) for row in matrix)


def gaussian_to_information(message):
    precision = inverse(message.covariance)
    return InformationMessage(matvec(precision, message.mean), precision,
                              message.time)


def information_to_gaussian(message):
    covariance = inverse(message.info_matrix)
    return GaussianMessage(matvec(covariance, message.info_vector),
                           symmetrize(covariance), message.time)

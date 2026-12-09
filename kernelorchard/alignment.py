"""Bayesian alignment of stations with uncertain candidate placements.

The joint model is::

    z_s ~ Categorical(pi_s)                    # one placement per station
    f(x) = phi(x)^T beta, beta ~ N(0, Q^{-1})   # finite-dimensional spatial GP
    y_{sk} = f(x_{s,z_s}) + epsilon_{sk},       # shared placement for station s
             epsilon_{sk} ~ N(0, sigma^2_{sk})

For every joint placement assignment the code evaluates the exact Gaussian
marginal likelihood.  Assignment posterior weights are then normalized and
used to form both station placement marginals and the mixture posterior over
multiple map queries.  The mixture covariance contains both within-assignment
GP uncertainty and between-assignment placement uncertainty.
"""

from dataclasses import dataclass
from itertools import product
from math import exp, fsum, isfinite, log, pi
from typing import Any, Sequence

from .features import FiniteGP, as_finite_gp
from .joint import joint_prediction
from .kernels import Kernel
from .likelihood import log_likelihood
from .packets import ExchangeReport, StationPacket, build_station_packets, exchange_report
from .point import point
from .station import Station, as_stations
from .triangular import lower_solve, transpose_solve
from .fit import fit
from .dataset import Dataset
from .observation import Observation
from .jitter import stabilized_factor


@dataclass(frozen=True, slots=True)
class JointMapPrediction:
    """Means and joint covariance after marginalizing placement uncertainty."""

    means: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class _FiniteAssignmentFit:
    assignment: tuple[int, ...]
    factor: tuple[tuple[float, ...], ...]
    beta_mean: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _KernelAssignmentFit:
    assignment: tuple[int, ...]
    model: Any


class AlignmentResult:
    """Posterior placement beliefs and placement-marginalized map prediction."""

    def __init__(
        self,
        *,
        kind: str,
        dimension: int | None,
        station_ids: tuple[str, ...],
        candidate_keys: tuple[tuple[str, ...], ...],
        assignments: tuple[tuple[int, ...], ...],
        raw_log_weights: tuple[float, ...],
        weights: tuple[float, ...],
        probabilities: tuple[tuple[float, ...], ...],
        fits: tuple[Any, ...],
        gp: Any,
        exchange: ExchangeReport | None = None,
        query_locations: tuple[tuple[float, ...], ...] = (),
        prediction: JointMapPrediction | None = None,
    ) -> None:
        self.kind = kind
        self.dimension = dimension
        self.station_ids = station_ids
        self.candidate_keys = candidate_keys
        self.assignments = assignments
        self.raw_log_weights = raw_log_weights
        self.weights = weights
        self.probabilities = probabilities
        self.fits = fits
        self.gp = gp
        self.exchange = exchange
        self.query_locations = query_locations
        self.prediction = prediction

    @property
    def placement_probabilities(self) -> tuple[tuple[float, ...], ...]:
        """Posterior probability of each candidate, in station/candidate order."""
        return self.probabilities

    @property
    def assignment_weights(self) -> tuple[float, ...]:
        """Normalized posterior weight of each enumerated joint assignment."""
        return self.weights

    @property
    def means(self) -> tuple[float, ...] | None:
        return None if self.prediction is None else self.prediction.means

    @property
    def covariance(self) -> tuple[tuple[float, ...], ...] | None:
        return None if self.prediction is None else self.prediction.covariance

    def probability(self, station_id: str, placement_key: str) -> float:
        try:
            station_index = self.station_ids.index(station_id)
            candidate_index = self.candidate_keys[station_index].index(placement_key)
        except ValueError as exc:
            raise KeyError(f'unknown station/placement: {station_id!r}/{placement_key!r}') from exc
        return self.probabilities[station_index][candidate_index]

    def joint_prediction(self, locations: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
        """Return ``(means, covariance)`` for map queries.

        The covariance is the exact discrete-mixture covariance over the
        enumerated joint placement assignments.
        """
        query_points = tuple(point(location) for location in locations)
        if self.dimension is not None and any(len(item) != self.dimension for item in query_points):
            raise ValueError('query dimension differs from unified map dimension')
        if not query_points:
            return (), ()

        conditionals = []
        for fit in self.fits:
            if self.kind == 'finite':
                conditionals.append(_finite_conditional(self.gp, fit, query_points))
            else:
                means, covariance = joint_prediction(fit.model, query_points)
                conditionals.append((means, covariance))
        return _mix_predictions(self.weights, conditionals)

    def __repr__(self) -> str:
        return (
            f'AlignmentResult(stations={len(self.station_ids)}, '
            f'assignments={len(self.assignments)}, kind={self.kind!r})'
        )


def align_stations(
    stations: Sequence[Station | dict[str, Any]],
    gp: Kernel | FiniteGP | Any,
    query_locations: Sequence[Sequence[float]] = (),
    *,
    normalize: bool = False,
    max_jitter: float = 1e-5,
    jitter: float = 1e-10,
) -> AlignmentResult:
    """Update all station placement beliefs and optionally predict map queries.

    ``gp`` may be an existing :class:`~kernelorchard.Kernel`, in which case each
    joint assignment is fitted with the dense GP implementation, or a
    :class:`FiniteGP` / compatible feature GP, in which case additive station
    packets are used.
    """
    station_tuple = as_stations(stations)
    query_points = tuple(point(location) for location in query_locations)
    if isinstance(gp, Kernel):
        return _align_with_kernel(
            station_tuple, gp, query_points, normalize=normalize, max_jitter=max_jitter
        )
    finite_gp = as_finite_gp(gp)
    packets = build_station_packets(station_tuple, finite_gp)
    return align_packets(packets, finite_gp, query_points, jitter=jitter)


def align_packets(
    packets: Sequence[StationPacket],
    gp: FiniteGP | Any,
    query_locations: Sequence[Sequence[float]] = (),
    *,
    jitter: float = 1e-10,
) -> AlignmentResult:
    """Align stations from exchange packets without accessing raw readings."""
    packet_tuple = tuple(packets)
    if not packet_tuple:
        raise ValueError('at least one station packet is required')
    finite_gp = as_finite_gp(gp)
    feature_dimension = finite_gp.feature_dimension
    if any(packet.feature_dimension != feature_dimension for packet in packet_tuple):
        raise ValueError('packet feature dimension differs from the finite GP')

    query_points = tuple(point(location) for location in query_locations)
    dimension = finite_gp.dimension
    if dimension is not None and any(len(item) != dimension for item in query_points):
        raise ValueError('query dimension differs from finite GP map dimension')

    active = _active_assignments(
        [packet.candidates for packet in packet_tuple],
        lambda candidate: candidate.prior,
    )
    station_ids = tuple(packet.station_id for packet in packet_tuple)
    candidate_keys = tuple(tuple(candidate.key for candidate in packet.candidates)
                           for packet in packet_tuple)

    identity = tuple(tuple(1.0 if i == j else 0.0 for j in range(feature_dimension))
                    for i in range(feature_dimension))
    prior_precision = finite_gp.prior_precision if finite_gp.prior_precision is not None else identity
    q_factor, _ = stabilized_factor(prior_precision, max_jitter=jitter)
    logdet_q = 2.0 * fsum(log(row[i]) for i, row in enumerate(q_factor))
    logdet_noise = fsum(packet.noise_log_determinant for packet in packet_tuple)
    observation_count = sum(packet.reading_count for packet in packet_tuple)

    fits: list[_FiniteAssignmentFit] = []
    raw_log_weights: list[float] = []

    for assignment, log_prior in active:
        precision = [list(row) for row in prior_precision]
        linear = [0.0] * feature_dimension
        quadratic = 0.0

        for station_index, candidate_index in enumerate(assignment):
            candidate = packet_tuple[station_index].candidates[candidate_index]
            phi = candidate.feature
            weight = candidate.precision_weight
            weighted_value = candidate.weighted_value_sum
            quadratic += candidate.weighted_square_sum

            for a in range(feature_dimension):
                linear[a] += weighted_value * phi[a]
                precision[a][a] += weight * phi[a] * phi[a]
                for b in range(a + 1, feature_dimension):
                    contribution = weight * phi[a] * phi[b]
                    precision[a][b] += contribution
                    precision[b][a] += contribution

        a_factor, _ = stabilized_factor(tuple(map(tuple, precision)), max_jitter=jitter)
        logdet_a = 2.0 * fsum(log(row[i]) for i, row in enumerate(a_factor))
        beta_mean = transpose_solve(a_factor, lower_solve(a_factor, tuple(linear)))
        linear_quadratic = fsum(linear[i] * beta_mean[i] for i in range(feature_dimension))

        # Gaussian linear-model marginal likelihood after integrating beta.
        log_evidence = -0.5 * (
            observation_count * log(2.0 * pi)
            + logdet_noise
            - logdet_q
            + quadratic
            - linear_quadratic
            + logdet_a
        )
        raw_log_weights.append(log_evidence + log_prior)
        fits.append(_FiniteAssignmentFit(assignment, a_factor, beta_mean))

    weights, probabilities = _normalize_and_marginals(
        raw_log_weights, [fit.assignment for fit in fits],
        [len(packet.candidates) for packet in packet_tuple],
    )
    exchange = exchange_report(packet_tuple)
    result = AlignmentResult(
        kind='finite',
        dimension=dimension,
        station_ids=station_ids,
        candidate_keys=candidate_keys,
        assignments=tuple(fit.assignment for fit in fits),
        raw_log_weights=tuple(raw_log_weights),
        weights=weights,
        probabilities=probabilities,
        fits=tuple(fits),
        gp=finite_gp,
        exchange=exchange,
        query_locations=query_points,
    )
    if query_points:
        means, covariance = result.joint_prediction(query_points)
        result.prediction = JointMapPrediction(means, covariance)
    return result


def aligned_joint_prediction(
    alignment: AlignmentResult,
    locations: Sequence[Sequence[float]],
) -> tuple[tuple[float, ...], tuple[tuple[float, ...], ...]]:
    """Functional counterpart of :meth:`AlignmentResult.joint_prediction`."""
    return alignment.joint_prediction(locations)


def _align_with_kernel(
    stations: tuple[Station, ...],
    kernel: Kernel,
    query_points: tuple[tuple[float, ...], ...],
    *,
    normalize: bool,
    max_jitter: float,
) -> AlignmentResult:
    dimension = stations[0].dimension
    if len(kernel.scales) != dimension:
        raise ValueError('kernel and unified-map dimensions differ')
    if any(len(location) != dimension for location in query_points):
        raise ValueError('query dimension differs from unified map dimension')

    active = _active_assignments(
        [station.placements for station in stations],
        lambda placement: placement.prior,
    )
    station_ids = tuple(station.station_id for station in stations)
    candidate_keys = tuple(tuple(placement.key for placement in station.placements)
                           for station in stations)

    fits: list[_KernelAssignmentFit] = []
    raw_log_weights: list[float] = []
    for assignment, log_prior in active:
        records = []
        for station_index, candidate_index in enumerate(assignment):
            placement = stations[station_index].placements[candidate_index]
            for reading in stations[station_index].readings:
                records.append(Observation(placement.location, reading.value, reading.noise))
        data = Dataset(dimension, tuple(records))
        model = fit(data, kernel, normalize=normalize, max_jitter=max_jitter)
        raw_log_weights.append(log_likelihood(model) + log_prior)
        fits.append(_KernelAssignmentFit(assignment, model))

    weights, probabilities = _normalize_and_marginals(
        raw_log_weights, [fit.assignment for fit in fits],
        [len(station.placements) for station in stations],
    )
    result = AlignmentResult(
        kind='kernel',
        dimension=dimension,
        station_ids=station_ids,
        candidate_keys=candidate_keys,
        assignments=tuple(fit.assignment for fit in fits),
        raw_log_weights=tuple(raw_log_weights),
        weights=weights,
        probabilities=probabilities,
        fits=tuple(fits),
        gp=kernel,
        query_locations=query_points,
    )
    if query_points:
        means, covariance = result.joint_prediction(query_points)
        result.prediction = JointMapPrediction(means, covariance)
    return result


def _active_assignments(candidate_groups: Sequence[Sequence[Any]], prior_getter: Any):
    normalized_groups = []
    for group in candidate_groups:
        priors = tuple(float(prior_getter(candidate)) for candidate in group)
        total = fsum(priors)
        if not isfinite(total) or total <= 0.0:
            raise ValueError('each station must have at least one positive placement prior')
        normalized_groups.append(tuple(prior / total for prior in priors))

    active = []
    for assignment in product(*(range(len(group)) for group in normalized_groups)):
        log_prior = 0.0
        possible = True
        for station_index, candidate_index in enumerate(assignment):
            prior = normalized_groups[station_index][candidate_index]
            if prior <= 0.0:
                possible = False
                break
            log_prior += log(prior)
        if possible:
            active.append((tuple(assignment), log_prior))
    if not active:
        raise ValueError('no joint placement assignment has positive prior probability')
    return tuple(active)


def _normalize_and_marginals(
    raw_log_weights: Sequence[float],
    assignments: Sequence[tuple[int, ...]],
    candidate_counts: Sequence[int],
) -> tuple[tuple[float, ...], tuple[tuple[float, ...], ...]]:
    maximum = max(raw_log_weights)
    shifted = tuple(exp(value - maximum) for value in raw_log_weights)
    total = fsum(shifted)
    weights = tuple(value / total for value in shifted)

    probabilities = []
    for station_index, candidate_count in enumerate(candidate_counts):
        beliefs = [0.0] * candidate_count
        for weight, assignment in zip(weights, assignments, strict=True):
            beliefs[assignment[station_index]] += weight
        probabilities.append(tuple(beliefs))
    return weights, tuple(probabilities)


def _mix_predictions(
    weights: Sequence[float],
    conditionals: Sequence[tuple[tuple[float, ...], tuple[tuple[float, ...], ...]]],
) -> tuple[tuple[float, ...], tuple[tuple[float, ...], ...]]:
    query_count = len(conditionals[0][0])
    if query_count == 0:
        return (), ()
    means = tuple(
        fsum(weight * conditional_means[query_index]
             for weight, (conditional_means, _) in zip(weights, conditionals, strict=True))
        for query_index in range(query_count)
    )
    covariance = [[0.0] * query_count for _ in range(query_count)]
    for i in range(query_count):
        for j in range(i + 1):
            within = fsum(
                weight * conditional_covariance[i][j]
                for weight, (_, conditional_covariance) in zip(weights, conditionals, strict=True)
            )
            between = fsum(
                weight
                * (conditional_means[i] - means[i])
                * (conditional_means[j] - means[j])
                for weight, (conditional_means, _) in zip(weights, conditionals, strict=True)
            )
            value = within + between
            covariance[i][j] = value
            covariance[j][i] = value
    return means, tuple(map(tuple, covariance))


def _finite_conditional(
    gp: FiniteGP,
    fit: _FiniteAssignmentFit,
    locations: Sequence[Sequence[float]],
) -> tuple[tuple[float, ...], tuple[tuple[float, ...], ...]]:
    query_features = [gp.features(location) for location in locations]
    means = tuple(_dot(phi, fit.beta_mean) for phi in query_features)
    bases = [lower_solve(fit.factor, phi) for phi in query_features]
    covariance = tuple(
        tuple(_dot(bases[i], bases[j]) for j in range(len(query_features)))
        for i in range(len(query_features))
    )
    return means, covariance


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return fsum(a * b for a, b in zip(left, right, strict=True))


# Compatibility/domain aliases.
StationAlignment = AlignmentResult
align = align_stations
station_align = align_stations
update_station_placements = align_stations
infer_map_placements = align_stations
joint_map_prediction = aligned_joint_prediction
aligned_map_prediction = aligned_joint_prediction

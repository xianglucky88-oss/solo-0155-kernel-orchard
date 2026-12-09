"""Linear-in-repeats grouped Gaussian-process state.

Co-located measurements share one latent site response.  Their errors are
independent and may have different variances.  The individual measurements are
retained for the full likelihood and per-record leave-one-out diagnostics;
only the fixed number of distinct sites participates in the dense solve.
"""

from dataclasses import dataclass
from math import fsum, isfinite, log, pi

from .cholesky import NotPositiveDefinite, cholesky
from .variance import variance_of
from .triangular import lower_solve, transpose_solve


@dataclass(frozen=True, slots=True)
class GroupedBackend:
    site_locations: tuple[tuple[float, ...], ...]
    kernel_matrix: tuple[tuple[float, ...], ...]
    site_of_record: tuple[int, ...]
    targets: tuple[float, ...]
    base_noise: tuple[float, ...]
    effective_noise: tuple[float, ...]
    weights: tuple[float, ...]
    group_indices: tuple[tuple[int, ...], ...]
    group_weight: tuple[float, ...]
    group_target_sum: tuple[float, ...]
    group_mean: tuple[float, ...]
    factor: tuple[tuple[float, ...], ...]
    group_alpha: tuple[float, ...]
    jitter: float
    residual_quadratic: float
    aggregated_quadratic: float
    normalized_log_determinant: float

    @property
    def quadratic(self):
        return self.residual_quadratic + self.aggregated_quadratic

    def site_cross_covariance(self, kernel, location):
        return tuple(kernel(site, location) for site in self.site_locations)

    def log_likelihood(self, scaling):
        count = len(self.site_of_record)
        normalized = -0.5 * (
            count * log(2.0 * pi)
            + self.normalized_log_determinant
            + self.quadratic
        )
        return normalized - count * log(scaling.scale)

    def loo_prediction(self, record, index, scaling):
        """Predict one reading after removing only that reading.

        Other readings at the same site remain in the group sufficient
        statistic.  The compact site system is re-solved for each record;
        with the number of sites fixed this is linear in the number of
        readings.
        """
        group = self.site_of_record[index]

        if len(self.group_indices[group]) == 1:
            remaining_sites = [g for g in range(len(self.site_locations))
                               if g != group]
            covariance = tuple(
                tuple(
                    self.kernel_matrix[g][h]
                    + (1.0 / self.group_weight[g] if g == h else 0.0)
                    for h in remaining_sites
                )
                for g in remaining_sites
            )
            targets = tuple(self.group_mean[g] for g in remaining_sites)
            cross = tuple(self.kernel_matrix[group][h] for h in remaining_sites)
            factor = cholesky(covariance)
            group_alpha = transpose_solve(
                factor, lower_solve(factor, targets)
            )
            mean_normalized = fsum(
                value * alpha for value, alpha in zip(cross, group_alpha, strict=True)
            )
            basis = lower_solve(factor, cross)
            latent_variance = variance_of(self.kernel_matrix[group][group], basis)
        else:
            remaining_weight = self.group_weight[group] - self.weights[index]
            remaining_sum = (
                self.group_target_sum[group]
                - self.targets[index] * self.weights[index]
            )
            remaining_mean = remaining_sum / remaining_weight

            covariance = [
                [self.kernel_matrix[g][h] for h in range(len(self.site_locations))]
                for g in range(len(self.site_locations))
            ]
            for g in range(len(self.site_locations)):
                aggregate_variance = (
                    1.0 / remaining_weight if g == group
                    else 1.0 / self.group_weight[g]
                )
                covariance[g][g] += aggregate_variance

            targets = list(self.group_mean)
            targets[group] = remaining_mean
            factor = cholesky(tuple(map(tuple, covariance)))
            group_alpha = transpose_solve(
                factor, lower_solve(factor, tuple(targets))
            )
            cross = self.kernel_matrix[group]
            mean_normalized = fsum(
                value * alpha for value, alpha in zip(cross, group_alpha, strict=True)
            )
            basis = lower_solve(factor, cross)
            latent_variance = variance_of(self.kernel_matrix[group][group], basis)

        mean = scaling.decode(mean_normalized)
        # The held-out reading carries its own raw measurement variance.  The
        # fit's artificial jitter is a normalized covariance shift and is
        # converted back through the full-batch scale.
        measurement_variance = record.noise + scaling.variance(self.jitter)
        variance = scaling.variance(latent_variance) + measurement_variance
        return mean, variance


def grouped_is_supported(data, scaling):
    """The Woodbury/aggregation path needs strictly positive normalized noise."""
    return all(scaling.noise(record.noise) > 0.0 for record in data.records)


def _solution(data, kernel, scaling, jitter):
    records = data.records
    site_map = {}
    site_locations = []
    site_of_record = []
    group_indices = []

    targets = []
    base_noise = []
    effective_noise = []
    weights = []

    for index, record in enumerate(records):
        group = site_map.get(record.location)
        if group is None:
            group = len(site_locations)
            site_map[record.location] = group
            site_locations.append(record.location)
            group_indices.append([index])
        else:
            group_indices[group].append(index)

        target = scaling.encode(record.value)
        noise = scaling.noise(record.noise)
        effective = noise + jitter
        weight = 1.0 / effective

        site_of_record.append(group)
        targets.append(target)
        base_noise.append(noise)
        effective_noise.append(effective)
        weights.append(weight)

    k = len(site_locations)
    kernel_matrix = tuple(
        tuple(kernel(left, right) for right in site_locations)
        for left in site_locations
    )

    group_weight = []
    group_target_sum = []
    group_mean = []
    for indices in group_indices:
        weight_sum = fsum(weights[i] for i in indices)
        target_sum = fsum(targets[i] * weights[i] for i in indices)
        mean = target_sum / weight_sum
        group_weight.append(weight_sum)
        group_target_sum.append(target_sum)
        group_mean.append(mean)

    # The weighted mean of a site's repeats is a sufficient aggregate.  Its
    # independent error variance is the reciprocal of the total precision.
    aggregated_covariance = [
        [kernel_matrix[g][h] for h in range(k)]
        for g in range(k)
    ]
    for g, weight_sum in enumerate(group_weight):
        aggregated_covariance[g][g] += 1.0 / weight_sum
    factor = cholesky(tuple(map(tuple, aggregated_covariance)))

    projected = lower_solve(factor, tuple(group_mean))
    group_alpha = transpose_solve(factor, projected)

    residual_quadratic = fsum(
        weights[i] * (targets[i] - group_mean[site_of_record[i]]) ** 2
        for i in range(len(records))
    )
    aggregated_quadratic = fsum(
        group_mean[g] * group_alpha[g] for g in range(k)
    )

    log_determinant = fsum(log(noise) for noise in effective_noise)
    log_determinant += 2.0 * fsum(log(row[g]) for g, row in enumerate(factor))
    log_determinant += fsum(log(weight_sum) for weight_sum in group_weight)

    return GroupedBackend(
        site_locations=tuple(site_locations),
        kernel_matrix=kernel_matrix,
        site_of_record=tuple(site_of_record),
        targets=tuple(targets),
        base_noise=tuple(base_noise),
        effective_noise=tuple(effective_noise),
        weights=tuple(weights),
        group_indices=tuple(tuple(indices) for indices in group_indices),
        group_weight=tuple(group_weight),
        group_target_sum=tuple(group_target_sum),
        group_mean=tuple(group_mean),
        factor=factor,
        group_alpha=group_alpha,
        jitter=jitter,
        residual_quadratic=residual_quadratic,
        aggregated_quadratic=aggregated_quadratic,
        normalized_log_determinant=log_determinant,
    )


def build_grouped_backend(data, kernel, scaling, *, max_jitter=1e-5):
    if not isfinite(max_jitter) or max_jitter < 0:
        raise ValueError('invalid jitter limit')

    try:
        return _solution(data, kernel, scaling, 0.0)
    except NotPositiveDefinite as initial_failure:
        if not max_jitter:
            raise

    # The stabilization schedule is the same as the dense implementation.
    # Its scale is the largest diagonal of the complete observation matrix;
    # every record's diagonal consists of the same site kernel variance plus
    # that record's normalized measurement variance.
    scale = max(
        kernel.variance + scaling.noise(record.noise)
        for record in data.records
    ) if data.records else kernel.variance
    jitter = min(max_jitter, max(1e-15, 1e-12 * scale))

    while True:
        try:
            return _solution(data, kernel, scaling, jitter)
        except NotPositiveDefinite as failure:
            if jitter == max_jitter:
                raise NotPositiveDefinite('jitter limit reached') from failure
            jitter = min(max_jitter, jitter * 10.0)

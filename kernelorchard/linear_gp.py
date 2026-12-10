"""Linear-functional covariance and posterior calculations.

The same algebra covers ordinary point observations, signed survey receipts,
single point queries, and arbitrary weighted combination queries.
"""

from math import fsum

from .batch import SurveyBatch, record_terms
from .observation import Observation
from .point import point
from .receipts import Receipt
from .triangular import lower_solve
from .variance import variance_of
from .weighted import (
    WeightedCombination,
    _number,
    coerce_terms,
    is_coordinate,
    parse_terms,
)


class JointPrediction(tuple):
    """``(means, covariance)`` with convenient attribute access."""

    def __new__(cls, means, covariance):
        means = tuple(float(mean) for mean in means)
        covariance = tuple(tuple(float(value) for value in row) for row in covariance)
        return super().__new__(cls, (means, covariance))

    @property
    def means(self) -> tuple[float, ...]:
        return self[0]

    @property
    def covariance(self) -> tuple[tuple[float, ...], ...]:
        return self[1]

    @property
    def matrix(self) -> tuple[tuple[float, ...], ...]:
        return self[1]


def terms_of(record):
    return record_terms(record)


def query_terms(query, dimension):
    """Normalize one point or weighted-combination query."""
    if isinstance(query, Observation):
        terms = ((query.location, 1.0),)
    elif isinstance(query, (WeightedCombination, Receipt)):
        terms = query.terms
    elif isinstance(query, dict):
        if "terms" in query:
            terms = coerce_terms(query["terms"])
        elif "locations" in query or "positions" in query:
            locations = query.get("locations", query.get("positions"))
            terms = parse_terms(locations=locations, weights=query.get("weights"))
        elif "location" in query:
            terms = ((point(query["location"]), float(query.get("weight", 1.0))),)
        else:
            terms = coerce_terms(query)
    elif isinstance(query, (tuple, list)):
        if is_coordinate(query):
            terms = ((point(query), 1.0),)
        elif len(query) == 2 and _looks_like_location_weight_groups(query):
            terms = parse_terms(query[0], query[1])
        elif len(query) == 2 and is_coordinate(query[0]) and _number(query[1]):
            terms = ((point(query[0]), float(query[1])),)
        else:
            terms = coerce_terms(query)
    else:
        raise ValueError("queries must be coordinates, WeightedCombination, or Receipt")

    for location, _weight in terms:
        if len(location) != dimension:
            raise ValueError("query dimension mismatch")
    return terms


def _looks_like_location_weight_groups(query):
    locations, weights = query
    location_group = (
        isinstance(locations, (tuple, list))
        and len(locations) > 0
        and all(is_coordinate(location) for location in locations)
    )
    weight_group = (
        isinstance(weights, (tuple, list))
        and len(weights) > 0
        and all(_number(weight) for weight in weights)
    )
    return location_group and weight_group and len(locations) == len(weights)


def functional_kernel(left_terms, right_terms, kernel):
    """Covariance between two linear functionals of the latent field."""
    return fsum(
        left_weight * right_weight * kernel(left_location, right_location)
        for left_location, left_weight in left_terms
        for right_location, right_weight in right_terms
    )


def observation_matrix(records, kernel, scaling):
    """Covariance of all observed scalar functionals plus their noises."""
    count = len(records)
    matrix = [[0.0] * count for _ in range(count)]
    term_cache = [record_terms(record) for record in records]
    for i in range(count):
        for j in range(i + 1):
            value = functional_kernel(term_cache[i], term_cache[j], kernel)
            if i == j:
                value += scaling.noise(records[i].noise)
            matrix[i][j] = matrix[j][i] = value
    return tuple(map(tuple, matrix))


def cross_matrix(records, query_terms_list, kernel):
    """Cross-covariance ``K(query_functionals, observation_functionals)``."""
    record_terms_cache = [record_terms(record) for record in records]
    return tuple(
        tuple(
            functional_kernel(query_terms, record_terms, kernel)
            for record_terms in record_terms_cache
        )
        for query_terms in query_terms_list
    )


def prior_matrix(query_terms_list, kernel):
    """Prior covariance of the requested latent functionals."""
    count = len(query_terms_list)
    matrix = [[0.0] * count for _ in range(count)]
    for i in range(count):
        for j in range(i + 1):
            value = functional_kernel(query_terms_list[i], query_terms_list[j], kernel)
            matrix[i][j] = matrix[j][i] = value
    return tuple(map(tuple, matrix))


def model_dimension(model):
    batch = getattr(model, "batch", None)
    if isinstance(batch, SurveyBatch):
        return batch.dimension
    return model.data.dimension


def _decode_functional_mean(scaling, terms, normalized_mean):
    # The pointwise output transform is f(x) = center + scale * g(x).
    # Applying it to sum(weight * f(x)) gives center * sum(weight).
    total_weight = fsum(weight for _, weight in terms)
    return scaling.center * total_weight + scaling.scale * normalized_mean


def posterior_queries(model, queries):
    """Return posterior means and covariance for mixed point/weighted queries."""
    records = model.batch.records if hasattr(model, "batch") else model.data.records
    dimension = model_dimension(model)
    normalized_queries = [query_terms(query, dimension) for query in queries]

    cross = cross_matrix(records, normalized_queries, model.kernel)
    bases = []
    means = []
    for query_cross in cross:
        basis = lower_solve(model.factor, query_cross)
        bases.append(basis)
        means.append(
            fsum(
                value * coefficient
                for value, coefficient in zip(query_cross, model.alpha, strict=True)
            )
        )

    prior = prior_matrix(normalized_queries, model.kernel)
    count = len(normalized_queries)
    covariance = [[0.0] * count for _ in range(count)]
    for i in range(count):
        for j in range(i + 1):
            residual = prior[i][j] - fsum(
                bases[i][k] * bases[j][k] for k in range(len(bases[i]))
            )
            if i == j:
                residual = variance_of(prior[i][i], bases[i])
            covariance[i][j] = covariance[j][i] = residual

    means = tuple(
        _decode_functional_mean(model.scaling, terms, mean)
        for terms, mean in zip(normalized_queries, means, strict=True)
    )
    covariance = tuple(
        tuple(model.scaling.variance(value) for value in row) for row in covariance
    )
    return JointPrediction(means, covariance)


def predict_functional(model, query):
    means, covariance = posterior_queries(model, [query])
    return means[0], covariance[0][0]


def is_functional_query(query) -> bool:
    """Whether *query* is an explicit weighted combination rather than a point."""
    return isinstance(query, (WeightedCombination, Receipt))

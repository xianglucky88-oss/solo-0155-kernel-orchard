"""Signed weighted functionals of a Gaussian process.

A weighted combination is represented by ``(location, weight)`` terms.  A
ordinary point observation is the special case with one term and weight one.
The representation is shared by line receipts and by prediction queries.
"""

from dataclasses import dataclass
from math import isfinite

from .point import point

Number = int | float


@dataclass(frozen=True, slots=True)
class WeightedTerm:
    """One coordinate and its signed linear weight."""

    location: tuple[float, ...]
    weight: float

    def __post_init__(self):
        object.__setattr__(self, "location", point(self.location))
        weight = float(self.weight)
        if not isfinite(weight):
            raise ValueError("weights must be finite")
        object.__setattr__(self, "weight", weight)


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def is_coordinate(value) -> bool:
    """Return whether *value* looks like one finite coordinate tuple."""
    return (
        isinstance(value, (tuple, list))
        and len(value) > 0
        and all(_number(item) for item in value)
    )


def is_term_pair(value) -> bool:
    """Return whether *value* is ``(coordinate, weight)``."""
    return (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and isinstance(value[0], (tuple, list))
        and _number(value[1])
    )


def finite_weight(value) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("weights must be finite numbers") from exc
    if not isfinite(result):
        raise ValueError("weights must be finite numbers")
    return result


def coerce_terms(items) -> tuple[tuple[tuple[float, ...], float], ...]:
    """Normalize term pairs from several convenient input forms."""
    if isinstance(items, WeightedCombination):
        return items.terms
    if isinstance(items, WeightedTerm):
        return ((items.location, items.weight),)
    if is_term_pair(items):
        return ((point(items[0]), finite_weight(items[1])),)
    if is_coordinate(items):
        return ((point(items), 1.0),)
    if isinstance(items, dict):
        items = items.items()

    terms = []
    for item in items:
        if isinstance(item, WeightedTerm):
            location, weight = item.location, item.weight
        elif is_term_pair(item):
            location = point(item[0])
            weight = finite_weight(item[1])
        elif is_coordinate(item):
            # A bare coordinate is an unweighted unit contribution.
            location = point(item)
            weight = 1.0
        else:
            raise ValueError(
                "weighted terms must be (location, weight) pairs or coordinates"
            )
        terms.append((location, weight))

    if not terms:
        raise ValueError("a weighted combination requires at least one term")
    return tuple(terms)


def parse_terms(first=None, second=None, *, terms=None, locations=None, weights=None):
    """Parse the flexible constructor forms used by weighted queries."""
    if terms is not None:
        return coerce_terms(terms)

    if locations is not None or weights is not None:
        if locations is None or weights is None:
            raise ValueError("locations and weights must be supplied together")
        if is_coordinate(locations) and _number(weights):
            return ((point(locations), finite_weight(weights)),)
        location_tuple = tuple(point(location) for location in locations)
        weight_tuple = tuple(finite_weight(weight) for weight in weights)
        if len(location_tuple) != len(weight_tuple):
            raise ValueError("locations and weights must have the same length")
        return tuple(zip(location_tuple, weight_tuple))

    if first is None:
        raise ValueError("a weighted combination requires terms")
    if second is None:
        return coerce_terms(first)

    # WeightedCombination(location, weight) for a single term.
    if is_coordinate(first) and _number(second):
        return ((point(first), finite_weight(second)),)

    # WeightedCombination(locations, weights).
    location_tuple = tuple(point(location) for location in first)
    weight_tuple = tuple(finite_weight(weight) for weight in second)
    if len(location_tuple) != len(weight_tuple):
        raise ValueError("locations and weights must have the same length")
    return tuple(zip(location_tuple, weight_tuple))


@dataclass(frozen=True, slots=True, init=False)
class WeightedCombination:
    """A signed linear combination ``sum(weight * latent(location))``."""

    terms: tuple[tuple[tuple[float, ...], float], ...]

    def __init__(self, *args, terms=None, locations=None, positions=None,
                 points=None, weights=None):
        if positions is not None and locations is None:
            locations = positions
        if points is not None:
            if locations is None and weights is not None:
                locations = points
            elif terms is None:
                terms = points
        parsed = parse_terms(*args, terms=terms, locations=locations, weights=weights)
        object.__setattr__(self, "terms", parsed)

    @property
    def locations(self) -> tuple[tuple[float, ...], ...]:
        return tuple(location for location, _ in self.terms)

    @property
    def positions(self) -> tuple[tuple[float, ...], ...]:
        return self.locations

    @property
    def weights(self) -> tuple[float, ...]:
        return tuple(weight for _, weight in self.terms)

    @property
    def total_weight(self) -> float:
        return sum(weight for _, weight in self.terms)

    def __repr__(self):
        return f"WeightedCombination(terms={self.terms!r})"


# Alternative domain names for a signed linear query.
WeightedSum = WeightedCombination
LinearCombination = WeightedCombination
WeightedQuery = WeightedCombination
LinearQuery = WeightedCombination
WeightedExpression = WeightedCombination

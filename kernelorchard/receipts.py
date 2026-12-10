"""Campaign measurement checks and survey-line receipt observations.

A :class:`Receipt` is one scalar observation of a signed weighted functional
of the latent field.  Its individual positions and weights describe the
functional; they are not separate GP observations.
"""

from dataclasses import dataclass
from math import isfinite

from .weighted import (
    WeightedCombination,
    coerce_terms,
    finite_weight,
    is_coordinate,
    parse_terms,
)


def checked_measurements(proposal, supplied):
    measurements = tuple(supplied.items())
    if {key for key, _ in measurements} != set(proposal.keys):
        raise ValueError("measurements must cover the proposed batch exactly")
    if any(not isfinite(value) for _, value in measurements):
        raise ValueError("measurement values must be finite")
    return dict(measurements)


_UNSET = object()


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _is_term_collection(value) -> bool:
    if isinstance(value, (WeightedCombination, Receipt)):
        return True
    if isinstance(value, dict):
        return True
    if isinstance(value, (tuple, list)) and value:
        # A collection of term pairs, or a collection of coordinate tuples.
        return all(
            (isinstance(item, (tuple, list)) and item)
            for item in value
        )
    return False


def _parse_receipt_args(args, value_kw, noise_kw, terms_kw, locations_kw, weights_kw):
    if len(args) == 1 and isinstance(args[0], Receipt):
        old = args[0]
        terms = old.terms if terms_kw is None else parse_terms(terms_kw)
        value = old.value if value_kw is _UNSET else value_kw
        noise = old.noise if noise_kw is _UNSET else noise_kw
        return terms, value, noise

    if terms_kw is not None:
        terms = parse_terms(terms=terms_kw)
        value = value_kw if value_kw is not _UNSET else (args[0] if args else _UNSET)
        noise = noise_kw if noise_kw is not _UNSET else (args[1] if len(args) > 1 else 0.01)
        if value is _UNSET:
            raise ValueError("a receipt requires its measured value")
        return terms, value, noise

    if locations_kw is not None:
        terms = parse_terms(locations=locations_kw, weights=weights_kw)
        value = value_kw if value_kw is not _UNSET else (args[0] if args else _UNSET)
        noise = noise_kw if noise_kw is not _UNSET else (args[1] if len(args) > 1 else 0.01)
        if value is _UNSET:
            raise ValueError("a receipt requires its measured value")
        return terms, value, noise

    count = len(args)
    if count == 0:
        if value_kw is not _UNSET:
            raise ValueError("a receipt requires locations and weights")
        raise ValueError("a receipt requires terms and a measured value")

    if count == 1:
        first = args[0]
        if _is_number(first):
            value = first
            if value_kw is not _UNSET:
                value = value_kw
            raise ValueError("a receipt requires weighted terms as well as its value")
        terms = coerce_terms(first)
        if value_kw is _UNSET:
            raise ValueError("a receipt requires its measured value")
        return terms, value_kw, noise_kw

    if count == 2:
        first, second = args
        if not _is_number(first) and _is_number(second):
            # Receipt(terms, value)
            return coerce_terms(first), second, noise_kw
        if _is_number(first) and not _is_number(second):
            # Receipt(value, terms)
            return coerce_terms(second), first, noise_kw
        if not _is_number(first) and not _is_number(second):
            # Receipt(locations, weights), with value supplied by keyword.
            if value_kw is _UNSET:
                raise ValueError("a receipt requires its measured value")
            return parse_terms(first, second), value_kw, noise_kw
        raise ValueError("invalid receipt constructor arguments")

    if count == 3:
        first, second, third = args
        if not _is_number(first) and not _is_number(second) and _is_number(third):
            # Receipt(locations, weights, value)
            return parse_terms(first, second), third, noise_kw
        if not _is_number(first) and _is_number(second) and _is_number(third):
            # Receipt(terms, value, noise)
            return coerce_terms(first), second, third
        if _is_number(first) and not _is_number(second) and _is_number(third):
            # Receipt(value, terms, noise)
            return coerce_terms(second), first, third
        raise ValueError("invalid receipt constructor arguments")

    if count == 4:
        first, second, third, fourth = args
        if not _is_number(first) and not _is_number(second) and _is_number(third) and _is_number(fourth):
            # Receipt(locations, weights, value, noise)
            return parse_terms(first, second), third, fourth
        if not _is_number(first) and _is_number(second) and _is_number(third):
            # Receipt(terms, value, noise, key)
            return coerce_terms(first), second, third
        raise ValueError("invalid receipt constructor arguments")

    raise ValueError("too many receipt constructor arguments")


@dataclass(frozen=True, slots=True, init=False)
class Receipt:
    """One survey-line receipt: one scalar weighted reading and its noise.

    The canonical keyword form is::

        Receipt(terms=[((0.0,), 1.0), ((1.0,), -1.0)], value=2.5, noise=0.2)

    The common positional form is::

        Receipt(locations=((0.0,), (1.0,)), weights=(1.0, -1.0),
                value=2.5, noise=0.2)
    """

    terms: tuple[tuple[tuple[float, ...], float], ...]
    value: float
    noise: float
    key: str | None

    def __init__(
        self,
        *args,
        value=_UNSET,
        measured_value=_UNSET,
        measurement=_UNSET,
        y=_UNSET,
        noise=0.01,
        noise_variance=_UNSET,
        variance=_UNSET,
        key=None,
        terms=None,
        samples=None,
        locations=None,
        positions=None,
        weights=None,
        receipt_id=None,
        id=None,  # noqa: A002 - convenient archive identifier
        name=None,
        **extra,
    ):
        if extra:
            raise TypeError(f"unexpected receipt arguments: {tuple(extra)}")
        if terms is None and samples is not None:
            terms = samples
        if positions is not None and locations is None:
            locations = positions
        value_choices = [
            candidate
            for candidate in (value, measured_value, measurement, y)
            if candidate is not _UNSET
        ]
        value_keyword = value_choices[0] if value_choices else _UNSET
        if noise_variance is not _UNSET:
            noise = noise_variance
        elif variance is not _UNSET:
            noise = variance
        identifier = key if key is not None else (receipt_id if receipt_id is not None else (id if id is not None else name))

        parsed_terms, parsed_value, parsed_noise = _parse_receipt_args(
            args, value_keyword, noise, terms, locations, weights
        )
        parsed_value = float(parsed_value)
        parsed_noise = float(parsed_noise)
        if not isfinite(parsed_value):
            raise ValueError("receipt measured value must be finite")
        if not isfinite(parsed_noise) or parsed_noise < 0:
            raise ValueError("receipt measurement noise must be a nonnegative variance")
        if identifier is not None and (not isinstance(identifier, str) or not identifier):
            raise ValueError("receipt identifier must be a nonempty string")

        object.__setattr__(self, "terms", parsed_terms)
        object.__setattr__(self, "value", parsed_value)
        object.__setattr__(self, "noise", parsed_noise)
        object.__setattr__(self, "key", identifier)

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

    @property
    def combination(self) -> WeightedCombination:
        return WeightedCombination(terms=self.terms)

    def as_query(self) -> WeightedCombination:
        """Return the latent weighted quantity represented by this receipt."""
        return self.combination

    def __repr__(self):
        return (
            f"Receipt(terms={self.terms!r}, value={self.value!r}, "
            f"noise={self.noise!r}, key={self.key!r})"
        )


# Domain aliases used by callers that prefer the survey terminology.
LineReceipt = Receipt
SurveyReceipt = Receipt
WeightedReceipt = Receipt
WeightedObservation = Receipt
LineObservation = Receipt
SurveyLineReceipt = Receipt

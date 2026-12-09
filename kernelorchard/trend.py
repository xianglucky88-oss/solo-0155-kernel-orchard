"""Experimenter-specified background trend spaces."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class Trend:
    """Basis of callables spanning the allowed background trend space.

    The fitted mean is an unknown linear combination of the basis; only the
    spanned space matters, never the chosen coordinates. ``dimension`` is an
    optional declaration checked against the dataset at fit time.
    """
    basis: tuple
    dimension: int | None = None

    def __post_init__(self):
        basis = tuple(self.basis)
        if not basis or any(not callable(term) for term in basis):
            raise ValueError('a trend space needs at least one basis callable')
        if self.dimension is not None and (type(self.dimension) is not int or self.dimension < 1):
            raise ValueError('trend dimension must be positive')
        object.__setattr__(self, 'basis', basis)

    @classmethod
    def constant(cls):
        return cls((lambda location: 1.0,))

    @classmethod
    def linear(cls, dimension):
        if type(dimension) is not int or dimension < 1:
            raise ValueError('trend dimension must be positive')
        basis = [lambda location: 1.0]
        basis += [lambda location, axis=axis: location[axis] for axis in range(dimension)]
        return cls(tuple(basis), dimension)

    def row(self, location):
        values = tuple(float(term(location)) for term in self.basis)
        if not all(map(isfinite, values)):
            raise ValueError('trend basis returned a non-finite value')
        return values

    def design(self, locations):
        return tuple(self.row(location) for location in locations)

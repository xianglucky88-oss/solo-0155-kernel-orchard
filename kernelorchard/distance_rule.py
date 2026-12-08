from math import dist, isfinite


def validate_distance(minimum):
    if not isfinite(minimum) or minimum < 0:
        raise ValueError('minimum distance must be finite and nonnegative')


def separated(location, previous, minimum):
    return all(location != old and dist(location, old) >= minimum for old in previous)

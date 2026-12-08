from .distance_rule import separated


def checked_pool(candidates, dimension):
    candidates = tuple(candidates)
    if (len({c.key for c in candidates}) != len(candidates)
            or any(len(c.location) != dimension for c in candidates)):
        raise ValueError('candidate IDs must be unique and dimensions must match')
    return candidates


def eligible(candidates, previous, budget, distance):
    return (c for c in candidates if c.cost <= budget and separated(c.location, previous, distance))

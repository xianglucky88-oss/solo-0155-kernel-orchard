from math import hypot, isfinite


def point(values):
    values = tuple(map(float, values))
    if not values or not all(map(isfinite, values)):
        raise ValueError('points require finite coordinates and positive dimension')
    return values


def scaled_distance(left, right, scales):
    if len(left) != len(right) or len(left) != len(scales):
        raise ValueError('point dimension differs from kernel')
    differences = []
    for x, y, scale in zip(left, right, scales):
        delta = x - y
        differences.append(delta / scale if isfinite(delta) else x / scale - y / scale)
    return hypot(*differences)

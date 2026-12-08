from math import isfinite


def checked_measurements(proposal, supplied):
    measurements = tuple(supplied.items())
    if {key for key, _ in measurements} != set(proposal.keys):
        raise ValueError('measurements must cover the proposed batch exactly')
    if any(not isfinite(value) for _, value in measurements):
        raise ValueError('measurement values must be finite')
    return dict(measurements)

from .fit import fit
from .observation import Observation


def condition(model, candidate, observed_value):
    record = Observation(candidate.location, observed_value, candidate.noise)
    return fit(model.data.extend(record), model.kernel, max_jitter=model.max_jitter,
               normalize=model.normalize, scaling=model.scaling, trend=model.trend)

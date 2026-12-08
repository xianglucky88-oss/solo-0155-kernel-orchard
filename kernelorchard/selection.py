from .conditioning import condition
from .distance_rule import validate_distance
from .eligibility import checked_pool, eligible
from .ranking import rank


def select_batch(model, candidates, *, limit, budget, acquisition, minimum_distance=0.0):
    if type(limit) is not int or type(budget) is not int or min(limit, budget) < 0:
        raise ValueError('limit and budget must be nonnegative integers')
    validate_distance(minimum_distance)
    pool = checked_pool(candidates, model.data.dimension)
    previous = [r.location for r in model.data.records]
    incumbent = max((r.value for r in model.data.records), default=None)
    selected = []
    for _ in range(min(limit, len(pool))):
        choices = rank(model, eligible(pool, previous, budget, minimum_distance), acquisition, incumbent)
        if not choices:
            break
        best = choices[0]
        if acquisition.kind in ('ei', 'pi', 'variance') and best.utility <= 0:
            break
        selected.append(best)
        previous.append(best.candidate.location)
        budget -= best.candidate.cost
        if budget and len(selected) < min(limit, len(pool)):
            model = condition(model, best.candidate, best.posterior.mean)
    return tuple(selected)

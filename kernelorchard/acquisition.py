from dataclasses import dataclass
from math import isfinite
from .gaussian import normal_cdf, normal_pdf


@dataclass(frozen=True, slots=True)
class Acquisition:
    kind: str = 'ei'
    exploration: float = 0.0

    def __post_init__(self):
        if self.kind not in ('ei', 'pi', 'ucb', 'variance') or not isfinite(self.exploration) or self.exploration < 0:
            raise ValueError('invalid acquisition rule')

    def score(self, prediction, incumbent):
        sigma = prediction.deviation
        if self.kind == 'variance' or incumbent is None:
            return prediction.variance
        if self.kind == 'ucb':
            return prediction.mean + self.exploration * sigma
        gain = prediction.mean - incumbent - self.exploration
        if not sigma:
            return float(gain > 0) if self.kind == 'pi' else max(0.0, gain)
        z = gain / sigma
        return normal_cdf(z) if self.kind == 'pi' else max(0.0, gain * normal_cdf(z) + sigma * normal_pdf(z))

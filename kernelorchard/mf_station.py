from dataclasses import dataclass
from math import fsum

from .mf_local import StationSummary, local_statistics
from .mf_dataset import MultiFidelityDataset


class Station:
    """A measurement station that keeps readings and noise variances local."""

    def __init__(self, key, dataset):
        if not isinstance(dataset, MultiFidelityDataset):
            raise ValueError('station requires a MultiFidelityDataset')
        if not dataset.records:
            raise ValueError('station requires at least one reading')
        self.key = key
        self.dataset = dataset

    def summarize(self, kernel):
        return local_statistics(self.dataset, kernel)


def aggregate(summaries):
    """Sum station summaries into global sufficient statistics.

    Summation is associative and commutative, so re-partitioning the same
    readings across stations always yields the identical aggregate and hence
    the same centralized calibration result.
    """
    summaries = tuple(summaries)
    if not summaries:
        raise ValueError('at least one station summary is required')
    rank = summaries[0].rank
    if any(s.rank != rank for s in summaries):
        raise ValueError('station summaries must share the same feature rank')
    gram = [[0.0] * rank for _ in range(rank)]
    cross = [0.0] * rank
    quadratic = 0.0
    log_det_r = 0.0
    count = coarse_count = fine_count = 0
    for summary in summaries:
        for q in range(rank):
            cross[q] += summary.cross[q]
            row = summary.gram[q]
            for s in range(rank):
                gram[q][s] += row[s]
        quadratic += summary.quadratic
        log_det_r += summary.log_det_r
        count += summary.count
        coarse_count += summary.coarse_count
        fine_count += summary.fine_count
    return Aggregate(
        gram=tuple(map(tuple, gram)),
        cross=tuple(cross),
        quadratic=quadratic,
        log_det_r=log_det_r,
        count=count,
        coarse_count=coarse_count,
        fine_count=fine_count,
    )


@dataclass(frozen=True, slots=True)
class Aggregate:
    gram: tuple
    cross: tuple
    quadratic: float
    log_det_r: float
    count: int
    coarse_count: int
    fine_count: int

    @property
    def rank(self):
        return len(self.gram)


def pooled_summary(dataset, kernel):
    """Convenience aggregate treating one dataset as a single station."""
    return aggregate((local_statistics(dataset, kernel),))

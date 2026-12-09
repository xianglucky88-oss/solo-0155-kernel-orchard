"""Runnable example for uncertain station placements and map prediction.

Run from the repository root:

    python3 -B alignment_example.py

The first scenario uses the existing dense Kernel GP.  The second scenario
shows the finite-dimensional feature/packet protocol: raw readings stay in
Station objects, while only additive candidate summaries cross the exchange
boundary.
"""

import json

from kernelorchard import (
    FiniteGP,
    Kernel,
    Placement,
    Station,
    StationReading,
    align_stations,
    build_station_packets,
    exchange_report,
)
from kernelorchard.features import LinearFeatures


def kernel_map_example():
    kernel = Kernel((1.0,), variance=1.0, family='rbf')
    stations = [
        Station(
            'map-anchor',
            [StationReading(1.00, 0.010)],
            [Placement('known-origin', (0.0,), 1.0)],
        ),
        Station(
            'legacy-weather',
            [StationReading(0.90, 0.05), StationReading(0.92, 0.05)],
            [
                Placement('near-anchor', (0.1,), 0.6),
                Placement('ridge', (5.0,), 0.4),
            ],
        ),
    ]
    queries = [(0.0,), (0.1,), (1.0,), (5.0,)]
    alignment = align_stations(stations, kernel, queries)
    return {
        'placement_probabilities': {
            station.station_id: {
                placement.key: probability
                for placement, probability in zip(station.placements, beliefs, strict=True)
            }
            for station, beliefs in zip(stations, alignment.probabilities, strict=True)
        },
        'assignment_weights': [
            {'assignment': list(assignment), 'weight': weight}
            for assignment, weight in zip(alignment.assignments, alignment.weights, strict=True)
        ],
        'query_locations': [list(location) for location in queries],
        'joint_means': list(alignment.means),
        'joint_covariance': [list(row) for row in alignment.covariance],
    }


def finite_packet_example():
    features = LinearFeatures(dimension=1, include_intercept=True)
    gp = FiniteGP(
        feature_dimension=features.feature_dimension,
        feature_map=features,
        prior_precision=[[1.0, 0.0], [0.0, 1.0]],
        jitter=1e-12,
    )
    stations = [
        Station(
            'north-station',
            [StationReading(0.05, 0.02), StationReading(-0.03, 0.02)],
            [
                Placement('grid-0', (0.0,), 0.7),
                Placement('grid-4', (4.0,), 0.3),
            ],
        ),
        Station(
            'south-station',
            [StationReading(0.95, 0.02), StationReading(1.03, 0.02)],
            [
                Placement('grid-0', (0.0,), 0.3),
                Placement('grid-4', (4.0,), 0.7),
            ],
        ),
    ]

    # At a station boundary these packets are the only exported data.
    packets = build_station_packets(stations, gp)
    report = exchange_report(packets)
    alignment = align_stations(stations, gp, [(0.0,), (2.0,), (4.0,)])

    return {
        'exchange': {
            'station_count': report.station_count,
            'candidate_count': report.candidate_count,
            'feature_dimension': report.feature_dimension,
            'feature_scalars': report.feature_scalars,
            'sufficient_scalars': report.sufficient_scalars,
            'numeric_scalars': report.numeric_scalars,
        },
        'packet_candidate_keys': [
            [candidate.key for candidate in packet.candidates] for packet in packets
        ],
        'placement_probabilities': {
            station.station_id: {
                placement.key: probability
                for placement, probability in zip(station.placements, beliefs, strict=True)
            }
            for station, beliefs in zip(stations, alignment.probabilities, strict=True)
        },
        'query_locations': [[0.0], [2.0], [4.0]],
        'joint_means': list(alignment.means),
        'joint_covariance': [list(row) for row in alignment.covariance],
    }


def main():
    payload = {
        'kernel_gp_alignment': kernel_map_example(),
        'finite_feature_packets': finite_packet_example(),
    }
    print(json.dumps(payload, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

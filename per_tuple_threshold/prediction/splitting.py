"""Tuple splits and review-level isolation for query-specific predictors."""

import numpy as np

from ..schema import TupleCalibration


def review_ids(tuple_id):
    parts = tuple_id.split(":")
    return (
        {"ant_man_and_the_wasp_quantumania:" + x for x in parts[1:]}
        if parts[0] == "pair"
        else {tuple_id}
    )


def connected_groups(tuple_ids):
    """Group records sharing any underlying review, including pair/single overlap."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    for key in tuple_ids:
        ids = sorted(review_ids(key))
        for x in ids[1:]:
            parent[find(x)] = find(ids[0])
        find(ids[0])
    return [find(sorted(review_ids(key))[0]) for key in tuple_ids]


def split_tuples(
    records: list[TupleCalibration],
    fraction: float,
    seed: int,
) -> tuple[list[TupleCalibration], list[TupleCalibration]]:
    """Split by unique tuple id so a duplicated tuple lands on one side only."""
    ids = list(dict.fromkeys(record.tuple_id for record in records))
    count = min(max(int(round(fraction * len(ids))), 1), len(ids) - 1)
    order = np.random.default_rng(seed).permutation(len(ids))
    chosen = {ids[index] for index in order[:count]}
    calibration = [record for record in records if record.tuple_id in chosen]
    target = [record for record in records if record.tuple_id not in chosen]
    return calibration, target

"""Larger deterministic movie samples with global physical-review isolation."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np

from .sembench import ANT_MAN_MOVIE_ID, build_tuple, load_reviews


def build_samples(
    reviews_csv: Path,
    *,
    general_size: int = 128,
    taken_size: int = 96,
    pair_size: int = 64,
    score_size: int = 128,
    seed: int = 0,
) -> dict:
    reviews = load_reviews(reviews_csv)
    rng = np.random.default_rng(seed)
    by_movie = {}
    for movie, review in sorted(reviews):
        by_movie.setdefault(movie, []).append(f"{movie}:{review}")
    split = {}
    for movie, ids in sorted(by_movie.items()):
        order = rng.permutation(ids).tolist()
        count = min(max(round(len(order) * 2 / 3), 1), max(len(order) - 1, 1))
        # Disjoint pair matching requires even counts on each side.
        if movie == ANT_MAN_MOVIE_ID:
            count -= count % 2
        split.update(
            {key: ("fit" if i < count else "target") for i, key in enumerate(order)}
        )

    def sample(ids: list[str], size: int) -> list[str]:
        size = min(size, len(ids))
        train = [k for k in ids if split[k] == "fit"]
        test = [k for k in ids if split[k] == "target"]
        ntrain = min(round(size * 2 / 3), len(train))
        ntest = min(size - ntrain, len(test))
        if ntrain + ntest < size:
            ntrain = min(size - ntest, len(train))
        return (
            rng.choice(train, ntrain, replace=False).tolist()
            + rng.choice(test, ntest, replace=False).tolist()
        )

    all_ids = sorted(split)
    ant_ids = by_movie[ANT_MAN_MOVIE_ID]
    pair_ids = []
    for side in ("fit", "target"):
        ids = rng.permutation([k for k in ant_ids if split[k] == side]).tolist()
        for i in range(0, len(ids) - 1, 2):
            key = f"pair:{ids[i].rsplit(':', 1)[1]}:{ids[i + 1].rsplit(':', 1)[1]}"
            pair_ids.append(key)
            split[key] = side
    pair_ids = sample(pair_ids, pair_size)
    sampled = dict(
        general=sample(all_ids, general_size),
        taken_3=sample(by_movie["taken_3"], taken_size),
        ant_man_pairs=pair_ids,
        ant_man=sample(ant_ids, score_size),
    )
    inference = dict(
        general=all_ids,
        taken_3=by_movie["taken_3"],
        ant_man_pairs=pair_ids,
        ant_man=ant_ids,
    )
    objects = {
        key: asdict(build_tuple(key, "expanded deterministic sample", reviews))
        for key in sorted(set(all_ids + pair_ids))
    }
    return dict(
        seed=seed,
        reviews_csv=str(reviews_csv.resolve()),
        source_unique_reviews=len(reviews),
        populations=sampled,
        inference_populations=inference,
        split_by_tuple=split,
        objects=objects,
        sampling="Uniform within deterministic per-movie physical-review train/target partitions; disjoint pair matching",
    )

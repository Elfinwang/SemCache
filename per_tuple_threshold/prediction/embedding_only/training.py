"""Train a query-specific MLP and estimate its margin without target labels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..margin import safety_margin
from ..model import TrainingConfig
from ..splitting import connected_groups, review_ids
from .model import TupleEmbeddingThresholdModel


@dataclass
class FitResult:
    model: TupleEmbeddingThresholdModel
    oof: np.ndarray
    folds: np.ndarray
    margin: float
    raw_margin: float
    history: list[float]
    fold_audit: list[dict]


def train(
    base_query: str,
    kind: str,
    tuple_ids: list[str],
    embeddings: np.ndarray,
    labels: np.ndarray,
    config: TrainingConfig,
) -> FitResult:
    if len(set(tuple_ids)) != len(tuple_ids):
        raise ValueError("Duplicate tuple IDs must be pooled before fitting")
    torch.set_num_threads(1)
    groups = np.asarray(connected_groups(tuple_ids))
    unique = np.asarray(sorted(set(groups)))
    if len(unique) < 3:
        raise ValueError("Need at least three independent review groups")
    splits = np.array_split(
        np.random.default_rng(config.seed).permutation(unique), min(5, len(unique))
    )
    oof = np.full(len(labels), np.nan, dtype=np.float32)
    folds = np.full(len(labels), -1, dtype=int)
    audit = []
    for index, held in enumerate(splits):
        val = np.isin(groups, held)
        fit = ~val
        fit_reviews = set().union(*(review_ids(k) for k, f in zip(tuple_ids, fit) if f))
        val_reviews = set().union(*(review_ids(k) for k, v in zip(tuple_ids, val) if v))
        assert fit_reviews.isdisjoint(val_reviews)
        model = TupleEmbeddingThresholdModel(
            embeddings.shape[1], base_query, kind, config
        )
        model.fit(embeddings[fit], labels[fit])
        oof[val] = model.predict(embeddings[val])
        folds[val] = index
        audit.append(
            dict(
                fold=index,
                training=int(fit.sum()),
                validation=int(val.sum()),
                review_overlap=[],
            )
        )
    assert np.isfinite(oof).all()
    raw = float(np.quantile(labels.astype(float) - oof.astype(float), 0.9))
    model = TupleEmbeddingThresholdModel(embeddings.shape[1], base_query, kind, config)
    history = model.fit(embeddings, labels)
    return FitResult(model, oof, folds, safety_margin(labels, oof), raw, history, audit)

"""Query identity routes to weights; it is never a numerical input feature."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from ..model import ThresholdPredictor, TrainingConfig

FORMAT = "per-query-tuple-embedding-only-v1"


def query_key(base_query: str, kind: str) -> str:
    return hashlib.sha256(f"{kind}\n{base_query}".encode()).hexdigest()[:16]


class TupleEmbeddingThresholdModel:
    """Fit g_q(e(d)) -> t_q(d). No query/answer/lexicon feature arguments.

    Full raw document-vector dimensions are retained; training-only per-dimension
    standardization is included in the checkpoint. Base text is routing metadata.
    """

    def __init__(
        self,
        input_dim: int,
        base_query: str,
        kind: str,
        config: TrainingConfig = TrainingConfig(hidden_dim=32, learning_rate=0.001),
    ):
        self.base_query = base_query
        self.kind = kind
        self.predictor = ThresholdPredictor(input_dim, config)
        self.metadata: dict = {}

    @staticmethod
    def _validate(vectors: np.ndarray) -> np.ndarray:
        x = np.asarray(vectors, dtype=np.float32)
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError("Expected a finite matrix of tuple embeddings")
        return x

    def fit(self, tuple_vectors: np.ndarray, thresholds: np.ndarray) -> list[float]:
        x = self._validate(tuple_vectors)
        y = np.asarray(thresholds, dtype=np.float32)
        if (
            y.shape != (len(x),)
            or not np.isfinite(y).all()
            or np.any((y < 0) | (y > 1))
        ):
            raise ValueError("Require one finite threshold in [0,1] per tuple")
        return self.predictor.fit(x, y)

    def predict(
        self, tuple_vectors: np.ndarray, *, batch_size: int = 1024, margin: float = 0.0
    ) -> np.ndarray:
        x = self._validate(tuple_vectors)
        if batch_size <= 0 or not 0 <= margin <= 1:
            raise ValueError("Invalid batch size or margin")
        prediction = np.empty(len(x), dtype=np.float32)
        for start in range(0, len(x), batch_size):
            stop = min(start + batch_size, len(x))
            prediction[start:stop] = np.clip(
                self.predictor.predict(x[start:stop]) + margin, 0, 1
            )
        return prediction

    def save(self, path: Path, metadata: dict | None = None) -> None:
        self.predictor.save(
            path,
            {
                **(metadata or {}),
                "format": FORMAT,
                "base_query": self.base_query,
                "kind": self.kind,
                "model_id": query_key(self.base_query, self.kind),
                "feature_source": "tuple_embedding_only",
                "query_embedding_input": False,
                "cached_answer_input": False,
                "auxiliary_features_input": False,
            },
        )

    @classmethod
    def load(cls, path: Path) -> "TupleEmbeddingThresholdModel":
        predictor = ThresholdPredictor.load(path)
        metadata = predictor.metadata
        if (
            metadata.get("format") != FORMAT
            or metadata.get("feature_source") != "tuple_embedding_only"
        ):
            raise ValueError("Not an embedding-only per-query checkpoint")
        model = cls(
            predictor.input_dim,
            metadata["base_query"],
            metadata["kind"],
            predictor.config,
        )
        model.predictor = predictor
        model.metadata = metadata
        return model

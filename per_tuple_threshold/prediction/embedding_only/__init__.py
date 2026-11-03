"""A separate threshold MLP per fixed base query, using only tuple vectors."""

from .model import TupleEmbeddingThresholdModel, query_key

__all__ = ["TupleEmbeddingThresholdModel", "query_key"]

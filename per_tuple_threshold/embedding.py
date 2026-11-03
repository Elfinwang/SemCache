"""Sentence embeddings and the similarity s(q, q').

s(q, q') is the cosine of the L2-normalised embeddings of the two query
strings. The tuple is not part of either vector. Queries use the model's
``query`` prompt; tuple texts (used only as features) are encoded without one.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

BATCH_SIZE = 16


def configure_offline_mode(model: str) -> None:
    """Disable Hub lookups for a local model directory.

    ``huggingface_hub`` reads these variables at import time, so this must run
    before ``transformers``, ``sentence_transformers`` or ``vcache`` is imported.
    """
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if Path(model).is_dir():
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def pick_device() -> str:
    """The CUDA device with the most free memory, else CPU."""
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    free = [
        (torch.cuda.mem_get_info(index)[0], index)
        for index in range(torch.cuda.device_count())
    ]
    return f"cuda:{max(free)[1]}"


class Embedder:
    def __init__(self, model: str, device: str | None = None):
        import torch
        from sentence_transformers import SentenceTransformer

        self.model_name = model
        self.device = device or os.environ.get("EMBEDDING_DEVICE") or pick_device()
        dtype_name = os.environ.get("EMBEDDING_DTYPE")
        dtype = (
            getattr(torch, dtype_name)
            if dtype_name
            else (
                torch.bfloat16
                if self.device == "mps" or self.device.startswith("cuda")
                else torch.float32
            )
        )
        logger.info("Loading embedding model %s on %s", model, self.device)
        self.model = SentenceTransformer(
            model,
            device=self.device,
            model_kwargs={
                "torch_dtype": dtype,
                **(
                    {"attn_implementation": os.environ["EMBEDDING_ATTN_IMPLEMENTATION"]}
                    if os.environ.get("EMBEDDING_ATTN_IMPLEMENTATION")
                    else {}
                ),
            },
            tokenizer_kwargs={"padding_side": "left"},
        )
        if os.environ.get("EMBEDDING_MAX_LENGTH"):
            self.model.max_seq_length = int(os.environ["EMBEDDING_MAX_LENGTH"])
        self.batch_size = int(os.environ.get("EMBEDDING_BATCH_SIZE", BATCH_SIZE))
        self._has_query_prompt = "query" in (self.model.prompts or {})

    def encode_queries(self, texts: list[str]) -> dict[str, np.ndarray]:
        prompt_name = "query" if self._has_query_prompt else None
        return self._encode(texts, prompt_name)

    def encode_documents(self, texts: list[str]) -> dict[str, np.ndarray]:
        return self._encode(texts, None)

    def _encode(
        self, texts: list[str], prompt_name: str | None
    ) -> dict[str, np.ndarray]:
        # Batch composition changes bf16 results slightly; a fixed order keeps
        # similarities independent of the order texts are passed in.
        unique = sorted(set(texts))
        probe = self.model.encode(
            unique[:1],
            prompt_name=prompt_name,
            normalize_embeddings=True,
            batch_size=1,
            show_progress_bar=False,
        )
        if not np.isfinite(probe).all():
            raise RuntimeError(
                "Embedding warmup returned non-finite vectors; check device and dtype."
            )
        vectors = self.model.encode(
            unique,
            prompt_name=prompt_name,
            normalize_embeddings=True,
            batch_size=self.batch_size,
            show_progress_bar=len(unique) > BATCH_SIZE,
        )
        if not np.isfinite(vectors).all():
            bad = [
                text for text, row in zip(unique, vectors) if not np.isfinite(row).all()
            ]
            raise RuntimeError(
                f"Embedding model returned {len(bad)}/{len(unique)} non-finite vectors; "
                f"first affected text: {bad[0]!r}; check device, dtype and attention."
            )
        result = {}
        for text, vector in zip(unique, vectors):
            value = np.asarray(vector, dtype=np.float64)
            norm = np.linalg.norm(value)
            if norm == 0:
                raise RuntimeError("Embedding model returned a zero vector.")
            result[text] = value / norm
        return result


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    """True cosine, correcting residual low-precision normalization error."""
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    if denominator == 0:
        raise ValueError("Cosine is undefined for zero vectors.")
    return float(np.clip(np.dot(left, right) / denominator, -1.0, 1.0))

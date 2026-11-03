"""Encode and persist tuple vectors for query-specific threshold inference."""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

import numpy as np

from ..data.sembench import ANT_MAN_MOVIE_ID, build_tuple, load_reviews
from ..embedding import Embedder, configure_offline_mode
from ..similarity_report import vector_fingerprint
from . import io

logger = logging.getLogger(__name__)


def document_population(run: Path) -> tuple[dict[str, list[str]], dict[str, dict]]:
    """Return inference populations and tuple texts from the recorded source."""
    manifest = run / "sample_manifest.json"
    if manifest.exists():
        sample = io.read_json(manifest)
        return sample["inference_populations"], sample["objects"]

    config = io.read_json(run / io.RUN_CONFIG)
    reviews = load_reviews(Path(config["reviews_csv"]))
    ids = sorted(f"{movie}:{review}" for movie, review in reviews)
    pairs = set()
    for name in io.read_json(run / "selected_variants.json"):
        result = io.load_calibration(run / "calibration" / f"{name}.json")
        pairs.update(
            r.tuple_id for r in result.records if r.tuple_id.startswith("pair:")
        )
    populations = {
        "general": ids,
        "taken_3": [key for key in ids if key.startswith("taken_3:")],
        "ant_man": [key for key in ids if key.startswith(f"{ANT_MAN_MOVIE_ID}:")],
        "ant_man_pairs": sorted(pairs),
    }
    objects = {
        key: {"text": build_tuple(key, "", reviews).text} for key in ids + sorted(pairs)
    }
    return populations, objects


def embed_documents(run: Path) -> None:
    """Resume encoding only when model, runtime and tuple texts match."""
    config = io.read_json(run / io.RUN_CONFIG)
    encoder_metadata = io.read_json(run / "query_vectors.meta.json")
    for key, value in encoder_metadata["runtime"].items():
        if value is not None:
            os.environ.setdefault(key, value)
    configure_offline_mode(config["embedding_model"])
    if vector_fingerprint(config["embedding_model"]) != encoder_metadata:
        raise ValueError("Encoder model/runtime differs from the saved query vectors")

    _, objects = document_population(run)
    keys = sorted(objects)
    text_hashes = {
        key: hashlib.sha256(objects[key]["text"].encode()).hexdigest() for key in keys
    }
    metadata = {"encoder": encoder_metadata, "text_sha256": text_hashes}
    path = run / "document_embeddings.npz"
    metadata_path = run / "document_embeddings.meta.json"
    vectors = {}
    if path.exists():
        if not metadata_path.exists() or io.read_json(metadata_path) != metadata:
            raise ValueError(
                "Document cache provenance differs from the current inputs"
            )
        with np.load(path, allow_pickle=False) as data:
            vectors = dict(zip(data["tuple_ids"].tolist(), data["vectors"]))
        if not all(np.isfinite(value).all() for value in vectors.values()):
            raise ValueError("Non-finite cached document vectors")
    missing = [key for key in keys if key not in vectors]
    if not missing:
        return
    io.write_json(metadata_path, metadata)
    encoder = Embedder(config["embedding_model"])
    for start in range(0, len(missing), 64):
        block = missing[start : start + 64]
        encoded = encoder.encode_documents([objects[key]["text"] for key in block])
        vectors.update({key: encoded[objects[key]["text"]] for key in block})
        saved_keys = sorted(vectors)
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            temporary,
            tuple_ids=np.asarray(saved_keys),
            vectors=np.asarray([vectors[key] for key in saved_keys], dtype=np.float32),
        )
        temporary.replace(path)
        logger.info("Saved %d/%d document vectors", len(vectors), len(keys))

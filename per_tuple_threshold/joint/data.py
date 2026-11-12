"""Content-disjoint, reproducible tuple partitions and immutable manifests."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = ("ft", "mlp", "validation", "test")


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    # Independent mode workers can update shared metadata concurrently.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        temp = Path(stream.name)
        stream.write(payload)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def read_json(path: Path):
    return json.loads(path.read_text())


def split_rows(rows: list[dict], fractions=(0.1, 0.2, 0.1, 0.6), seed=0):
    """Deduplicate exact normalised text BEFORE partitioning, stratify by label.

    The first original tuple ID is kept. Thus duplicates cannot leak between
    fitting and test sets even when the source uses different review IDs.
    """
    if len(fractions) != 4 or min(fractions) <= 0 or not np.isclose(sum(fractions), 1):
        raise ValueError("Need four positive split fractions summing to one")
    unique = {}
    for row in rows:
        text = " ".join(row["text"].split())
        if text:
            unique.setdefault(text, dict(row, text=text))
    groups = {}
    for row in unique.values():
        groups.setdefault(row["stratum"], []).append(row)
    rng = np.random.default_rng(seed)
    result = []
    for label in sorted(groups):
        group = groups[label]
        order = rng.permutation(len(group))
        ends = np.rint(np.cumsum(fractions) * len(group)).astype(int)
        for side, indices in zip(SPLITS, np.split(order, ends[:-1])):
            result.extend(dict(group[i], split=side) for i in indices)
    if len({r["id"] for r in result}) != len(result):
        raise ValueError("Conflicting tuple IDs after text deduplication")
    return result


def load_rows(dataset: str, source: Path, limit: int, seed: int):
    if dataset == "movie":
        frame = pd.read_csv(source).dropna(subset=["reviewText"])
        rows = [dict(id=f"{r.id}:{int(r.reviewId)}", text=str(r.reviewText),
                     stratum=str(r.scoreSentiment)) for r in frame.itertuples(index=False)]
    elif dataset == "agnews":
        frame = pd.read_csv(source, header=None, names=["label", "title", "body"])
        rows = [dict(id=f"agnews:{i}", text=(str(r.title) + " " + str(r.body))[:2000],
                     stratum=str(r.label)) for i, r in enumerate(frame.itertuples(index=False))]
    else:
        raise ValueError("dataset must be movie or agnews")
    raw_count = len(rows)
    # Pilot sampling is stratified and explicit; full runs use limit=0.
    if limit and limit < len(rows):
        rng = np.random.default_rng(seed)
        groups = {}
        for row in rows:
            groups.setdefault(row["stratum"], []).append(row)
        chosen = []
        for group in groups.values():
            chosen.extend(group[i] for i in rng.permutation(len(group))[:max(1, round(limit * len(group) / raw_count))])
        rows = chosen[:limit]
    return rows, raw_count


def prepare(config: dict, run: Path):
    """Refuse to silently mix datasets/settings with an existing run."""
    path = run / "manifest.json"
    if path.exists():
        old = read_json(path)
        if old["config"] != config:
            raise ValueError("Run configuration differs: choose a fresh --run directory")
        if old["source_sha256"] != hashlib.sha256(Path(config["source"]).read_bytes()).hexdigest():
            raise ValueError("Source CSV changed since manifest creation")
        return old
    rows, raw_count = load_rows(config["dataset"], Path(config["source"]), config["limit"], config["seed"])
    selected = split_rows(rows, tuple(config["fractions"]), config["seed"])
    bases = ({"positive": "Does the review express a positive assessment of the movie?",
              "recommend": "Does the reviewer recommend watching the movie?"}
             if config["dataset"] == "movie" else
             {"sports": "Is the article about sports?", "business": "Is the article about business or finance?"})
    manifest = dict(config=config, source_sha256=hashlib.sha256(Path(config["source"]).read_bytes()).hexdigest(),
                    source_rows=raw_count, sampled_rows=len(rows), unique_rows=len(selected), bases=bases,
                    counts={s: sum(r["split"] == s for r in selected) for s in SPLITS}, rows=selected)
    if min(manifest["counts"].values()) < 6:
        raise ValueError("Too few tuples in one split: use a larger --limit")
    manifest["fingerprint"] = digest(manifest)
    write_json(path, manifest)
    return manifest

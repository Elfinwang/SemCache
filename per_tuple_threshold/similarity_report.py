"""Export all candidate similarities before any labeling, avoiding selection bias."""

import csv
import json
import os
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from per_tuple_threshold.embedding import cosine
from per_tuple_threshold.pipeline.io import write_json


def vector_fingerprint(model):
    root = Path(model)
    return dict(
        model=str(root.resolve()),
        local_files={
            str(p.relative_to(root)): [p.stat().st_size, p.stat().st_mtime_ns]
            for p in root.rglob("*")
            if p.is_file() and ".cache" not in p.parts
        },
        runtime={
            name: os.environ.get(name)
            for name in [
                "EMBEDDING_DEVICE",
                "EMBEDDING_DTYPE",
                "EMBEDDING_BATCH_SIZE",
                "EMBEDDING_MAX_LENGTH",
                "EMBEDDING_ATTN_IMPLEMENTATION",
            ]
        },
        packages={
            name: version(name)
            for name in ["torch", "transformers", "sentence-transformers"]
        },
    )


def write_similarity_report(run_dir, predicates, pools, vectors, selected):
    config = json.loads((run_dir / "run_config.json").read_text())
    write_json(
        run_dir / "query_vectors.meta.json",
        vector_fingerprint(config["embedding_model"]),
    )
    rows = []
    grouped = defaultdict(list)
    by_predicate = defaultdict(lambda: defaultdict(list))
    for predicate in predicates:
        roles = {v.text: v.role for v in selected[predicate.id]}
        for category, texts in pools[predicate.id].items():
            for text in texts:
                similarity = cosine(vectors[predicate.base], vectors[text])
                rows.append(
                    dict(
                        predicate=predicate.id,
                        base_query=predicate.base,
                        category=category,
                        query=text,
                        similarity=similarity,
                        role=roles[text],
                    )
                )
                grouped[category].append(similarity)
                by_predicate[predicate.id][category].append(similarity)

    def stats(values):
        return dict(
            n=len(values),
            mean=float(np.mean(values)),
            median=float(np.median(values)),
            min=float(np.min(values)),
            max=float(np.max(values)),
        )

    per_predicate = {
        name: {category: stats(values) for category, values in groups.items()}
        for name, groups in by_predicate.items()
    }
    comparisons = {}
    for category in grouped:
        if category != "opposite":
            comparable = [
                groups
                for groups in per_predicate.values()
                if "opposite" in groups and category in groups
            ]
            comparisons[category] = dict(
                predicates=len(comparable),
                opposite_mean_higher=sum(
                    g["opposite"]["mean"] > g[category]["mean"] for g in comparable
                ),
            )
    write_json(run_dir / "query_similarities.json", rows)
    write_json(
        run_dir / "similarity_summary.json",
        dict(
            all_candidates={
                category: stats(values) for category, values in grouped.items()
            },
            per_predicate=per_predicate,
            opposite_comparisons=comparisons,
        ),
    )
    with (run_dir / "query_similarities.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

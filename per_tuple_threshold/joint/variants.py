"""Select FT-only probe documents and label role-separated query requests."""

from __future__ import annotations

import os

import numpy as np

from .data import digest, read_json, write_json
from .llm import label_rows
from .storage import artifact_dir


def _probe_rows(manifest, size=96):
    """Deterministic, stratum-balanced FT-only panel; never inspect test tuples."""
    groups = {}
    for row in manifest["rows"]:
        if row["split"] == "ft":
            groups.setdefault(row["stratum"], []).append(row)
    rng = np.random.default_rng(manifest["config"]["seed"])
    queues = {k: [v[i] for i in rng.permutation(len(v))] for k,v in sorted(groups.items())}
    result = []
    while len(result) < size and any(queues.values()):
        for group in queues.values():
            if group and len(result) < size:
                result.append(group.pop())
    if len(result) < 12:
        raise ValueError("Need at least 12 FT tuples for measured category design")
    return result

def label_experiment(manifest, variants, run, client, workers=8):
    """Role-separated batches prevent test questions altering fitting labels."""
    path = artifact_dir(run) / "labels.json"
    if path.exists():
        payload = read_json(path)
        if payload["variants"] != digest(variants):
            raise ValueError("Labels belong to other queries")
        return payload
    tasks = {name: dict(queries=[dict(text=task["base"], role="base", family="base")]
                               + task["variants"], answers={})
             for name, task in variants["tasks"].items()}
    # Batch the base predicates together. Twenty separate 4-row x 1-question
    # matrices cause many malformed replies and repeat every document twenty
    # times. Role separation is preserved; no fit/test query enters this batch.
    base_items = [(name, task["base"]) for name, task in variants["tasks"].items()]
    base_texts = [text for _, text in base_items]
    if len(set(base_texts)) != len(base_texts):
        raise ValueError("Base query texts must be distinct")
    base_values = label_rows(client, manifest["rows"], base_texts, workers)
    for tuple_id, values in base_values.items():
        for (name, text), answer in zip(base_items, values):
            tasks[name]["answers"].setdefault(tuple_id, {})[text] = answer
    for name, task in tasks.items():
        query_rows = task["queries"]
        answers = task["answers"]
        for role in ("fit", "validation", "test"):
            questions = [q["text"] for q in query_rows if q["role"] == role]
            # FT never sees validation/test queries. MLP never sees test ones.
            allowed = {"fit": {"ft", "mlp", "validation"},
                       "validation": {"validation"}, "test": {"test"}}[role]
            rows = [r for r in manifest["rows"] if r["split"] in allowed]
            if not questions:
                raise ValueError(f"No {role} questions")
            values = label_rows(client, rows, questions, workers)
            for tid, labels in values.items():
                answers.setdefault(tid, {}).update(dict(zip(questions, labels)))
    payload = dict(manifest=manifest["fingerprint"], variants=digest(variants), tasks=tasks, usage=client.usage(),
                   variant_protocol=variants.get("protocol", "legacy"),
                   labeling_protocol="role_separated_tuple_batches_combined_base",
                   tuple_batch_size=int(os.environ.get("JOINT_LABEL_BATCH_SIZE", "1")),
                   query_batch_size=int(os.environ.get("JOINT_QUERY_BATCH_SIZE", "24")))
    write_json(path, payload)
    return payload

"""Prepare and label deterministic expanded movie samples."""

from __future__ import annotations

import csv
import logging
import shutil
from pathlib import Path

import numpy as np

from ..calibration.calibrator import calibrate_predicate
from ..calibration.threshold import estimate_threshold
from ..calibration.variant_selection import select_variants
from ..config import reviews_path
from ..data.expanded_movie import build_samples
from ..llm.batch_labeler import BatchReferenceLabeler, answer_key
from ..schema import DataTuple, Predicate, PredicateCalibration, QueryVariant
from . import io
from .artifacts import write_csv

logger = logging.getLogger(__name__)


def prepare(
    source: Path,
    run: Path,
    sembench_root: Path,
    *,
    seed: int = 0,
    general_size: int = 128,
    taken_size: int = 96,
    pair_size: int = 64,
    score_size: int = 128,
) -> None:
    run.mkdir(parents=True, exist_ok=True)
    if (run / "sample_manifest.json").exists():
        logger.info("Reusing frozen expanded sample in %s", run)
        return
    for name in [
        "selected_variants.json",
        "generated_pools.json",
        "query_vectors.npz",
        "query_vectors.meta.json",
        "similarity_summary.json",
        "query_similarities.csv",
    ]:
        shutil.copyfile(source / name, run / name)
    pools = io.read_json(run / "generated_pools.json")
    with np.load(run / "query_vectors.npz", allow_pickle=False) as saved:
        vectors = dict(zip(saved["texts"].tolist(), saved["vectors"]))
    selected = {}
    for name in io.read_json(source / "selected_variants.json"):
        predicate = io.read_json(source / "calibration" / f"{name}.json")["predicate"]
        selected[name] = select_variants(pools[name], vectors, predicate["base"])
    io.write_json(run / "selected_variants.json", selected)
    roles = {
        (name, variant.text): variant.role
        for name, variants in selected.items()
        for variant in variants
    }
    with (run / "query_similarities.csv").open(newline="") as stream:
        similarities = list(csv.DictReader(stream))
    for row in similarities:
        row["role"] = roles[(row["predicate"], row["query"])]
        row["similarity"] = float(row["similarity"])
    write_csv(run / "query_similarities.csv", similarities)
    io.write_json(run / "query_similarities.json", similarities)

    config = io.read_json(source / "run_config.json")
    config.update(
        output_dir=str(run.resolve()),
        source_run=str(source.resolve()),
        prediction_mode="one_mlp_per_base_query_tuple_embedding_only",
        reference_protocol="batch_questions_one_tuple_v1",
        seed=seed,
    )
    io.write_json(run / "run_config.json", config)
    samples = build_samples(
        reviews_path(sembench_root),
        seed=seed,
        general_size=general_size,
        taken_size=taken_size,
        pair_size=pair_size,
        score_size=score_size,
    )
    predicates = {
        name: io.read_json(source / "calibration" / f"{name}.json")["predicate"]
        for name in io.read_json(run / "selected_variants.json")
    }
    samples["predicates"] = predicates
    io.write_json(run / "sample_manifest.json", samples)
    logger.info(
        "Expanded source reviews=%d; labelled population sizes=%s",
        samples["source_unique_reviews"],
        {name: len(ids) for name, ids in samples["populations"].items()},
    )


def reference_jobs(run: Path) -> list[tuple[str, str, str, str]]:
    sample = io.read_json(run / "sample_manifest.json")
    selected = io.read_json(run / "selected_variants.json")
    jobs = []
    for name, p in sample["predicates"].items():
        questions = [(p["base"], "fit")] + [
            (q["text"], q["role"]) for q in selected[name]
        ]
        for key in sample["populations"][p["population"]]:
            context = sample["objects"][key]["context"]
            jobs.extend(
                (p["kind"], context, question, role) for question, role in questions
            )
    return jobs


def label(
    run: Path, workers: int = 8, batch_size: int = 64, limit_batches: int | None = None
) -> bool:
    config = io.read_json(run / "run_config.json")
    labeler = BatchReferenceLabeler(
        config["llm_provider"], config["llm_model"], run / "reference_answers.json"
    )
    jobs = reference_jobs(run)
    stats = labeler.run(jobs, workers, batch_size, limit_batches)
    stats["requested_unique_answers"] = len(
        {answer_key(config["llm_model"], k, q, c) for k, c, q, _ in jobs}
    )
    stats["complete"] = all(
        answer_key(config["llm_model"], k, q, c) in labeler.cache for k, c, q, _ in jobs
    )
    stats["batch_size"] = batch_size
    io.write_json(run / "reference_label_stats.json", stats)
    if stats["complete"]:
        audit_reference_labels(run, labeler.cache)
        build_calibration(run, labeler.cache)
    return stats["complete"]


def build_calibration(run: Path, cache: dict) -> None:
    sample = io.read_json(run / "sample_manifest.json")
    config = io.read_json(run / "run_config.json")
    selected = io.read_json(run / "selected_variants.json")
    results = {}
    for name, payload in sample["predicates"].items():
        predicate = Predicate(**{**payload, "covers": tuple(payload.get("covers", []))})
        tuples = [
            DataTuple(**sample["objects"][key])
            for key in sample["populations"][predicate.population]
        ]
        variants = [QueryVariant(**q) for q in selected[name]]
        answers = {}
        for item in tuples:
            for question in [predicate.base] + [v.text for v in variants]:
                key = answer_key(
                    config["llm_model"], predicate.kind, question, item.context
                )
                answers[(predicate.kind, item.tuple_id, question)] = cache[key][
                    "answer"
                ]
        records = calibrate_predicate(predicate, tuples, variants, answers)
        results[name] = PredicateCalibration(
            predicate,
            variants,
            records,
            estimate_threshold(
                [o.similarity for r in records for o in r.fit_observations()],
                [int(o.match) for r in records for o in r.fit_observations()],
            ),
        )
    for name, result in results.items():
        io.write_json(run / "calibration" / f"{name}.json", result)
    logger.info(
        "Saved expanded calibration: %d tasks, %d records",
        len(results),
        sum(len(r.records) for r in results.values()),
    )


def audit_reference_labels(run: Path, cache: dict) -> dict:
    """Retain bare numeric outputs verbatim and expose differing score scales."""
    config = io.read_json(run / "run_config.json")
    sample = io.read_json(run / "sample_manifest.json")
    base_scores = {
        p["base"] for p in sample["predicates"].values() if p["kind"] == "score"
    }
    outliers = []
    seen = set()
    base_outside = 0
    for kind, context, question, role in reference_jobs(run):
        key = answer_key(config["llm_model"], kind, question, context)
        if kind == "score" and key not in seen and key in cache:
            seen.add(key)
            answer = cache[key]["answer"]
            if answer not in {"1", "2", "3", "4", "5"}:
                outliers.append(
                    dict(answer_key=key, question=question, role=role, answer=answer)
                )
                base_outside += int(question in base_scores)
    result = dict(
        score_answer_count=len(seen),
        numeric_answers_outside_base_1_to_5=len(outliers),
        base_query_answers_outside_1_to_5=base_outside,
        examples=outliers,
        policy="Bare integer replies are kept verbatim, including scale-changing variants; no numeric rescaling.",
    )
    io.write_json(run / "reference_label_audit.json", result)
    return result

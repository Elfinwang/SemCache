"""Train one embedding-only MLP per exact fixed query and evaluate held-out tuples."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from ..calibration.threshold import estimate_threshold
from ..prediction.dataset import Task, load_tasks
from ..prediction.embedding_only.model import TupleEmbeddingThresholdModel, query_key
from ..prediction.embedding_only.training import train
from ..prediction.evaluation import Decision, evaluate, summarize
from ..prediction.model import TrainingConfig
from ..prediction.splitting import review_ids
from . import io
from .artifacts import write_csv
from .documents import document_population, embed_documents
from .io import write_json

logger = logging.getLogger(__name__)


def experiment_tasks(run: Path) -> tuple[dict[str, Task], dict]:
    manifest = run / "sample_manifest.json"
    if not manifest.exists():
        return load_tasks(run)
    samples = io.read_json(manifest)
    tasks = {}
    for name in samples["predicates"]:
        result = io.load_calibration(run / "calibration" / f"{name}.json")
        tasks[name] = Task(
            result,
            [
                r
                for r in result.records
                if samples["split_by_tuple"][r.tuple_id] == "fit"
            ],
            [
                r
                for r in result.records
                if samples["split_by_tuple"][r.tuple_id] == "target"
            ],
        )
    target_reviews = set().union(
        *(review_ids(r.tuple_id) for t in tasks.values() for r in t.targets)
    )

    def text_hash(key):
        return hashlib.sha256(
            samples["objects"][key]["text"].strip().encode()
        ).hexdigest()

    target_texts = {text_hash(key) for key in target_reviews}
    removed = []
    for name, task in tasks.items():
        kept = []
        for record in task.calibration:
            if any(
                text_hash(key) in target_texts for key in review_ids(record.tuple_id)
            ):
                removed.append(
                    dict(
                        predicate=name,
                        tuple_id=record.tuple_id,
                        reason="Identical review text appears on target side",
                    )
                )
            else:
                kept.append(record)
        task.calibration = kept
    train_reviews = set().union(
        *(review_ids(r.tuple_id) for t in tasks.values() for r in t.calibration)
    )
    assert train_reviews.isdisjoint(target_reviews)
    assert {text_hash(key) for key in train_reviews}.isdisjoint(target_texts)
    return tasks, dict(
        underlying_review_overlap=[],
        identical_review_text_overlap=[],
        removed_training_records_for_duplicate_text=removed,
        train_underlying_reviews=len(train_reviews),
        target_underlying_reviews=len(target_reviews),
        split_source="sample_manifest.json; training duplicate-text purge against fixed targets",
    )


def canonicalize(tasks: dict[str, Task]) -> dict[str, list[str]]:
    """Identical base queries share one model and one label per physical tuple."""
    groups = {}
    for name, t in tasks.items():
        groups.setdefault(
            query_key(t.result.predicate.base, t.result.predicate.kind), []
        ).append(name)
    for names in groups.values():
        held = {
            v.text
            for name in names
            for v in tasks[name].result.variants
            if v.role == "eval"
        }
        records = {}
        for name in names:
            for record in tasks[name].calibration + tasks[name].targets:
                records.setdefault(record.tuple_id, []).append(record)
        canonical = {}
        for key, items in records.items():
            if len({r.cached_answer for r in items}) != 1:
                raise ValueError(f"Conflicting base answers for {key}")
            fit = {
                o.question: o
                for r in items
                for o in r.fit_observations()
                if o.question not in held
            }
            estimate = estimate_threshold(
                [o.similarity for o in fit.values()],
                [int(o.match) for o in fit.values()],
            )
            canonical[key] = (list(fit.values()), estimate)
        for name in names:

            def update(record):
                fit, estimate = canonical[record.tuple_id]
                return replace(
                    record,
                    threshold=estimate,
                    observations=tuple(fit + record.eval_observations()),
                )

            tasks[name].calibration = [update(r) for r in tasks[name].calibration]
            tasks[name].targets = [update(r) for r in tasks[name].targets]
    return groups


def tuple_vectors(run: Path) -> dict[str, np.ndarray]:
    path = run / "document_embeddings.npz"
    embed_documents(run)
    with np.load(path, allow_pickle=False) as data:
        vectors = dict(
            zip(data["tuple_ids"].tolist(), data["vectors"].astype(np.float32))
        )
    if not all(np.isfinite(v).all() for v in vectors.values()):
        raise ValueError("Non-finite tuple embeddings")
    return vectors


def main(run_directory: str | Path, config: TrainingConfig | None = None) -> None:
    run = Path(run_directory).resolve()
    out = run / "per_query_prediction"
    out.mkdir(exist_ok=True)
    config = config or TrainingConfig(
        hidden_dim=32, epochs=400, learning_rate=0.001, weight_decay=0.01, seed=0
    )
    tasks, audit = experiment_tasks(run)
    groups = canonicalize(tasks)
    vectors = tuple_vectors(run)
    populations, _ = document_population(run)
    checkpoints = {}
    training_rows = []
    oof_rows = []
    target_rows = []
    all_rows = []
    models = []
    predicted = {}
    safe = {}
    margins = {}
    learning_curves = {}
    for model_id, names in groups.items():
        predicate = tasks[names[0]].result.predicate
        calibration = {r.tuple_id: r for n in names for r in tasks[n].calibration}
        targets = {r.tuple_id: r for n in names for r in tasks[n].targets}
        if set(calibration) & set(targets):
            raise ValueError("Query-level tuple split overlap")
        eligible = [r for r in calibration.values() if r.threshold.t_hat is not None]
        if len(eligible) < 3:
            raise ValueError(f"Too few valid thresholds for {names}: {len(eligible)}")
        ids = [r.tuple_id for r in eligible]
        x = np.stack([vectors[key] for key in ids])
        y = np.asarray([r.threshold.t_hat for r in eligible], dtype=np.float32)
        fitted = train(predicate.base, predicate.kind, ids, x, y, config)
        learning_curves[model_id] = fitted.history
        checkpoint = out / "checkpoints" / f"{model_id}.pt"
        fitted.model.save(
            checkpoint,
            dict(
                tasks=names,
                margin=fitted.margin,
                training_tuple_ids=ids,
                embedding_model=io.read_json(run / "run_config.json")[
                    "embedding_model"
                ],
                encoder_fingerprint=io.read_json(run / "query_vectors.meta.json"),
                training_label_source="fixed-base fit variants; held-out query answers excluded",
            ),
        )
        loaded = TupleEmbeddingThresholdModel.load(checkpoint)
        test_ids = list(targets)
        test_x = np.stack([vectors[key] for key in test_ids])
        raw = fitted.model.predict(test_x)
        np.testing.assert_array_equal(raw, loaded.predict(test_x))
        for key, value in zip(test_ids, raw):
            predicted[(model_id, key)] = float(value)
            safe[(model_id, key)] = float(np.clip(float(value) + fitted.margin, 0, 1))
        for i, record in enumerate(eligible):
            training_rows.append(
                dict(model_id=model_id, tuple_id=record.tuple_id, threshold=float(y[i]))
            )
            oof_rows.append(
                dict(
                    model_id=model_id,
                    tuple_id=record.tuple_id,
                    fold=int(fitted.folds[i]),
                    reference_threshold=float(y[i]),
                    predicted=float(fitted.oof[i]),
                    residual=float(y[i] - fitted.oof[i]),
                )
            )
        infer_ids = sorted(
            {
                key
                for name in names
                for key in populations[tasks[name].result.predicate.population]
            }
        )
        infer_values = fitted.model.predict(
            np.stack([vectors[key] for key in infer_ids])
        )
        labelled_ids = {r.tuple_id for n in names for r in tasks[n].result.records}
        for key, value in zip(infer_ids, infer_values):
            all_rows.append(
                dict(
                    model_id=model_id,
                    base_query=predicate.base,
                    tuple_id=key,
                    predicted_threshold=float(value),
                    safe_threshold=float(np.clip(float(value) + fitted.margin, 0, 1)),
                    role="fit"
                    if key in ids
                    else "held_out_target"
                    if key in targets
                    else "labelled_not_used_for_fit"
                    if key in labelled_ids
                    else "inference_only",
                )
            )
        info = dict(
            model_id=model_id,
            base_query=predicate.base,
            tasks=names,
            n_calibration=len(calibration),
            n_training=len(eligible),
            undefined_training_labels=len(calibration) - len(eligible),
            n_target=len(targets),
            n_all_predicted=len(infer_ids),
            input_dim=x.shape[1],
            parameters=sum(
                p.numel() for p in fitted.model.predictor.model.parameters()
            ),
            margin=fitted.margin,
            raw_90th_percentile=fitted.raw_margin,
            final_train_mse=fitted.history[-1],
            folds=fitted.fold_audit,
            checkpoint=str(checkpoint.relative_to(run)),
            checkpoint_verified=True,
        )
        models.append(info)
        checkpoints[model_id] = str(checkpoint.relative_to(run))
        margins[model_id] = fitted.margin
        logger.info(
            "Trained model %s for %s: %d valid tuples, target %d, margin %.3f",
            model_id,
            names,
            len(eligible),
            len(targets),
            fitted.margin,
        )
    decisions = []
    prediction = []
    safe_decisions = []
    regression_rows = []
    for name, t in tasks.items():
        model_id = query_key(t.result.predicate.base, t.result.predicate.kind)
        for record in t.targets:
            raw = predicted[(model_id, record.tuple_id)]
            adjusted = safe[(model_id, record.tuple_id)]
            target_rows.append(
                dict(
                    predicate=name,
                    model_id=model_id,
                    tuple_id=record.tuple_id,
                    reference_threshold=record.threshold.t_hat,
                    predicted=raw,
                    safe_threshold=adjusted,
                    margin=margins[model_id],
                )
            )
            if record.threshold.t_hat is not None:
                regression_rows.append(
                    (model_id, record.tuple_id, float(record.threshold.t_hat), raw)
                )
            for obs in record.eval_observations():
                decisions.append(
                    Decision(name, record.tuple_id, record.threshold.t_hat, obs)
                )
                prediction.append(raw)
                safe_decisions.append(
                    dict(
                        category=obs.category,
                        reused=obs.similarity >= adjusted,
                        match=bool(obs.match),
                    )
                )
    aggregate, uniform, replay = evaluate(
        tasks, decisions, np.asarray(prediction), 0.0, set()
    )
    for category, rules in aggregate.items():
        rows = (
            safe_decisions
            if category == "all"
            else [r for r in safe_decisions if r["category"] == category]
        )
        rules["predict_margin"] = summarize(rows)

    def regression(rows):
        unique = {(mid, key): (truth, pred) for mid, key, truth, pred in rows}
        if not unique:
            return dict(
                n=0, mae=None, rmse=None, r2=None, within_0_05=None, within_0_10=None
            )
        true = np.asarray([v[0] for v in unique.values()])
        pred = np.asarray([v[1] for v in unique.values()])
        err = pred - true
        denom = float(np.sum((true - true.mean()) ** 2))
        return dict(
            n=len(true),
            mae=float(np.mean(abs(err))),
            rmse=float(np.sqrt(np.mean(err**2))),
            r2=float(1 - np.sum(err**2) / denom) if denom else None,
            within_0_05=float(np.mean(abs(err) <= 0.05)),
            within_0_10=float(np.mean(abs(err) <= 0.1)),
        )

    regression_all = regression(regression_rows)
    per_model_reg = {
        mid: regression([r for r in regression_rows if r[0] == mid]) for mid in groups
    }
    write_json(
        out / "training_config.json",
        dict(
            mode="one_model_per_exact_base_query",
            network=asdict(config),
            input="raw_tuple_embedding_only",
            query_embedding_input=False,
            cached_answer_input=False,
            auxiliary_features_input=False,
            pca=False,
            models=len(models),
            tasks=len(tasks),
            training_unique_query_tuple_pairs=len(training_rows),
            all_predicted_query_tuple_pairs=len(all_rows),
            target_predicate_tuple_records=len(target_rows),
            neural_device="cpu",
            neural_dtype="float32",
        ),
    )
    write_json(out / "models.json", models)
    write_json(out / "training_history.json", learning_curves)
    write_json(out / "split_audit.json", audit)
    write_json(
        out / "regression_metrics.json",
        dict(
            aggregate=regression_all,
            per_model=per_model_reg,
            scored_unit="unique model/query,tuple pairs",
            target_predicate_tuple_records=len(target_rows),
        ),
    )
    write_json(
        out / "metrics.json",
        dict(
            aggregate=aggregate,
            decisions=len(decisions),
            models=len(models),
            checkpoint_verified=True,
            reference_protocol=io.read_json(run / "run_config.json").get(
                "reference_protocol", "original_single_question"
            ),
            replay_scope="Original select_action; pooled per-task state; fixed base candidate; warm-started calibration. Not per-entry cold-start evaluation.",
        ),
    )
    for name, rows in [
        ("training_examples.csv", training_rows),
        ("oof_predictions.csv", oof_rows),
        ("predicted_thresholds.csv", target_rows),
        ("all_tuple_thresholds.csv", all_rows),
        ("query_uniform_thresholds.csv", uniform),
        ("vcache_replay_decisions.csv", replay),
        (
            "evaluation_summary.csv",
            [
                dict(category=c, method=m, **s)
                for c, rules in aggregate.items()
                for m, s in rules.items()
            ],
        ),
    ]:
        write_csv(out / name, rows)
    write_json(
        run / "ACTIVE_PREDICTION.json",
        dict(
            mode="one_model_per_base_query",
            feature_source="tuple_embedding_only",
            artifact_directory="per_query_prediction",
            checkpoints=checkpoints,
            metrics="per_query_prediction/metrics.json",
            all_tuple_thresholds="per_query_prediction/all_tuple_thresholds.csv",
        ),
    )
    logger.info(
        "Finished %d query-specific models. Regression: %s; cache results: %s",
        len(models),
        regression_all,
        aggregate["all"],
    )

"""Per-base model routing and strictly tuple-only numerical features."""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from per_tuple_threshold.data.expanded_movie import build_samples
from per_tuple_threshold.llm.batch_labeler import BatchReferenceLabeler, answer_key
from per_tuple_threshold.prediction.embedding_only.model import (
    TupleEmbeddingThresholdModel,
    query_key,
)
from per_tuple_threshold.prediction.model import TrainingConfig
from per_tuple_threshold.prediction.splitting import review_ids


def test_same_base_routes_to_same_model_not_task_id():
    assert query_key("positive?", "yes_no") == query_key("positive?", "yes_no")
    assert query_key("positive?", "yes_no") != query_key("negative?", "yes_no")
    assert set(inspect.signature(TupleEmbeddingThresholdModel.fit).parameters) == {
        "self",
        "tuple_vectors",
        "thresholds",
    }


def test_embedding_only_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(12, 8)).astype(np.float32)
    model = TupleEmbeddingThresholdModel(
        8, "fixed base", "yes_no", TrainingConfig(epochs=10)
    )
    model.fit(x, np.linspace(0, 1, 12, dtype=np.float32))
    expected = model.predict(x)
    model.save(tmp_path / "model.pt")
    loaded = TupleEmbeddingThresholdModel.load(tmp_path / "model.pt")
    np.testing.assert_array_equal(expected, loaded.predict(x))
    assert loaded.metadata["query_embedding_input"] is False
    assert loaded.metadata["cached_answer_input"] is False
    with pytest.raises(ValueError, match="finite"):
        model.predict(np.full((2, 8), np.nan))


def test_expanded_samples_physical_review_isolation(tmp_path):
    import pandas as pd

    from per_tuple_threshold.data.sembench import ANT_MAN_MOVIE_ID

    rows = [
        dict(id=movie, reviewId=i, reviewText=f"review {movie} {i}")
        for movie in ["taken_3", ANT_MAN_MOVIE_ID, "other"]
        for i in range(30)
    ]
    path = tmp_path / "Reviews.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    a = build_samples(path, general_size=24, taken_size=24, pair_size=12, score_size=24)
    b = build_samples(path, general_size=24, taken_size=24, pair_size=12, score_size=24)
    assert a == b
    train = set()
    test = set()
    for ids in a["populations"].values():
        for key in ids:
            (train if a["split_by_tuple"][key] == "fit" else test).update(
                review_ids(key)
            )
    assert train.isdisjoint(test)
    assert len(a["populations"]["general"]) == 24


def test_batch_reference_cache_resumes_and_deduplicates(tmp_path, monkeypatch):
    labeler = BatchReferenceLabeler(
        "anthropic", "test-model", tmp_path / "answers.json"
    )
    calls = []

    class Client:
        def complete(self, messages, max_tokens, temperature):
            calls.append(messages)
            return '["YES", "NO"]'

    monkeypatch.setattr(labeler, "_client", lambda: Client())
    jobs = [
        ("yes_no", "review", "q1", "fit"),
        ("yes_no", "review", "q2", "fit"),
        ("yes_no", "review", "q1", "fit"),
    ]
    stats = labeler.run(jobs, workers=1, batch_size=64)
    assert stats["completed_batches"] == 1 and len(calls) == 1
    assert (
        labeler.cache[answer_key("test-model", "yes_no", "q2", "review")]["answer"]
        == "NO"
    )
    resumed = BatchReferenceLabeler(
        "anthropic", "test-model", tmp_path / "answers.json"
    )
    assert resumed.run(jobs, workers=1)["completed_batches"] == 0


def test_malformed_batch_splits_without_caching_wrong_answer_count(
    tmp_path, monkeypatch
):
    import per_tuple_threshold.llm.batch_labeler as module

    labeler = BatchReferenceLabeler("anthropic", "model", tmp_path / "answers.json")
    monkeypatch.setattr(module.time, "sleep", lambda _: None)

    class Client:
        def complete(self, messages, max_tokens, temperature):
            text = messages[0]["content"]
            if "exactly 2 entries" in text:
                return '["YES"]'
            return '["NO"]' if "q2" in text else '["YES"]'

    monkeypatch.setattr(labeler, "_client", lambda: Client())
    stats = labeler.run(
        [("yes_no", "review", "q1", "fit"), ("yes_no", "review", "q2", "fit")],
        workers=1,
    )
    assert stats["attempted_requests"] == 4
    assert (
        labeler.cache[answer_key("model", "yes_no", "q1", "review")]["answer"] == "YES"
    )
    assert (
        labeler.cache[answer_key("model", "yes_no", "q2", "review")]["answer"] == "NO"
    )


def test_canonical_query_pool_excludes_eval_text_from_sibling_task(monkeypatch):
    from per_tuple_threshold.pipeline.per_query import canonicalize
    from per_tuple_threshold.prediction.dataset import Task
    from per_tuple_threshold.schema import (
        Observation,
        ThresholdEstimate,
        TupleCalibration,
    )

    captured = []

    def estimate(similarities, labels):
        captured.append((similarities, labels))
        return ThresholdEstimate(0.6, 1.0, None, "test")

    monkeypatch.setattr(
        "per_tuple_threshold.pipeline.per_query.estimate_threshold", estimate
    )

    def obs(q, s):
        return Observation(q, "fit", "paraphrase", q, s, None, "YES", True)

    record = TupleCalibration(
        "movie:1",
        "",
        "review",
        "YES",
        ThresholdEstimate(0.4, 1.0, None, "old"),
        (obs("base", 1.0), obs("held elsewhere", 0.9), obs("keep", 0.8)),
    )
    predicate = SimpleNamespace(base="same fixed query", kind="yes_no")
    a = Task(SimpleNamespace(predicate=predicate, variants=[]), [record], [])
    b = Task(
        SimpleNamespace(
            predicate=predicate,
            variants=[SimpleNamespace(role="eval", text="held elsewhere")],
        ),
        [record],
        [],
    )
    groups = canonicalize({"a": a, "b": b})
    assert len(groups) == 1
    assert captured == [([1.0, 0.8], [1, 1])]
    assert a.calibration[0].threshold.t_hat == b.calibration[0].threshold.t_hat == 0.6


def test_default_predict_command_routes_to_embedding_only_parser():
    from per_tuple_threshold.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["predict", "--run-dir", "/tmp/run"])
    assert args.hidden_dim == 32 and args.learning_rate == 0.001
    assert not hasattr(args, "embedding_model")
    for command in ["predict-shared", "predict-legacy"]:
        with pytest.raises(SystemExit):
            parser.parse_args([command, "--run-dir", "/tmp/run"])
    with pytest.raises(SystemExit):
        parser.parse_args(["calibrate", "--include-unused-in-fit"])


def test_expanded_loader_purges_identical_target_text(tmp_path, monkeypatch):
    import json

    from per_tuple_threshold.pipeline.per_query import experiment_tasks

    manifest = {
        "predicates": {"p": {}},
        "split_by_tuple": {"movie:1": "fit", "movie:2": "target"},
        "objects": {
            "movie:1": {"text": "identical review"},
            "movie:2": {"text": "identical review"},
        },
    }
    (tmp_path / "sample_manifest.json").write_text(json.dumps(manifest))
    result = SimpleNamespace(
        records=[
            SimpleNamespace(tuple_id="movie:1"),
            SimpleNamespace(tuple_id="movie:2"),
        ]
    )
    monkeypatch.setattr(
        "per_tuple_threshold.pipeline.per_query.io.load_calibration", lambda _: result
    )
    tasks, audit = experiment_tasks(tmp_path)
    assert not tasks["p"].calibration
    assert len(tasks["p"].targets) == 1
    assert len(audit["removed_training_records_for_duplicate_text"]) == 1
    assert audit["identical_review_text_overlap"] == []


def test_score_format_retry_does_not_coerce_binary_answer(tmp_path, monkeypatch):
    import per_tuple_threshold.llm.batch_labeler as module

    labeler = BatchReferenceLabeler(
        "anthropic", "score-model", tmp_path / "answers.json"
    )
    calls = []

    class Client:
        def complete(self, messages, max_tokens, temperature):
            calls.append(messages)
            return '["NO"]' if len(calls) == 1 else '["2"]'

    monkeypatch.setattr(labeler, "_client", lambda: Client())
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    labeler.run([("score", "review", "score question", "fit")], workers=1)
    saved = labeler.cache[
        answer_key("score-model", "score", "score question", "review")
    ]
    assert saved["answer"] == "2"
    assert len(calls) == 2 and calls[1][-1]["role"] == "user"
    assert "YES/NO is invalid" in calls[1][-1]["content"]


def test_query_specific_pipeline_encodes_trains_and_predicts_all_tuples(
    tmp_path, monkeypatch
):
    import csv

    from per_tuple_threshold.pipeline import documents, io
    from per_tuple_threshold.pipeline.per_query import main
    from per_tuple_threshold.schema import (
        Observation,
        Predicate,
        PredicateCalibration,
        QueryVariant,
        ThresholdEstimate,
        TupleCalibration,
    )

    keys = [f"movie:{i}" for i in range(11)]
    predicates = {
        "positive": Predicate("positive", "yes_no", "general", "Is it positive?"),
        "positive_copy": Predicate(
            "positive_copy", "yes_no", "general", "Is it positive?"
        ),
        "negative": Predicate("negative", "yes_no", "general", "Is it negative?"),
    }
    metadata = {"runtime": {}, "model": "synthetic-encoder"}
    io.write_json(
        tmp_path / "run_config.json", {"embedding_model": "synthetic-encoder"}
    )
    io.write_json(tmp_path / "query_vectors.meta.json", metadata)
    io.write_json(
        tmp_path / "sample_manifest.json",
        {
            "predicates": predicates,
            "split_by_tuple": {
                key: "fit" if i < 8 else "target" for i, key in enumerate(keys[:10])
            },
            "inference_populations": {"general": keys},
            "objects": {
                key: {"text": f"unique review {i}"} for i, key in enumerate(keys)
            },
        },
    )
    for name, predicate in predicates.items():
        variants = [
            QueryVariant(
                "eval", "eval", "opposite", f"opposite of {predicate.base}", 0.9
            )
        ]
        records = []
        for i, key in enumerate(keys[:10]):
            observations = [
                Observation(
                    f"fit{j}",
                    "fit",
                    "paraphrase",
                    f"{predicate.base} variant {j}",
                    similarity,
                    None,
                    "YES" if similarity >= 0.5 else "NO",
                    similarity >= 0.5,
                )
                for j, similarity in enumerate([0.1, 0.2, 0.3, 0.6, 0.7, 0.8, 1.0])
            ]
            observations.append(
                Observation(
                    "eval", "eval", "opposite", variants[0].text, 0.9, None, "NO", False
                )
            )
            records.append(
                TupleCalibration(
                    key,
                    "",
                    f"unique review {i}",
                    "YES",
                    ThresholdEstimate(0.5, 1.0, None, "test"),
                    tuple(observations),
                )
            )
        io.write_json(
            tmp_path / "calibration" / f"{name}.json",
            PredicateCalibration(
                predicate, variants, records, ThresholdEstimate(0.5, 1.0, None, "test")
            ),
        )

    calls = []

    class Encoder:
        def __init__(self, model):
            assert model == "synthetic-encoder"

        def encode_documents(self, texts):
            calls.extend(texts)
            return {
                text: np.array(
                    [1.0, float(text.rsplit(" ", 1)[1]), 0.5], dtype=np.float32
                )
                for text in texts
            }

    monkeypatch.setattr(documents, "Embedder", Encoder)
    monkeypatch.setattr(documents, "vector_fingerprint", lambda _: metadata)
    main(tmp_path, TrainingConfig(epochs=5))
    active = io.read_json(tmp_path / "ACTIVE_PREDICTION.json")
    assert len(active["checkpoints"]) == 2
    models = io.read_json(tmp_path / "per_query_prediction/models.json")
    assert sorted(len(model["tasks"]) for model in models) == [1, 2]
    assert all(
        model["n_training"] == 8 and model["n_all_predicted"] == 11 for model in models
    )
    with (tmp_path / "per_query_prediction/all_tuple_thresholds.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 22
    assert len({(row["model_id"], row["tuple_id"]) for row in rows}) == 22
    assert sum(row["role"] == "inference_only" for row in rows) == 2
    assert len(calls) == 11

    documents.embed_documents(tmp_path)
    assert len(calls) == 11
    manifest = io.read_json(tmp_path / "sample_manifest.json")
    manifest["objects"][keys[-1]]["text"] = "modified review"
    io.write_json(tmp_path / "sample_manifest.json", manifest)
    with pytest.raises(ValueError, match="provenance"):
        documents.embed_documents(tmp_path)


def test_grouped_oof_keeps_connected_pair_reviews_in_one_fold():
    from per_tuple_threshold.prediction.embedding_only.training import train

    ids = [
        "pair:1:2",
        "pair:2:3",
        "ant_man_and_the_wasp_quantumania:3",
        "movie:4",
        "movie:5",
        "movie:6",
        "movie:7",
    ]
    x = np.random.default_rng(4).normal(size=(len(ids), 4)).astype(np.float32)
    y = np.linspace(0.2, 0.8, len(ids), dtype=np.float32)
    fitted = train("fixed base", "yes_no", ids, x, y, TrainingConfig(epochs=5))
    assert len(set(fitted.folds[:3])) == 1
    for fold in set(fitted.folds):
        training = set().union(
            *(review_ids(key) for key, group in zip(ids, fitted.folds) if group != fold)
        )
        validation = set().union(
            *(review_ids(key) for key, group in zip(ids, fitted.folds) if group == fold)
        )
        assert training.isdisjoint(validation)
    assert np.isfinite(fitted.oof).all()
    assert 0 <= fitted.margin <= 0.2


def test_standard_run_document_population_includes_unlabeled_reviews(tmp_path):
    import pandas as pd

    from per_tuple_threshold.pipeline import io
    from per_tuple_threshold.pipeline.documents import document_population

    source = tmp_path / "Reviews.csv"
    pd.DataFrame(
        [
            {"id": "taken_3", "reviewId": i, "reviewText": f"review {i}"}
            for i in range(4)
        ]
    ).to_csv(source, index=False)
    io.write_json(tmp_path / "run_config.json", {"reviews_csv": str(source)})
    io.write_json(tmp_path / "selected_variants.json", {})
    populations, objects = document_population(tmp_path)
    assert populations["general"] == [f"taken_3:{i}" for i in range(4)]
    assert populations["taken_3"] == populations["general"]
    assert len(objects) == 4


def test_expanded_preparation_assigns_every_candidate_and_updates_export_roles(
    tmp_path, monkeypatch
):
    import csv

    from per_tuple_threshold.pipeline import expanded_movie, io
    from per_tuple_threshold.pipeline.artifacts import write_csv
    from per_tuple_threshold.schema import Predicate

    source = tmp_path / "source"
    run = tmp_path / "expanded"
    source.mkdir()
    base = "Is the review positive?"
    pool = {
        "opposite": [f"opposite {i}" for i in range(6)],
        "paraphrase": [f"paraphrase {i}" for i in range(16)],
    }
    texts = [base] + sum(pool.values(), [])
    np.savez_compressed(
        source / "query_vectors.npz",
        texts=np.asarray(texts),
        vectors=np.tile(np.array([1.0, 0.0]), (len(texts), 1)),
    )
    io.write_json(source / "query_vectors.meta.json", {"runtime": {}})
    io.write_json(source / "run_config.json", {"embedding_model": "test-model"})
    io.write_json(source / "generated_pools.json", {"p": pool})
    io.write_json(source / "selected_variants.json", {"p": []})
    io.write_json(
        source / "calibration/p.json",
        {"predicate": Predicate("p", "yes_no", "general", base)},
    )
    io.write_json(source / "similarity_summary.json", {})
    write_csv(
        source / "query_similarities.csv",
        [
            {"predicate": "p", "query": text, "similarity": 1.0, "role": "unused"}
            for text in texts[1:]
        ],
    )
    monkeypatch.setattr(
        expanded_movie, "reviews_path", lambda _: tmp_path / "Reviews.csv"
    )
    monkeypatch.setattr(
        expanded_movie,
        "build_samples",
        lambda *args, **kwargs: {
            "source_unique_reviews": 0,
            "populations": {},
            "objects": {},
        },
    )
    expanded_movie.prepare(source, run, tmp_path)
    variants = io.read_json(run / "selected_variants.json")["p"]
    assert len(variants) == len(texts) - 1
    assert {
        v["text"]
        for v in variants
        if v["category"] == "opposite" and v["role"] == "fit"
    } == set(pool["opposite"][2:])
    assert all(v["role"] in {"fit", "eval"} for v in variants)
    with (run / "query_similarities.csv").open() as stream:
        exported = list(csv.DictReader(stream))
    assert {(r["query"], r["role"]) for r in exported} == {
        (v["text"], v["role"]) for v in variants
    }

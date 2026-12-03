"""Synthetic checks for the similarity-weighted top-k vote. No model and no LLM."""

import csv
import json

import numpy as np
import pytest

from per_tuple_threshold.joint.evaluation import cosine_score
from per_tuple_threshold.topk.vote import (
    DECISION_COLUMNS, KS, main, score_encoder as topk_score, serving_scores, topk_vote,
)


def _flip_geometry():
    """Top-1 YES at s = 0.75; two NO neighbours at s = 0.5.

    0.5 + 0.5 = 1 > 0.75, so k = 3 serves NO. Winning share is 1 / 1.75.
    Score = (1 / 1.75) * 0.75 = 3/7. Dots are 0.5 and 0, so s is exact.
    """
    query = np.array([[1.0, 0.0]])
    catalog = np.array([
        [0.5, np.sqrt(0.75)],
        [0.0, 1.0],
        [0.0, 1.0],
    ])
    return query, catalog, [1, 0, 0], ["r0", "r1", "r2"]


def test_serving_scores_match_cosine_score():
    rng = np.random.default_rng(0)
    queries = rng.normal(size=(4, 8))
    catalog = rng.normal(size=(5, 8))
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    catalog /= np.linalg.norm(catalog, axis=1, keepdims=True)
    got = serving_scores(queries, catalog)
    expect = cosine_score(queries[:, None, :], catalog[None, :, :])
    assert got.shape == expect.shape
    assert np.allclose(got, expect)


def test_k1_score_is_top1_similarity():
    rng = np.random.default_rng(1)
    catalog = rng.normal(size=(6, 4))
    queries = rng.normal(size=(5, 4))
    catalog /= np.linalg.norm(catalog, axis=1, keepdims=True)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    answers = [i % 2 for i in range(6)]
    reviews = [f"c{i}" for i in range(6)]
    query_reviews = ["c0", "c1", "other", "c3", "c0"]
    truth = [0, 1, 0, 1, 1]
    rows = topk_vote(catalog, answers, reviews, queries, truth, query_reviews, ks=[1])
    assert len(rows) == 5
    for i, row in enumerate(rows):
        sims = np.asarray(cosine_score(queries[i], catalog), dtype=np.float64)
        j = int(np.argsort(-sims, kind="mergesort")[0])
        assert row["served"] == answers[j]
        assert row["score"] == pytest.approx(float(sims[j]))
        assert row["top1_score"] == pytest.approx(row["score"])
        assert row["neighbour_same_review"] == int(reviews[j] == query_reviews[i])
        assert row["match"] == int(row["served"] == truth[i])


def test_k3_weaker_pair_outweighs_top1():
    query, catalog, answers, reviews = _flip_geometry()
    rows = {r["k"]: r for r in topk_vote(
        catalog, answers, reviews, query, [1], ["r0"], ks=[1, 3, 50])}
    assert rows[1]["served"] == 1
    assert rows[1]["score"] == pytest.approx(0.75)
    assert rows[3]["served"] == 0
    assert rows[3]["served"] != rows[1]["served"]
    assert rows[3]["top1_score"] == pytest.approx(rows[1]["top1_score"])
    # Only three catalog rows, so k = 50 is the same vote as k = 3.
    assert rows[50]["served"] == rows[3]["served"]
    assert rows[50]["score"] == pytest.approx(rows[3]["score"])


def test_weight_share_times_top1():
    query, catalog, answers, reviews = _flip_geometry()
    row = topk_vote(catalog, answers, reviews, query, [1], ["r0"], ks=[3])[0]
    top1 = 0.75
    winning = 0.5 + 0.5
    total = top1 + winning
    assert row["top1_score"] == pytest.approx(top1)
    assert row["served"] == 0
    assert row["score"] == pytest.approx((winning / total) * top1)
    assert row["score"] == pytest.approx(3 / 7)
    assert row["match"] == 0
    assert row["neighbour_same_review"] == 1


def test_same_review_versus_different_review():
    catalog = np.eye(2)
    queries = np.eye(2)
    rows = topk_vote(catalog, [1, 0], ["same", "other"], queries, [1, 1], ["same", "same"], ks=[1])
    assert rows[0]["neighbour_same_review"] == 1
    assert rows[0]["served"] == 1
    assert rows[1]["neighbour_same_review"] == 0
    assert rows[1]["served"] == 0


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _tiny_run(root):
    """Two predicates, two test reviews, one ft review whose vector must be ignored.

    M01/r0 variant [1, 0] is closer to M02's base on r0 than to its own base.
    The ft review stores an even closer [1, 0] and must not win.
    """
    run = root / "run"
    b2 = np.array([0.6, 0.8], dtype=np.float64)
    b2 = b2 / np.linalg.norm(b2)
    rows = [
        dict(id="r0", text="a", stratum="pos", split="test"),
        dict(id="r1", text="b", stratum="pos", split="test"),
        dict(id="r2", text="c", stratum="pos", split="ft"),
    ]
    manifest = dict(fingerprint="fp-test", rows=rows)
    v1 = "is it good, overall?"
    labels = dict(manifest="fp-test", tasks={
        "M01": dict(
            queries=[dict(text="b1", role="base"), dict(text=v1, role="test"),
                     dict(text="fit-only", role="fit")],
            answers={"r0": {"b1": 1, v1: 1}, "r1": {"b1": 0, v1: 1}, "r2": {"b1": 1}}),
        "M02": dict(
            queries=[dict(text="b2", role="base"), dict(text="v2", role="test")],
            answers={"r0": {"b2": 0, "v2": 0}, "r1": {"b2": 1, "v2": 0}, "r2": {"b2": 0}}),
    })
    keys = [
        ["M01", "r0", "b1"],
        ["M01", "r1", "b1"],
        ["M02", "r0", "b2"],
        ["M02", "r1", "b2"],
        ["M01", "r2", "b1"],
        ["M01", "r0", v1],
        ["M01", "r1", v1],
        ["M02", "r0", "v2"],
        ["M02", "r1", "v2"],
    ]
    vectors = np.array([
        [-1.0, 0.0],
        [-1.0, 0.0],
        b2,
        [-1.0, 0.0],
        [1.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
        [-1.0, 0.0],
    ], dtype=np.float64)
    return run, manifest, labels, keys, vectors, v1, b2


def _save_cache(directory, keys, vectors):
    directory.mkdir(parents=True, exist_ok=True)
    _write_json(directory / "metadata.json", dict(keys=keys, mode="concat"))
    np.savez(directory / "embeddings.npz", vectors=vectors, document_features=np.zeros((0, 0)))


def _read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_cli_writes_score_and_match(tmp_path):
    run, manifest, labels, keys, vectors, v1, b2 = _tiny_run(tmp_path)
    _write_json(run / "manifest.json", manifest)
    _write_json(run / "labels.json", labels)
    for tag in ("concat_original", "concat_ft"):
        _save_cache(run / "vectors" / tag, keys, vectors)
    out = tmp_path / "out"
    assert main(["--run", str(run), "--out", str(out)]) == 0
    decisions = _read_csv(out / "decisions.csv")
    assert list(decisions[0].keys()) == list(DECISION_COLUMNS)
    assert {r["encoder"] for r in decisions} == {"concat_original", "concat_ft"}
    assert {int(r["k"]) for r in decisions} == set(KS)
    assert "r2" not in {r["tuple_id"] for r in decisions}
    order = [(r["encoder"], r["predicate"], r["tuple_id"], r["question"], int(r["k"])) for r in decisions]
    assert order == sorted(order)
    expected = float(cosine_score(np.array([1.0, 0.0]), b2))
    same = next(r for r in decisions if r["encoder"] == "concat_original" and r["predicate"] == "M01"
                and r["tuple_id"] == "r0" and r["question"] == v1 and r["k"] == "1")
    # Neighbour is M02's base on the same review, not M01's own base and not the ft review.
    assert same["neighbour_same_review"] == "1"
    assert same["match"] == "0"
    assert float(same["score"]) == pytest.approx(expected, abs=1e-3)
    assert float(same["top1_score"]) == pytest.approx(expected, abs=1e-3)
    assert float(same["top1_score"]) < 0.95
    other = next(r for r in decisions if r["encoder"] == "concat_ft" and r["predicate"] == "M01"
                 and r["tuple_id"] == "r1" and r["question"] == v1 and r["k"] == "1")
    assert other["neighbour_same_review"] == "0"
    assert float(other["score"]) == pytest.approx(float(other["top1_score"]))


# ---- sidecar, build_vectors, pseudo-runs ----

class _Model:
    def eval(self):
        pass


class _FakeEncoder:
    """Deterministic unit vectors from (question, document) text; no model."""
    model = _Model()
    mode = "concat"

    def encode(self, questions, documents, batch_size=16):
        import hashlib
        out = []
        for q, d in zip(questions, documents):
            seed = int.from_bytes(hashlib.sha256(f"{q}|{d}".encode()).digest()[:4], "little")
            v = np.random.default_rng(seed).normal(size=6)
            out.append(v / np.linalg.norm(v))
        return np.stack(out).astype(np.float32)


def _build(tmp_path, monkeypatch, flag):
    pytest.importorskip("torch")
    from per_tuple_threshold.joint import evaluation
    if flag:
        monkeypatch.setenv("JOINT_SAVE_TEST_VECTORS", "1")
    else:
        monkeypatch.delenv("JOINT_SAVE_TEST_VECTORS", raising=False)
    rows = [dict(id="r0", text="a", split="test"), dict(id="r1", text="b", split="mlp"),
            dict(id="r2", text="c", split="ft")]
    manifest = dict(fingerprint="fp", rows=rows)
    ans = lambda *qs: {q: 1 for q in qs}  # noqa: E731
    labels = dict(manifest="fp", tasks={"M01": dict(
        queries=[dict(text="b1", role="base"), dict(text="t1", role="test"),
                 dict(text="f1", role="fit")],
        answers={"r0": ans("b1", "t1", "f1"), "r1": ans("b1", "t1", "f1"), "r2": ans("b1")})})
    run = tmp_path / "run"
    run.mkdir()
    result = evaluation.build_vectors(manifest, labels, run, "m", "concat", "cpu", encoder=_FakeEncoder())
    return run, result


def test_build_vectors_sidecar_keys_and_vectors(tmp_path, monkeypatch):
    run, (meta, values, _) = _build(tmp_path, monkeypatch, True)
    side = run / "vectors" / "concat_original" / "test_variants.npz"
    with np.load(side) as saved:
        assert saved["keys"].tolist() == [["M01", "r0", "t1"]]
        assert saved["vectors"].dtype == np.float16
        expect = _FakeEncoder().encode(["t1"], ["a"])
        assert np.allclose(saved["vectors"], expect.astype(np.float16))
        assert np.allclose(saved["vectors"].astype(np.float32), expect, atol=1e-3)


def test_build_vectors_unset_is_identical(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    run_a, (meta_a, vec_a, _) = _build(tmp_path / "a", monkeypatch, False)
    run_b, (meta_b, vec_b, _) = _build(tmp_path / "b", monkeypatch, True)
    d = "vectors/concat_original"
    assert not (run_a / d / "test_variants.npz").exists()
    assert meta_a == meta_b and np.array_equal(vec_a, vec_b)
    with np.load(run_a / d / "embeddings.npz") as x, np.load(run_b / d / "embeddings.npz") as y:
        assert np.array_equal(x["vectors"], y["vectors"])


def test_sidecar_merge_three_keys(tmp_path):
    run, manifest, labels, keys, vectors, v1, b2 = _tiny_run(tmp_path)
    base = [i for i, k in enumerate(keys) if k[2] in ("b1", "b2")]
    variants = [i for i, k in enumerate(keys) if k[2] not in ("b1", "b2") and k[1] != "r2"]
    assert len(variants) == 4
    # Three of the four variants come from the sidecar; one stays in the base file.
    in_base = base + [variants[0]]
    side = variants[1:]
    directory = tmp_path / "cache"
    _save_cache(directory, [keys[i] for i in in_base], vectors[in_base])
    np.savez(directory / "test_variants.npz", keys=np.array([keys[i] for i in side], dtype=str),
             vectors=vectors[side].astype(np.float16))
    rows = topk_score(manifest, labels, "concat_original", directory)
    assert len(rows) == 4 * len(KS)
    assert {r["question"] for r in rows} == {v1, "v2"}


def test_pseudo_runs_layout_and_scores(tmp_path):
    run, manifest, labels, keys, vectors, v1, b2 = _tiny_run(tmp_path)
    _write_json(run / "manifest.json", manifest)
    _write_json(run / "labels.json", labels)
    for tag in ("concat_original", "concat_ft"):
        _save_cache(run / "vectors" / tag, keys, vectors)
    out, pseudo = tmp_path / "out", tmp_path / "pseudo"
    assert main(["--run", str(run), "--out", str(out), "--pseudo-runs", str(pseudo)]) == 0
    dirs = sorted(p.name for p in pseudo.iterdir())
    assert dirs == sorted(f"topk_{e}_k{k}" for e in ("concat_original", "concat_ft") for k in KS if k > 1)
    cells = {c: _read_csv(pseudo / "topk_concat_original_k3" / "evaluation" / c / "test_decisions.csv")
             for c in ("concat_original", "concat_ft")}
    for rows in cells.values():  # the per-request layout a vCache-style replay reads
        assert len(rows) == 4 and sorted({r["predicate"] for r in rows}) == ["M01", "M02"]
        assert {"predicate", "tuple_id", "question", "method", "score", "match"} <= set(rows[0])
        assert {r["method"] for r in rows} == {"per_query"}
    decisions = _read_csv(out / "decisions.csv")
    pick = lambda k: sorted(float(r["score"]) for r in decisions if r["encoder"] == "concat_original" and r["k"] == k)
    assert sorted(float(r["score"]) for r in cells["concat_ft"]) == pytest.approx(pick("3"))
    assert sorted(float(r["score"]) for r in cells["concat_original"]) == pytest.approx(pick("1"))


def test_all_sidecar_and_reuse_rows(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    from per_tuple_threshold.joint import evaluation
    from per_tuple_threshold.topk.vote import REUSE_COLUMNS, reuse_rows
    monkeypatch.setenv("JOINT_SAVE_TEST_VECTORS", "all")
    splits = ["ft"] * 2 + ["mlp"] * 8 + ["validation"] * 6 + ["test"] * 6
    rows = [dict(id=f"r{i}", text=f"doc{i}", split=s) for i, s in enumerate(splits)]
    manifest = dict(fingerprint="fp", rows=rows)
    roles = [("base", 1), ("fit", 12), ("validation", 4), ("test", 4)]
    queries = [dict(text=f"{r}{j}", role=r) for r, n in roles for j in range(n)]
    rng = np.random.default_rng(0)
    answers = {row["id"]: {q["text"]: int(rng.integers(2)) if q["role"] != "base" else 1 for q in queries}
               for row in rows}
    labels = dict(manifest="fp", tasks={"M01": dict(queries=queries, answers=answers),
                                       "M02": dict(queries=queries, answers=answers)})
    run = tmp_path / "run"
    run.mkdir()
    evaluation.build_vectors(manifest, labels, run, "m", "concat", "cpu", encoder=_FakeEncoder())
    side = run / "vectors" / "concat_original" / "test_variants.npz"
    with np.load(side) as saved:
        n_keys = len(saved["keys"])
    # mlp: 8 rows x 12 fit, validation: 6 x 4, test: 6 x 4, per predicate, 2 predicates.
    assert n_keys == 2 * (8 * 12 + 6 * 4 + 6 * 4)
    out = reuse_rows(manifest, labels, run / "vectors" / "concat_original", "concat_original")
    assert [r["k"] for r in out] == list(KS)
    assert set(REUSE_COLUMNS) == set(out[0])
    assert all(r["n"] == 2 * 6 * 4 and 0 <= r["guarded_reuse_rate"] <= r["raw_reuse_rate"] <= 1 for r in out)

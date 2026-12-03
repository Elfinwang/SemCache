"""Similarity-weighted top-k vote over one encoder's cached concat requests.

For each query (a variant on a review), the k nearest cached base questions on the same
split's reviews (all predicates) vote on the answer, weighted by s = (1 + cosine) / 2.
Score = winning weight share x top-1 similarity, so k = 1 is plain top-1 reuse.

Vectors come from ``build_vectors`` with ``JOINT_SAVE_TEST_VECTORS=1`` (test variants)
or ``=all`` (also fit/validation variants, needed for ``--reuse``).

CLI: ``--run DIR`` (manifest in DIR; labels and vectors under ``storage.artifact_dir``),
``--out`` for decisions.csv, ``--pseudo-runs DIR`` for per-k test_decisions.csv files
(cell concat_original = k = 1, concat_ft = k = K), ``--reuse`` for SemCache's per-query
threshold + guard per k (reuse_topk.csv).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

from per_tuple_threshold.joint.data import read_json
from per_tuple_threshold.joint.storage import artifact_dir

KS = (1, 3, 5, 10, 20, 50)
ENCODERS = ("concat_original", "concat_ft")
DECISION_COLUMNS = (
    "predicate", "tuple_id", "question", "encoder", "k", "score", "match",
    "neighbour_same_review", "top1_score",
)
REUSE_COLUMNS = ("encoder", "k", "raw_reuse_rate", "raw_reuse_precision", "guarded_reuse_rate",
                 "guarded_reuse_precision", "n", "margin")
PSEUDO_COLUMNS = ("predicate", "tuple_id", "question", "method", "score", "match")


def serving_scores(queries, catalog):
    """Row-wise ``cosine_score`` of every query against every catalog row.

    ``cosine_score`` is ``clip((dot + 1) / 2, 0, 1)``. The dot is a matrix
    product so the temporary is (queries, catalog), not (queries, catalog, dim).
    """
    queries = np.atleast_2d(queries).astype(np.float64, copy=False)
    catalog = np.asarray(catalog).astype(np.float64, copy=False)
    return np.clip((queries @ catalog.T + 1.0) / 2.0, 0.0, 1.0)


def topk_vote(catalog_vectors, catalog_answers, catalog_review_ids,
              query_vectors, query_answers, query_review_ids, ks=KS):
    """One row per query and k (fields index, k, score, served, match,
    neighbour_same_review, top1_score). Retrieve once at max(k) and slice.

    Ties in similarity keep the earlier catalog row. Serve an answer whose
    weight equals the maximum; if the top-1 answer is one of them, serve it,
    otherwise the earliest max-weight answer. ``score`` is that answer's
    weight share times the top-1 similarity. ``neighbour_same_review`` is
    about the top-1 row, so it does not change with k.
    """
    catalog_vectors = np.asarray(catalog_vectors)
    query_vectors = np.asarray(query_vectors)
    if not (np.isfinite(catalog_vectors).all() and np.isfinite(query_vectors).all()):
        raise ValueError("non-finite vectors")
    take = min(max(ks), len(catalog_vectors))
    rows = []
    for start in range(0, len(query_vectors), 512):
        sims = serving_scores(query_vectors[start:start + 512], catalog_vectors)
        # mergesort keeps the earlier catalog row when similarities tie.
        order = np.argsort(-sims, axis=1, kind="mergesort")[:, :take]
        for local, neigh in enumerate(order):
            qi = start + local
            top1 = int(neigh[0])
            top1_score = float(sims[local, top1])
            top1_answer = catalog_answers[top1]
            same = int(catalog_review_ids[top1] == query_review_ids[qi])
            for k in ks:
                weights = {}
                total = 0.0
                for j in neigh[:k]:
                    weight = float(sims[local, j])
                    answer = catalog_answers[j]
                    weights[answer] = weights.get(answer, 0.0) + weight
                    total += weight
                best = max(weights.values())
                winners = [a for a, w in weights.items() if w == best]
                served = top1_answer if top1_answer in winners else winners[0]
                share = weights[served] / total if total > 0 else 1.0
                rows.append(dict(
                    index=qi, k=k, score=float(share * top1_score), served=served,
                    match=int(served == query_answers[qi]), neighbour_same_review=same,
                    top1_score=top1_score))
    return rows


def catalog_and_queries(manifest, labels, keys, vectors, split="test", role="test"):
    """``split``-split bases form the catalog; ``role`` variants on those reviews are queries.

    The catalog is every predicate's base, not one predicate at a time, so a
    neighbour may be a different question on the same review.
    """
    if labels["manifest"] != manifest["fingerprint"]:
        raise ValueError("labels do not belong to this manifest")
    index = {tuple(key[:3]): i for i, key in enumerate(keys)}
    ids = sorted(r["id"] for r in manifest["rows"] if r["split"] == split)
    cat_i, cat_answers, cat_reviews = [], [], []
    query_i, query_answers, query_reviews, query_meta = [], [], [], []
    for name in sorted(labels["tasks"]):
        task = labels["tasks"][name]
        base = next(q["text"] for q in task["queries"] if q["role"] == "base")
        variants = [q["text"] for q in task["queries"] if q["role"] == role]
        for rid in ids:
            answers = task["answers"][rid]
            for question, into in [(base, "cat")] + [(v, "query") for v in variants]:
                slot = index.get((name, rid, question))
                if slot is None:
                    raise ValueError(
                        f"missing {into} vector for {name} {rid} {question!r}; run the "
                        f"evaluation with JOINT_SAVE_TEST_VECTORS=1 (=all for --reuse) on a fresh run dir first")
                if into == "cat":
                    cat_i.append(slot)
                    cat_answers.append(answers[question])
                    cat_reviews.append(rid)
                else:
                    query_i.append(slot)
                    query_answers.append(answers[question])
                    query_reviews.append(rid)
                    query_meta.append(dict(predicate=name, tuple_id=rid, question=question))
    return ((vectors[cat_i].astype(np.float16), cat_answers, cat_reviews),
            (vectors[query_i], query_answers, query_reviews, query_meta))


def load_vectors(directory):
    keys = read_json(directory / "metadata.json")["keys"]
    with np.load(directory / "embeddings.npz") as saved:
        vectors = np.array(saved["vectors"])
    sidecar = directory / "test_variants.npz"
    if sidecar.is_file():
        with np.load(sidecar) as extra:
            keys = keys + [list(k) for k in extra["keys"]]
            vectors = np.concatenate([vectors, extra["vectors"].astype(vectors.dtype)])
    return keys, vectors


def score_encoder(manifest, labels, tag, directory, split="test", role="test", loaded=None):
    keys, vectors = loaded or load_vectors(directory)
    catalog, queries = catalog_and_queries(manifest, labels, keys, vectors, split, role)
    voted = topk_vote(*catalog, *queries[:3], KS)
    return [dict(queries[3][r.pop("index")], encoder=tag, **r) for r in voted]


def reuse_rows(manifest, labels, directory, tag, risk=.05):
    """SemCache's per_query protocol on the vote score, one row per k.

    Threshold per predicate: ``evaluation.fit_threshold`` on the pooled mlp-split fit variants.
    Margin: ``evaluation.choose_margin`` on validation. Both reused from evaluation.py;
    raw = score >= threshold, guarded = score >= threshold + margin, scored on test.
    """
    from per_tuple_threshold.joint.evaluation import choose_margin, fit_threshold, metrics
    loaded = load_vectors(directory)
    by_split = {split: score_encoder(manifest, labels, tag, directory, split, role, loaded)
                for split, role in (("mlp", "fit"), ("validation", "validation"), ("test", "test"))}
    out = []
    for k in KS:
        mine = {s: [r for r in rows if r["k"] == k] for s, rows in by_split.items()}
        threshold = {}
        for name in sorted({r["predicate"] for r in mine["mlp"]}):
            fit = [r for r in mine["mlp"] if r["predicate"] == name]
            threshold[name] = fit_threshold([r["score"] for r in fit], [r["match"] for r in fit])[0]
        val, test = mine["validation"], mine["test"]
        margin, _ = choose_margin([r["score"] for r in val], [threshold[r["predicate"]] for r in val],
                                  [r["match"] for r in val], risk)
        scores = np.asarray([r["score"] for r in test])
        cut = np.asarray([threshold[r["predicate"]] for r in test])
        matches, ids = [r["match"] for r in test], [r["tuple_id"] for r in test]
        raw, guarded = (metrics(scores >= cut + m, matches, ids) for m in (0, margin))
        out.append(dict(encoder=tag, k=k, raw_reuse_rate=raw["reuse_rate"],
                        raw_reuse_precision=raw["reuse_precision"],
                        guarded_reuse_rate=guarded["reuse_rate"],
                        guarded_reuse_precision=guarded["reuse_precision"],
                        n=raw["n"], margin=margin if math.isfinite(margin) else "ABSTAIN"))
    return out


def reuse_for_run(run: Path):
    root = artifact_dir(run)
    manifest, labels = read_json(run / "manifest.json"), read_json(root / "labels.json")
    return [r for tag in ENCODERS for r in reuse_rows(manifest, labels, root / "vectors" / tag, tag)]


def decisions_for_run(run: Path):
    root = artifact_dir(run)
    manifest = read_json(run / "manifest.json")
    labels = read_json(root / "labels.json")
    rows = []
    for tag in ENCODERS:
        rows.extend(score_encoder(manifest, labels, tag, root / "vectors" / tag))
    rows.sort(key=lambda r: (r["encoder"], r["predicate"], str(r["tuple_id"]), r["question"], r["k"]))
    return rows


def _write_csv(path: Path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_pseudo_runs(rows, root: Path):
    """One pseudo-run per encoder and k > 1: original cell = k=1, ft cell = k decisions."""
    for encoder in sorted({r["encoder"] for r in rows}):
        mine = [dict(r, method="per_query") for r in rows if r["encoder"] == encoder]
        base = [r for r in mine if r["k"] == 1]
        for k in sorted({r["k"] for r in mine} - {1}):
            run = Path(root) / f"topk_{encoder}_k{k}" / "evaluation"
            _write_csv(run / "concat_original" / "test_decisions.csv", PSEUDO_COLUMNS, base)
            _write_csv(run / "concat_ft" / "test_decisions.csv", PSEUDO_COLUMNS,
                       [r for r in mine if r["k"] == k])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pseudo-runs", type=Path, default=None)
    parser.add_argument("--reuse", action="store_true",
                        help="write reuse_topk.csv (SemCache threshold + guard; needs JOINT_SAVE_TEST_VECTORS=all vectors)")
    args = parser.parse_args(argv)
    try:
        rows = reuse_for_run(args.run) if args.reuse else decisions_for_run(args.run)
    except (OSError, ValueError, KeyError) as exc:
        print(f"topk_vote: {exc}", file=sys.stderr)
        return 1
    if args.reuse:
        _write_csv(args.out / "reuse_topk.csv", REUSE_COLUMNS, rows)
        print(f"wrote {len(rows)} rows to {args.out}", flush=True)
        return 0
    _write_csv(args.out / "decisions.csv", DECISION_COLUMNS, rows)
    if args.pseudo_runs:
        write_pseudo_runs(rows, args.pseudo_runs)
    for tag in ENCODERS:
        one = [r["neighbour_same_review"] for r in rows if r["encoder"] == tag and r["k"] == 1]
        print(f"{tag}: k=1 neighbour on the same review: {sum(one) / max(len(one), 1):.3f}")
    print(f"wrote {len(rows)} decisions to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

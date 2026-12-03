"""vCache calibration, threshold MLPs, held-out reuse and matched-risk reports."""

from __future__ import annotations

import csv
import hashlib
import math
import os
from pathlib import Path

import numpy as np

from .data import digest, read_json, write_json
from .encoder import JointEncoder
from .storage import artifact_dir


def cosine_score(left, right):
    """Map cosine [-1,1] to [0,1] for the upstream vCache estimator."""
    return np.clip((np.sum(left * right, axis=-1) + 1) / 2, 0, 1)


def fit_threshold(scores, matches):
    from per_tuple_threshold.calibration.threshold import estimate_threshold

    if len(scores) != len(matches) or not np.isfinite(scores).all():
        raise ValueError("Invalid threshold observations")
    if len(set(matches)) < 2:
        return math.inf, "single_class"
    estimate = estimate_threshold(scores, matches)
    if estimate.t_hat is None:
        return math.inf, estimate.reason
    return float(estimate.t_hat), "ok"


def metrics(reuse, match, documents=None, seed=0):
    reuse, match = np.asarray(reuse, bool), np.asarray(match, bool)
    n, k = len(reuse), int(reuse.sum())
    wrong = int((reuse & ~match).sum())
    result = dict(n=n, reuses=k, false_reuses=wrong, reuse_rate=k/n if n else 0,
                  reuse_precision=(k-wrong)/k if k else None,
                  final_answer_agreement=1-wrong/n if n else None,
                  fallback_calls=n-k, error_rate=wrong/n if n else None)
    if documents is not None and n:
        ids = np.asarray(documents)
        unique = np.unique(ids)
        totals = np.asarray([[int((ids == i).sum()), int(reuse[ids == i].sum()),
                              int((reuse[ids == i] & ~match[ids == i]).sum())] for i in unique])
        rng = np.random.default_rng(seed)
        # Cluster bootstrap over tuples, not correlated individual decisions.
        boot = totals[rng.integers(len(unique), size=(300, len(unique)))].sum(axis=1)
        result["reuse_rate_95ci"] = np.quantile(boot[:, 1] / boot[:, 0], [.025, .975]).tolist()
        result["error_rate_95ci"] = np.quantile(boot[:, 2] / boot[:, 0], [.025, .975]).tolist()
    return result


def wilson_lower(correct, n, z=1.96):
    if n == 0:
        return 0.0
    p = correct / n
    return (p + z*z/(2*n) - z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))) / (1+z*z/n)


def paired_policy_comparison(decisions, results, seed=0, replicates=500):
    """Paired tuple-cluster CI, conditional on these held-out query variants.

    Workpoints were selected on validation, never chosen using these test CIs.
    A coverage gain alone is not evidence of superiority at matched precision.
    """
    left, right = decisions["per_query"]["test"], decisions["tuple_mlp"]["test"]
    if not left or len(left) != len(right):
        raise ValueError("Paired comparison needs aligned nonempty test decisions")
    keys = [(r["predicate"],r["tuple_id"],r["question"],r["match"]) for r in left]
    if keys != [(r["predicate"],r["tuple_id"],r["question"],r["match"]) for r in right]:
        raise ValueError("Policies were not evaluated on identical test requests")
    ids = list(dict.fromkeys(r["tuple_id"] for r in left))
    index = {v:i for i,v in enumerate(ids)}
    groups = np.asarray([index[r["tuple_id"]] for r in left])
    matches = np.asarray([r["match"] for r in left],bool)
    comparison = {}
    for workpoint in ("raw", "guarded"):
        reuse = []
        for name, rows in (("per_query",left),("tuple_mlp",right)):
            margin = results[name]["margin"] if workpoint == "guarded" else 0
            margin = math.inf if margin == "ABSTAIN" else margin
            reuse.append(np.asarray([r["score"] >= r["threshold"]+margin for r in rows]))
        base, tuple_policy = reuse
        totals = np.zeros((len(ids),5))
        np.add.at(totals,groups,np.stack([np.ones(len(left)),base,tuple_policy,
            base & ~matches,tuple_policy & ~matches],axis=1))
        rng = np.random.default_rng(seed)
        sampled = totals[rng.integers(len(ids),size=(replicates,len(ids)))].sum(axis=1)
        coverage = (sampled[:,2]-sampled[:,1])/sampled[:,0]
        errors = (sampled[:,4]-sampled[:,3])/sampled[:,0]
        comparison[workpoint] = dict(
            reuse_rate_delta=float(tuple_policy.mean()-base.mean()),
            reuse_rate_delta_95ci=np.quantile(coverage,[.025,.975]).tolist(),
            error_rate_delta=float((tuple_policy & ~matches).mean()-(base & ~matches).mean()),
            error_rate_delta_95ci=np.quantile(errors,[.025,.975]).tolist())
    return dict(method="paired_tuple_cluster_bootstrap", replicates=replicates,
        conditional_on_fixed_test_queries=True, direction="tuple_mlp minus per_query",
        caution="Not an automatic superiority claim; compare precision/risk as well as coverage",
        workpoints=comparison)


def choose_margin(scores, thresholds, matches, max_risk=.05, min_reuses=25):
    """Tune ONLY on validation tuples and validation queries; allow abstention.

    Wilson is a descriptive finite-sample guard, NOT a formal vCache guarantee
    under dependent/adaptively selected queries. Test CI is tuple-clustered.
    """
    candidates = []
    for margin in np.r_[np.linspace(0, .5, 51), np.inf]:
        reuse = np.asarray(scores) >= np.asarray(thresholds) + margin
        n = int(reuse.sum())
        correct = int((reuse & np.asarray(matches, bool)).sum())
        lower = wilson_lower(correct, n)
        # No validation support is not evidence that a finite threshold is
        # safe on unseen query variants. Only +inf means genuine abstention.
        if (n == 0 and np.isinf(margin)) or (n >= min_reuses and lower >= 1-max_risk):
            candidates.append((n, -margin, float(margin), lower))
    best = max(candidates, key=lambda c: (c[0], c[1]))
    return best[2], dict(validation_reuses=best[0], wilson_precision_lower=best[3],
                         max_risk=max_risk, formal_guarantee=False)


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_vectors(manifest, labels, run, model_path, mode, device, adapter=None,
                  batch_size=16, max_length=256, encoder=None):
    """Encode base requests for ALL tuples; variants only where roles permit."""
    adapter_hash = None
    if adapter:
        adapter_hash = hashlib.sha256((Path(adapter) / "adapter_model.safetensors").read_bytes()).hexdigest()
    fingerprint = digest([manifest["fingerprint"], digest(labels), str(model_path), mode,
                          adapter_hash, max_length, "base_features_and_scores_v2"])
    directory = artifact_dir(run) / "vectors" / (mode + ("_ft" if adapter else "_original"))
    directory.mkdir(parents=True, exist_ok=True)
    meta_path, vec_path = directory / "metadata.json", directory / "embeddings.npz"
    if meta_path.exists():
        meta = read_json(meta_path)
        if meta["fingerprint"] != fingerprint:
            raise ValueError("Embedding cache changed: remove only this run's vectors or choose a new run")
        saved = np.load(vec_path)
        return meta, saved["vectors"], saved["document_features"]
    # Normally the reworded-question vectors are thrown away once their scores are computed.
    # The top-k vote needs them, so this setting keeps them:
    #   unset -> keep nothing extra (default)
    #   1     -> keep the test reviews' vectors (enough to test the vote with vCache)
    #   all   -> also keep the vectors SemCache uses to pick its thresholds (for topk.vote --reuse)
    save_mode = os.environ.get("JOINT_SAVE_TEST_VECTORS") if mode == "concat" else None
    saved_roles = ({"test": "test"} | ({"mlp": "fit", "validation": "validation"} if save_mode == "all" else {})
                   if save_mode in ("1", "all") else {})
    requests, keys, observations, test_obs = [], [], [], set()
    for name, task in labels["tasks"].items():
        base = next(q["text"] for q in task["queries"] if q["role"] == "base")
        saved_texts = {split: {q["text"] for q in task["queries"] if q["role"] == role}
                       for split, role in saved_roles.items()}
        for row in manifest["rows"]:
            keys.append([name, row["id"], base])
            requests.append((base, row["text"]))
            if row["split"] != "ft":
                for q in task["answers"][row["id"]]:
                    if q != base:
                        if q in saved_texts.get(row["split"], ()):
                            test_obs.add(len(observations))
                        observations.append((name, row["id"], q, row["text"], len(keys)-1))
    owns_encoder = encoder is None
    if owns_encoder:
        encoder = JointEncoder(model_path, mode, device, max_length, adapter)
    elif adapter:
        from peft import PeftModel
        encoder.model[0].auto_model = PeftModel.from_pretrained(encoder.model[0].auto_model, str(adapter))
    encoder.mode = mode
    encoder.model.eval()
    import torch
    def component_vectors(texts, query):
        unique = list(dict.fromkeys(texts))
        chunks = []
        for start in range(0, len(unique), batch_size):
            with torch.no_grad():
                chunks.append(encoder._forward(unique[start:start+batch_size], query=query).cpu().numpy())
        return dict(zip(unique, np.concatenate(chunks)))

    document_features = np.empty((0, 0), dtype=np.float32)
    if mode in ("query", "sum"):
        # Factorised inference is exact for sum: encode EACH query and EACH
        # document only once, then add. No Q*D transformer passes are needed.
        qvecs = component_vectors([r[0] for r in requests] + [o[2] for o in observations], True)
        dvecs = component_vectors([r["text"] for r in manifest["rows"]], False)
        if mode == "query":
            document_features = np.stack([dvecs[r["text"]] for r in manifest["rows"]])
        def combined(q, d):
            if mode == "query":
                return qvecs[q]
            v = qvecs[q] + dvecs[d]
            return v / max(float(np.linalg.norm(v)), 1e-12)
        values = np.stack([combined(q, d) for q, d in requests])
        scores = [float(cosine_score(values[o[4]], combined(o[2], o[3]))) for o in observations]
    else:
        chunks = []
        for start in range(0, len(requests), 512):
            block = requests[start:start+512]
            chunks.append(encoder.encode([b[0] for b in block], [b[1] for b in block], batch_size))
            print(f"{mode} base encoded {min(start+512,len(requests))}/{len(requests)}", flush=True)
        values = np.concatenate(chunks)
        scores, test_keys, test_vectors = [], [], []
        for start in range(0, len(observations), 512):
            block = observations[start:start+512]
            variants = encoder.encode([o[2] for o in block], [o[3] for o in block], batch_size)
            for i, o in enumerate(block):
                if start + i in test_obs:
                    test_keys.append([o[0], o[1], o[2]])
                    test_vectors.append(variants[i])
            scores.extend(cosine_score(values[[o[4] for o in block]], variants).tolist())
            print(f"{mode} variants scored {min(start+512,len(observations))}/{len(observations)}", flush=True)
    if not np.isfinite(values).all() or not np.isfinite(scores).all():
        raise RuntimeError("Non-finite inference representations or similarities")
    if not owns_encoder and adapter:
        encoder.model[0].auto_model = encoder.model[0].auto_model.unload()
    if owns_encoder:
        encoder.close()
    # Only base request embeddings are needed by the MLP. Store scalar variant
    # scores instead of hundreds of thousands of redundant 2560-d vectors.
    meta = dict(fingerprint=fingerprint, keys=keys, mode=mode, adapter_sha256=adapter_hash,
                observations=[[o[0], o[1], o[2], score] for o, score in zip(observations, scores)])
    if saved_roles:
        # Sidecar for the top-k vote: variant request vectors of the roles in saved_roles.
        width = values.shape[1]
        np.savez(directory / "test_variants.npz", keys=np.array(test_keys, dtype=str).reshape(-1, 3),
                 vectors=np.asarray(test_vectors, dtype=np.float16).reshape(-1, width))
    np.savez_compressed(vec_path, vectors=values, document_features=document_features)
    write_json(meta_path, meta)
    return meta, values, document_features


def evaluate(manifest, labels, run, model_path, mode, device, adapter=None,
             batch_size=16, max_length=256, mlp_epochs=200, risk=.05, encoder=None, convergence=False):
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from per_tuple_threshold.prediction.model import ThresholdPredictor, TrainingConfig

    torch.set_num_threads(4)
    if labels["manifest"] != manifest["fingerprint"]:
        raise ValueError("Labels do not belong to this manifest")
    if adapter:
        training_record = read_json(Path(adapter) / "training.json")
        settings = training_record["settings"]
        if convergence and not training_record.get("converged"):
            raise ValueError("Coverage-v6 evaluation requires a completed validation plateau")
        if (settings["manifest"] != manifest["fingerprint"] or settings["base"] != str(model_path)
                or settings["mode"] != mode or settings["max_length"] != max_length):
            raise ValueError("Adapter and evaluation encoder settings differ")
    tag = mode + ("_ft" if adapter else "_original")
    out = run / "evaluation" / tag
    out.mkdir(parents=True, exist_ok=True)
    artifacts = artifact_dir(run) / "evaluation" / tag
    artifacts.mkdir(parents=True, exist_ok=True)
    meta, array, document_features = build_vectors(manifest, labels, run, model_path, mode, device,
                                                  adapter, batch_size, max_length, encoder)
    vectors = {tuple(key): i for i, key in enumerate(meta["keys"])}
    cached_scores = {tuple(o[:3]): o[3] for o in meta.get("observations", [])}
    rows = manifest["rows"]
    split_ids = {side: {r["id"] for r in rows if r["split"] == side}
                 for side in ("ft", "mlp", "validation", "test")}
    if sum(map(len, split_ids.values())) != len(set.union(*split_ids.values())):
        raise ValueError("Tuple leakage between splits")
    write_json(run / "calibration_audit.json", dict(
        per_query_tuple_ids=sorted(split_ids["mlp"]), tuple_mlp_tuple_ids=sorted(split_ids["mlp"]),
        counts={s:len(v) for s,v in split_ids.items()},
        per_query_uses_test=False, tuple_mlp_uses_test=False,
        note="MLP validity gate inspects all calibration tuples; threshold regression uses valid targets only"))
    decisions = {method: {s: [] for s in ("validation", "test")} for method in ("per_query", "tuple_mlp")}
    all_predictions, task_report = [], {}
    for name, task in labels["tasks"].items():
        base = next(q["text"] for q in task["queries"] if q["role"] == "base")
        fits = [q["text"] for q in task["queries"] if q["role"] == "fit"]
        if convergence and len(fits) < 50:
            raise ValueError("Need at least 50 FIT queries for every tuple threshold")
        fit_categories = {}
        for q in task["queries"]:
            if q["role"] == "fit":
                fit_categories.setdefault(q.get("category", q.get("family", "unknown")), []).append(q["text"])
        if labels.get("variant_protocol", "").startswith("data_grounded_six_category"):
            from per_tuple_threshold.calibration.query_generation import CATEGORIES
            if set(fit_categories) != set(CATEGORIES):
                raise ValueError("Six-category vCache calibration must contain fit queries from all six categories")
        mlp_rows = [r for r in rows if r["split"] == "mlp"]
        def vec(row, question=base):
            return array[vectors[(name, row["id"], question)]]
        def observation(row, question):
            key = (name, row["id"], question)
            score = cached_scores[key] if key in cached_scores else float(cosine_score(vec(row), vec(row, question)))
            match = int(task["answers"][row["id"]][base] == task["answers"][row["id"]][question])
            return score, match
        pooled_s, pooled_y, thresholds, reasons = [], [], [], []
        for row in mlp_rows:
            values = [observation(row, q) for q in fits]
            scores, matches = [v[0] for v in values], [v[1] for v in values]
            threshold, reason = fit_threshold(scores, matches)
            thresholds.append(threshold)
            reasons.append(reason)
            pooled_s.extend(scores)
            pooled_y.extend(matches)
        per_query, query_reason = fit_threshold(pooled_s, pooled_y)
        # The predictor consumes precisely the request representation being
        # evaluated. In query mode this is constant across tuples for one
        # predicate; that limitation is intentional and must be reported.
        features = np.stack([vec(r) for r in rows]).astype(np.float32)
        index = {r["id"]: i for i, r in enumerate(rows)}
        train_x = features[[index[r["id"]] for r in mlp_rows]]
        threshold_y = np.asarray(thresholds)
        valid = np.isfinite(threshold_y)
        # Explicit validity gate: failed vCache fits are NOT threshold 0 or 1.
        scaler = StandardScaler().fit(train_x)
        if valid.all() or not valid.any():
            predicted_valid = np.full(len(rows), bool(valid.all()))
        else:
            gate = LogisticRegression(C=.1, max_iter=500, random_state=manifest["config"]["seed"])
            gate.fit(scaler.transform(train_x), valid.astype(int))
            predicted_valid = gate.predict_proba(scaler.transform(features))[:, 1] >= .5
        predictions = np.full(len(rows), math.inf)
        if valid.sum() >= 6:
            predictor = ThresholdPredictor(features.shape[1], TrainingConfig(epochs=mlp_epochs,
                seed=manifest["config"]["seed"], early_stopping=convergence))
            try:
                predictor.fit(train_x[valid], threshold_y[valid].astype(np.float32))
            finally:
                if convergence:
                    write_json(out / f"{name}_mlp_training.json", predictor.metadata.get("convergence", {}))
            raw = predictor.predict(features)
            predictions[predicted_valid] = raw[predicted_valid]
            predictor.save(artifacts / f"{name}_mlp.pt", dict(mode=mode,
                feature="base_request_embedding",
                train_split="mlp", manifest=manifest["fingerprint"], encoding_fingerprint=meta["fingerprint"]))
        # Save gate/scaler as simple arrays, no unsafe pickle dependency.
        np.savez(artifacts / f"{name}_gate.npz", mean=scaler.mean_, scale=scaler.scale_,
                 constant=np.array(int(valid.all()) if valid.all() or not valid.any() else -1),
                 coef=gate.coef_ if not(valid.all() or not valid.any()) else np.empty((0,)),
                 intercept=gate.intercept_ if not(valid.all() or not valid.any()) else np.empty((0,)))
        for i, row in enumerate(rows):
            all_predictions.append(dict(predicate=name, tuple_id=row["id"], split=row["split"],
                threshold=float(predictions[i]) if np.isfinite(predictions[i]) else "ABSTAIN",
                gate_accept=bool(predicted_valid[i])))
        task_report[name] = dict(calibration_rows=len(mlp_rows), valid_thresholds=int(valid.sum()),
            fit_variants_per_tuple=len(fits),
            mlp_convergence=predictor.metadata.get("convergence") if valid.sum() >= 6 and convergence else None,
            threshold_fit_categories={category: len(qs) for category, qs in fit_categories.items()},
            vcache_reasons={s: reasons.count(s) for s in set(reasons)},
            per_query_threshold=per_query if math.isfinite(per_query) else None,
            per_query_reason=query_reason)
        for side in ("validation", "test"):
            queries = [q["text"] for q in task["queries"] if q["role"] == side]
            for row in rows:
                if row["split"] != side:
                    continue
                for question in queries:
                    score, match = observation(row, question)
                    common = dict(predicate=name, tuple_id=row["id"], question=question, score=score, match=match)
                    decisions["per_query"][side].append(dict(common, threshold=per_query))
                    decisions["tuple_mlp"][side].append(dict(common, threshold=predictions[index[row["id"]]]))
    results = {}
    decision_audit = []
    for method, subsets in decisions.items():
        val, test = subsets["validation"], subsets["test"]
        margin, guard = choose_margin([r["score"] for r in val], [r["threshold"] for r in val],
                                     [r["match"] for r in val], risk)
        scores = np.asarray([r["score"] for r in test])
        thresholds = np.asarray([r["threshold"] for r in test])
        matches = [r["match"] for r in test]
        ids = [r["tuple_id"] for r in test]
        reused, guarded = scores >= thresholds, scores >= thresholds + margin
        results[method] = dict(raw=metrics(reused, matches, ids),
                              guarded=metrics(guarded, matches, ids),
                              margin=margin if math.isfinite(margin) else "ABSTAIN", guard=guard)
        for row, reuse, safe in zip(test, reused, guarded):
            decision_audit.append({**row, "method": method,
                "threshold": float(row["threshold"]) if math.isfinite(row["threshold"]) else "ABSTAIN",
                "reused": bool(reuse), "guarded_reused": bool(safe)})
    _write_csv(artifacts / "all_tuple_thresholds.csv", all_predictions)
    _write_csv(artifacts / "test_decisions.csv", decision_audit)
    report = dict(tag=tag, mode=mode, finetuned=bool(adapter), fingerprint=meta["fingerprint"],
        tasks=task_report, methods=results, test_protocol="unseen_tuples_AND_unseen_queries",
        vcache="upstream_estimator_point_threshold_not_full_online_policy",
        artifacts_dir=str(artifacts),
        supervision="binary_equal_answers_per_endpoint_pair",
        guard_protocol="wilson_supported_or_infinite_abstention_v2")
    report["variant_protocol"] = labels.get("variant_protocol", "legacy_frozen")
    report["paired_policy_comparison"] = paired_policy_comparison(decisions, results, manifest["config"]["seed"])
    write_json(out / "report.json", report)
    print(tag, json_summary(results), flush=True)
    return report


def json_summary(results):
    return {name: dict(reuse=round(r["raw"]["reuse_rate"], 4), precision=r["raw"]["reuse_precision"],
                       guarded_reuse=round(r["guarded"]["reuse_rate"], 4)) for name, r in results.items()}

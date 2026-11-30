#!/usr/bin/env python
"""Portable 20-base query--tuple embedding experiment.

The default Movie input is the complete sf_2000 Reviews.csv. One LLM
generation request per category is followed by at most two repair requests.
Candidate YES sets are measured on FT-only probe tuples before selection.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from per_tuple_threshold.calibration.query_generation import CATEGORIES
from per_tuple_threshold.joint.data import digest, load_rows, read_json, split_rows, write_json
from per_tuple_threshold.joint.llm import ReferenceClient, label_rows
from per_tuple_threshold.joint.storage import artifact_dir, configure
from per_tuple_threshold.joint.variant_design import category_prompt, parse_candidates
from per_tuple_threshold.joint.variants import _probe_rows, label_experiment

ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parents[1]
QUERY_SETS = REPOSITORY / "queries"
TARGETS = {
    category: 9 if index < 2 else 8
    for index, category in enumerate(CATEGORIES)
}


def prepare(
    dataset: str,
    seed: int,
    run: Path,
    query_file: Path,
    source: Path,
    model: str,
    provider: str,
    fallback_model: str | None,
    limit: int,
    stage: str,
):
    path = run / "manifest.json"
    if path.exists():
        old = read_json(path)
        if (
            old["config"]["dataset"] != dataset
            or old["config"]["source"] != str(source)
            or old["config"]["base_queries"] != str(query_file)
            or old["config"]["seed"] != seed
            or old["config"]["limit"] != limit
            or old["source_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest()
            or old["config"].get("base_queries_sha256")
            != hashlib.sha256(query_file.read_bytes()).hexdigest()
        ):
            raise ValueError("Existing run has different data or split settings")
        if stage in ("prepare", "variants", "labels", "all") and (
            old["config"]["llm_model"] != model
            or old["config"]["llm_provider"] != provider
            or old["config"].get("safety_fallback_model") != fallback_model
        ):
            raise ValueError("Existing run uses another reference LLM; choose a new --run")
        return old, run
    if not source.is_file() or not query_file.is_file():
        raise FileNotFoundError("Input CSV or base query CSV is missing")
    with query_file.open(newline="", encoding="utf-8") as stream:
        query_rows = list(csv.DictReader(stream))
    bases = {row["query_id"].strip(): row["query_text"].strip() for row in query_rows}
    if (
        not bases
        or len(bases) != len(query_rows)
        or any(not key or not value for key, value in bases.items())
        or len(set(bases.values())) != len(bases)
    ):
        raise ValueError("Base queries must be nonempty and distinct")
    if dataset == "movie":
        raw, source_rows = load_rows("movie", source, limit, seed)
        raw = [dict(r, id=f"movie:{i}") for i, r in enumerate(raw)]
    else:
        with source.open(newline="", encoding="utf-8") as stream:
            frame = list(csv.DictReader(stream))
        if not frame or not {"text", "label"}.issubset(frame[0]):
            raise ValueError("20NG CSV needs text and label columns")
        source_rows = len(frame)
        if limit and limit < source_rows:
            indices = np.random.default_rng(seed).choice(source_rows, limit, replace=False)
            frame = [frame[int(index)] for index in indices]
        raw = [dict(id=f"20ng:{i}", text=r["text"], stratum=r["label"])
               for i, r in enumerate(frame) if r["text"].strip()]
    # Assign duplicate texts to the same split, then retain all source rows.
    unique = split_rows(raw, (.2, .3, .1, .4), seed)
    by_text = {r["text"]: r["split"] for r in unique}
    rows = [dict(r, split=by_text[" ".join(r["text"].split())]) for r in raw]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate tuple IDs")
    config = dict(dataset=dataset, source=str(source), seed=seed, limit=limit,
                  llm_model=model, llm_provider=provider, fractions=[.2,.3,.1,.4],
                  safety_fallback_model=fallback_model,
                  base_queries=str(query_file),
                  base_queries_sha256=hashlib.sha256(query_file.read_bytes()).hexdigest(),
                  variant_protocol="fast50_probe_v1")
    manifest = dict(config=config, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    source_rows=source_rows, sampled_rows=len(raw), unique_rows=len(rows),
                    unique_texts=len(unique), bases=bases,
                    counts={s:sum(r["split"] == s for r in rows)
                            for s in ("ft","mlp","validation","test")}, rows=rows)
    manifest["fingerprint"] = digest(manifest)
    write_json(path,manifest)
    return manifest, run


def generate(manifest, run, client, workers: int, max_attempts: int = 3):
    path = run / "variants.json"
    if path.exists():
        result = read_json(path)
        if result["manifest"] != manifest["fingerprint"]:
            raise ValueError("Stale variants.json")
        return result
    rows = _probe_rows(manifest, size=32)
    tasks = {}
    for name, base in manifest["bases"].items():
        chosen_all, global_texts, category_audits = [], {base.casefold()}, {}
        for category in CATEGORIES:
            target = TARGETS[category]
            audit_path = run / f"fast50_{name}_{category}.json"
            if audit_path.exists():
                audit = read_json(audit_path)
                if audit["manifest"] != manifest["fingerprint"]:
                    raise ValueError(f"Stale {audit_path}")
                selected = audit["selected"]
            else:
                seen = set(global_texts)
                prompt = category_prompt(base,category,rows[:8],soft=True)
                candidates = []
                rejected = []
                for attempt in range(max_attempts):
                    request = prompt
                    if attempt:
                        request += ("\nReturn additional distinct candidates "
                                    "that avoid these texts: " + str([c["text"] for c in candidates]))
                        if category == "opposite":
                            request += "\nEvery opposite candidate's relation MUST be complement or contrary."
                    response = client.complete(request,4096)
                    try:
                        start, end = response.find("["), response.rfind("]")
                        if start < 0 or end < start:
                            raise ValueError("Missing candidate JSON array")
                        raw_candidates = json.loads(response[start:end+1])
                        if not isinstance(raw_candidates,list):
                            raise ValueError("Candidates must be a JSON array")
                        for item in raw_candidates:
                            try:
                                candidates.extend(parse_candidates(json.dumps([item]),category,seen))
                            except (ValueError,TypeError) as exc:
                                rejected.append(dict(reason=str(exc),candidate=item))
                    except (ValueError,TypeError) as exc:
                        rejected.append(dict(reason=str(exc),response_excerpt=response[:300]))
                    if len(candidates) >= target:
                        break
                if len(candidates) < target:
                    raise ValueError(f"{name}/{category}: only {len(candidates)} usable candidates; see prompt cache")
                # Measure only FT probe tuples. This is one candidate-generation
                # round, not an iterative generate/label/repair search.
                answers = label_rows(client, rows, [base] + [c["text"] for c in candidates], workers)
                matrix = np.asarray([answers[r["id"]] for r in rows], dtype=int)
                profiles = matrix[:, 1:]
                base_profile = matrix[:, 0]
                remaining = list(range(len(candidates)))
                selected = []
                axes, levels = set(), set()
                while len(selected) < target:
                    def score(index):
                        c = candidates[index]
                        y = profiles[:, index]
                        distances = [np.mean(y != profiles[:, item["column"]]) for item in selected]
                        agreement = float(np.mean(y == base_profile))
                        category_fit = (1 - agreement if category in {"opposite", "should_not_reuse"}
                                        else agreement if category == "should_reuse"
                                        else min(float(y.mean()), 1 - float(y.mean())))
                        return (all(distance > 0 for distance in distances),
                                0 < y.mean() < 1,
                                min(distances) if distances else 1.0,
                                category_fit, c["axis"] not in axes,
                                (c["axis"], c["level"]) not in levels,
                                c["text"])
                    index = max(remaining, key=score)
                    remaining.remove(index)
                    c = candidates[index]
                    selected.append(dict(c, column=index,
                        profile=digest(profiles[:, index].tolist()),
                        yes_rate=float(profiles[:, index].mean()),
                        agreement_with_base=float(np.mean(profiles[:, index] == base_profile))))
                    axes.add(c["axis"])
                    levels.add((c["axis"],c["level"]))
                write_json(audit_path,dict(manifest=manifest["fingerprint"],base=name,
                    category=category,probe_ids=[r["id"] for r in rows],
                    candidate_count=len(candidates), selected=selected,
                    rejected_candidates=rejected,
                    selection_basis="measured_FT_probe_yes_set_diversity"))
            # Two validation and two test queries in every category. Remaining
            # variants fit thresholds; no validation/test query enters FT.
            for i,c in enumerate(selected):
                role = "fit" if i < target-4 else ("validation" if i < target-2 else "test")
                chosen_all.append(dict(c,role=role))
                global_texts.add(c["text"].casefold())
            category_audits[category] = dict(count=len(selected),
                distinct_profiles=len({c["profile"] for c in selected})
                    if all("profile" in c for c in selected) else None)
            print(f"{name}/{category}: {len(selected)} selected",flush=True)
        if len(chosen_all) != 50 or any({c["category"] for c in chosen_all if c["role"]==role}!=set(CATEGORIES)
                                       for role in ("fit","validation","test")):
            raise ValueError("Bad 50-variant role/category coverage")
        tasks[name] = dict(base=base, variants=chosen_all,
            distinct_profiles=None, mixed_variants=None,
            category_quality=category_audits)
    write_json(path,dict(manifest=manifest["fingerprint"],tasks=tasks,
        protocol="data_grounded_six_category_fast50_probe_v1",selection_split="ft_only",
        probe_rows=[r["id"] for r in rows],quality_policy="one_round_measured_probe_yes_set_selection"))
    return read_json(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","variants","labels","train","evaluate","all"))
    p.add_argument("--dataset",choices=("movie","20ng"),default="movie")
    p.add_argument("--input-csv",type=Path)
    p.add_argument("--base-queries",type=Path)
    p.add_argument("--run",type=Path)
    p.add_argument("--artifact-root",type=Path)
    p.add_argument("--limit",type=int,default=0,help="0 uses the complete input CSV")
    p.add_argument("--llm-model",default="gemini-2.5-flash-lite")
    p.add_argument("--llm-provider",choices=("anthropic","openai"),default="anthropic")
    p.add_argument("--safety-fallback-model",default=None,
                   help="Optional second model for gateway content blocks; all uses are audited")
    from .encoder import DEFAULT_EMBEDDING_MODEL
    p.add_argument("--embedding-model",type=Path,default=Path(DEFAULT_EMBEDDING_MODEL))
    p.add_argument("--workers",type=int,default=16)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--modes",nargs="+",choices=("query","concat","sum"),
                   default=["concat"])
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--steps",type=int,default=600)
    p.add_argument("--train-batch-size",type=int,default=256,help="Number of randomly shuffled anchor endpoints per optimizer step")
    p.add_argument("--micro-batch-size",type=int,default=16)
    p.add_argument("--learning-rate",type=float,default=.0005)
    p.add_argument("--momentum",type=float,default=.9)
    p.add_argument("--weight-decay",type=float,default=.01)
    p.add_argument("--temperature",type=float,default=.07)
    p.add_argument("--mine-pool",type=int,default=1024)
    p.add_argument("--mine-every",type=int,default=100)
    p.add_argument("--hard-anchors",type=int,default=16)
    p.add_argument("--hard-top-k",type=int,default=3)
    p.add_argument("--eval-every",type=int,default=100)
    p.add_argument("--mlp-epochs",type=int,default=400)
    p.add_argument("--max-generation-attempts",type=int,default=3)
    p.add_argument("--encode-batch-size",type=int,default=24)
    args=p.parse_args()
    args.run=(args.run or Path('/data1/wangyiyan/SemCache/result')/("movie_modernbert_supcon" if args.dataset=="movie" else "20ng_modernbert_supcon")).resolve()
    args.input_csv=(args.input_csv or (REPOSITORY/"files/movie/data/sf_2000/Reviews.csv"
                    if args.dataset=="movie" else REPOSITORY/"data/20ng.csv")).resolve()
    args.base_queries=(args.base_queries or QUERY_SETS/(
        "movie/base_queries.csv" if args.dataset=="movie" else "20ng/base_queries.csv")).resolve()
    args.artifact_root=(args.artifact_root or Path('/data1/wangyiyan/SemCache/result/artifacts')).resolve()
    if args.limit<0 or args.max_generation_attempts<1:
        raise ValueError("Invalid limit or generation attempt budget")
    args.run.mkdir(parents=True,exist_ok=True)
    configure(args.run,args.artifact_root)
    manifest,run=prepare(args.dataset,args.seed,args.run,args.base_queries,
                         args.input_csv,args.llm_model,args.llm_provider,
                         args.safety_fallback_model,args.limit,args.stage)
    print(dict(stage=args.stage,run=str(run),rows=len(manifest["rows"]),counts=manifest["counts"]),flush=True)
    if args.stage=="prepare": return
    if args.stage in ("variants","labels","all"):
        if args.safety_fallback_model:
            os.environ["JOINT_SAFETY_FALLBACK_MODEL"] = args.safety_fallback_model
        client=ReferenceClient(run,manifest["config"]["llm_model"],
                               manifest["config"]["llm_provider"],
                               allow_fallback=bool(args.safety_fallback_model))
        variants=generate(manifest,run,client,args.workers,args.max_generation_attempts)
        if args.stage in ("labels","all"):
            label_experiment(manifest,variants,run,client,args.workers)
        if args.stage=="variants": return
        if args.stage=="labels": return
    from per_tuple_threshold.joint.__main__ import main as joint_main
    common=["--run",str(run),"--artifact-root",str(args.artifact_root),
        "--dataset",args.dataset,"--device",args.device,
        "--embedding-model",str(args.embedding_model),
        "--steps",str(args.steps),"--train-batch-size",str(args.train_batch_size),
        "--micro-batch-size",str(args.micro_batch_size),"--learning-rate",str(args.learning_rate),
        "--momentum",str(args.momentum),"--weight-decay",str(args.weight_decay),
        "--temperature",str(args.temperature),"--mine-pool",str(args.mine_pool),
        "--mine-every",str(args.mine_every),"--hard-anchors",str(args.hard_anchors),
        "--hard-top-k",str(args.hard_top_k),"--eval-every",str(args.eval_every),
        "--encode-batch-size",str(args.encode_batch_size),
        "--mlp-epochs",str(args.mlp_epochs)]
    if args.stage in ("train","evaluate","all"):
        for mode in args.modes:
            if args.stage in ("train","all"):
                joint_main(["train",*common,"--modes",mode])
            if args.stage in ("evaluate","all"):
                record_path = artifact_dir(run) / "adapters" / mode / "training.json"
                if not record_path.is_file():
                    raise FileNotFoundError(f"Train {mode} before evaluation: {record_path}")
                profile = read_json(record_path)["settings"].get("profile")
                if profile != "negative_only_supcon_v1":
                    raise ValueError(f"{mode} adapter uses another supervision objective")
                joint_main(["evaluate",*common,"--modes",mode])


if __name__=="__main__": main()

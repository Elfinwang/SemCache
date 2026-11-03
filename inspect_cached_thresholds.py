"""Compute exact vCache thresholds wherever all fit labels are already cached.

No LLM calls. This is an explicitly partial export while labeling continues.
"""

import argparse
import csv
import json
from dataclasses import asdict

from run_movie_portable import load_estimator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    from pathlib import Path

    parser.add_argument("run_dir", type=Path)
    run = parser.parse_args().run_dir
    load_estimator()
    from per_tuple_threshold.calibration.calibrator import (
        calibrate_tuple,
        label_key,
        with_base_query,
    )
    from per_tuple_threshold.data import load_populations, load_reviews
    from per_tuple_threshold.llm.labeler import CachedLabeler, build_prompt
    from per_tuple_threshold.predicates import select_predicates
    from per_tuple_threshold.schema import QueryVariant

    config = json.loads((run / "run_config.json").read_text())
    selected = json.loads((run / "selected_variants.json").read_text())
    populations = load_populations(load_reviews(Path(config["reviews_csv"])))
    cache = CachedLabeler(
        config["llm_provider"], config["llm_model"], run / "llm_cache.json"
    )
    rows = []
    for predicate in select_predicates(config.get("predicate_ids")):
        variants = [
            QueryVariant(**v) for v in selected[predicate.id] if v["role"] == "fit"
        ]
        queries = with_base_query(predicate, variants)
        for item in populations[predicate.population]:
            answers = {}
            for query in queries:
                prompt = build_prompt(predicate.kind, query.text, item.context)
                value = cache.cache.get(cache.cache_key(prompt, predicate.kind))
                if value is not None:
                    answers[label_key(predicate, item.tuple_id, query.text)] = value
            row = dict(
                predicate=predicate.id,
                tuple_id=item.tuple_id,
                available_fit_labels=len(answers),
                required_fit_labels=len(queries),
            )
            if len(answers) == len(queries):
                record = calibrate_tuple(predicate, item, queries, answers)
                row.update(status="computed", **asdict(record.threshold))
            else:
                row.update(
                    status="pending_labels",
                    t_hat=None,
                    gamma=None,
                    var_t=None,
                    reason="missing fit labels",
                )
            rows.append(row)
    (run / "tuple_thresholds_partial.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )
    with (run / "tuple_thresholds_partial.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    complete = [r for r in rows if r["status"] == "computed"]
    print(
        "Computed:",
        len(complete),
        "/",
        len(rows),
        "(includes unfittable single-class cases)",
    )
    print(json.dumps(complete[:8], indent=2))


if __name__ == "__main__":
    main()

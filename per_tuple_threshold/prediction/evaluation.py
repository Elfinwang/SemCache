"""Comparable static rules and original verified-policy replay."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from ..calibration.threshold import estimate_threshold
from ..integrations.vcache import load_estimator
from ..schema import Observation, TupleCalibration
from .dataset import Task


@dataclass(frozen=True)
class Decision:
    predicate: str
    tuple_id: str
    threshold: float | None
    observation: Observation


def allowed_observations(
    record: TupleCalibration, excluded: set[str]
) -> list[Observation]:
    return [o for o in record.fit_observations() if o.question not in excluded]


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    reused = [r for r in rows if r["reused"]]
    false = sum(not r["match"] for r in reused)
    rejects = sum(not r["reused"] and not r["match"] for r in rows)
    return dict(
        decisions=n,
        reuses=len(reused),
        false_reuses=false,
        correct_reuses=len(reused) - false,
        correct_rejects=rejects,
        precision=(len(reused) - false) / len(reused) if reused else None,
        reuse_rate=len(reused) / n if n else None,
        final_answer_agreement=1 - false / n if n else None,
        decision_accuracy=(len(reused) - false + rejects) / n if n else None,
        reference_calls=n - len(reused),
    )


def evaluate(
    tasks: dict[str, Task],
    examples: list[Decision],
    prediction: np.ndarray,
    margin: float,
    excluded: set[str],
) -> tuple[dict, list[dict], list[dict]]:
    """All methods use the same target query–tuple decisions and fit pool."""
    uniform, thresholds = [], {}
    for name, task in tasks.items():
        observations = [
            o for r in task.calibration for o in allowed_observations(r, excluded)
        ]
        estimate = estimate_threshold(
            [o.similarity for o in observations], [int(o.match) for o in observations]
        )
        thresholds[name] = estimate.t_hat
        uniform.append(
            dict(
                predicate=name,
                threshold=estimate.t_hat,
                fit_observations=len(observations),
            )
        )
    decisions = defaultdict(list)
    for row, predicted in zip(examples, prediction):
        for method, threshold in dict(
            global_=thresholds[row.predicate],
            oracle=row.threshold,
            predict=float(predicted),
            predict_margin=float(np.clip(predicted + margin, 0, 1)),
        ).items():
            reused = threshold is not None and row.observation.similarity >= threshold
            item = dict(reused=reused, match=row.observation.match)
            key = "global" if method == "global_" else method
            decisions[("all", key)].append(item)
            decisions[(row.observation.category, key)].append(item)
    replay = []
    algorithm_type = load_estimator()._Algorithm
    state = random.getstate()
    random.seed(0)
    try:
        for name, task in tasks.items():
            algorithm = algorithm_type(delta=0.01)
            meta = SimpleNamespace(
                observations=[(0.0, 0), (1.0, 1)],
                gamma=None,
                t_hat=None,
                var_t=None,
                t_prime=None,
            )
            for record in task.calibration:
                for obs in allowed_observations(record, excluded):
                    algorithm.add_observation_to_metadata(
                        obs.similarity, bool(obs.match), meta
                    )
            by_tuple = [
                {o.question: o for o in r.eval_observations()} for r in task.targets
            ]
            for variant in task.result.variants:
                if variant.role != "eval":
                    continue
                for record, obs_map in zip(task.targets, by_tuple):
                    obs = obs_map[variant.text]
                    action = algorithm.select_action(obs.similarity, meta)
                    reused = action.name == "EXPLOIT"
                    before = len(meta.observations)
                    row = dict(
                        predicate=name,
                        tuple_id=record.tuple_id,
                        query=variant.text,
                        category=variant.category,
                        reused=reused,
                        match=bool(obs.match),
                        point_threshold=meta.t_hat,
                        confidence_threshold=meta.t_prime,
                        observations_before=before,
                    )
                    if not reused:
                        algorithm.add_observation_to_metadata(
                            obs.similarity, bool(obs.match), meta
                        )
                    row["observations_after"] = len(meta.observations)
                    assert row["observations_after"] == before + int(not reused)
                    replay.append(row)
    finally:
        random.setstate(state)
    for row in replay:
        decisions[("all", "vcache_replay")].append(row)
        decisions[(row["category"], "vcache_replay")].append(row)
    aggregate = {}
    for (category, method), rows in decisions.items():
        aggregate.setdefault(category, {})[method] = summarize(rows)
    return aggregate, uniform, replay

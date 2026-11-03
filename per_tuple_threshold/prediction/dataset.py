"""Common fixed-target tuple split, with global underlying-review isolation."""

import json
from dataclasses import dataclass
from pathlib import Path

from ..pipeline.io import load_calibration
from ..schema import PredicateCalibration, TupleCalibration
from .splitting import review_ids, split_tuples


@dataclass
class Task:
    result: PredicateCalibration
    calibration: list[TupleCalibration]
    targets: list[TupleCalibration]


def load_tasks(run: Path) -> tuple[dict[str, Task], dict]:
    """Keep target objects fixed, purge all underlying-review overlaps."""
    tasks = {}
    for name in json.loads((run / "selected_variants.json").read_text()):
        result = load_calibration(run / "calibration" / f"{name}.json")
        calibration, targets = split_tuples(result.records, 2 / 3, 0)
        tasks[name] = Task(result, calibration, targets)
    held_reviews = set().union(
        *(review_ids(r.tuple_id) for t in tasks.values() for r in t.targets)
    )
    removed, duplicates = [], 0
    for name, task in tasks.items():
        kept = {}
        for record in task.calibration:
            if review_ids(record.tuple_id) & held_reviews:
                removed.append({"predicate": name, "tuple_id": record.tuple_id})
            else:
                duplicates += int(record.tuple_id in kept)
                kept[record.tuple_id] = record
        task.calibration = list(kept.values())
    return tasks, dict(
        removed_calibration_records=removed,
        duplicate_calibration_records_removed=duplicates,
        underlying_review_overlap=[],
    )

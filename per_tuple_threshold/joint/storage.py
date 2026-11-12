"""Keep reports local and route large experiment artifacts to a separate disk."""

from __future__ import annotations

import argparse
import shutil
import sqlite3
from pathlib import Path

from .data import read_json, write_json

DEFAULT_ARTIFACT_ROOT = Path(__file__).resolve().parents[2] / "outputs" / "artifacts"


def artifact_dir(run: Path) -> Path:
    index = Path(run) / "storage.json"
    return Path(read_json(index)["artifacts_dir"]) if index.exists() else Path(run)


def configure(run: Path, root: Path):
    """Only write the small local pointer; artifact directories are made on use."""
    index = run / "storage.json"
    target = root.resolve() / run.name
    if index.exists() and artifact_dir(run) != target:
        raise ValueError("Artifact location changed; explicitly migrate before switching disks")
    write_json(index, dict(artifacts_dir=str(target), reports_dir=str(run.resolve())))
    return target


def migrate(run: Path, root=DEFAULT_ARTIFACT_ROOT):
    """Move only this experiment's large outputs. Writers MUST be stopped first."""
    run = run.resolve()
    if not (run / "manifest.json").exists():
        raise ValueError(f"Not a joint experiment: {run}")
    target = root.resolve() / run.name
    target.mkdir(parents=True, exist_ok=True)
    assets = ["reference.sqlite", "reference.sqlite-journal", "reference.sqlite-wal",
              "reference.sqlite-shm", "labels.json", "adapters", "vectors"]
    for name in assets:
        source, dest = run / name, target / name
        if source.exists():
            if dest.exists():
                raise FileExistsError(f"Refusing to overwrite artifact: {dest}")
            shutil.move(str(source), str(dest))
    # Evaluation reports remain in the source tree; models and decision tables
    # are routed to the external disk individually.
    for source in (run / "evaluation").glob("*/*"):
        if source.suffix in (".pt", ".npz", ".csv"):
            dest = target / "evaluation" / source.parent.name / source.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                raise FileExistsError(dest)
            shutil.move(str(source), str(dest))
    if (target / "reference.sqlite").exists():
        with sqlite3.connect(target / "reference.sqlite") as db:
            status = db.execute("PRAGMA quick_check").fetchone()[0]
            if status != "ok":
                raise RuntimeError(f"Migrated reference cache check failed: {status}")
    configure(run, root)
    print(f"Reports: {run}\nLarge artifacts: {target}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    for directory in args.runs:
        migrate(directory, args.root)

"""Reproducible JevEmbed-4B movie run; credentials come only from the environment."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label-cache", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run = args.output.resolve()
    run.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("EMBEDDING_DEVICE", "mps")
    env.setdefault("EMBEDDING_BATCH_SIZE", "1")
    env.setdefault("EMBEDDING_MAX_LENGTH", "1024")
    env.setdefault("EMBEDDING_DTYPE", "bfloat16")
    env.setdefault("EMBEDDING_ATTN_IMPLEMENTATION", "eager")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    metadata = dict(
        started_at=datetime.now().astimezone().isoformat(),
        python=sys.version,
        workers=args.workers,
        device=env["EMBEDDING_DEVICE"],
        batch_size=env["EMBEDDING_BATCH_SIZE"],
        attention=env["EMBEDDING_ATTN_IMPLEMENTATION"],
        max_length=env["EMBEDDING_MAX_LENGTH"],
        dtype=env["EMBEDDING_DTYPE"],
        query_prompt="model saved query prompt; README cosine method",
        api_base_url=env.get("ANTHROPIC_BASE_URL"),
        packages={
            p: importlib.metadata.version(p)
            for p in [
                "torch",
                "sentence-transformers",
                "transformers",
                "numpy",
                "scikit-learn",
                "statsmodels",
                "anthropic",
                "pandas",
            ]
        },
    )
    (run / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")

    def stage(name, arguments):
        with (run / (name + ".log")).open("a") as log:
            result = subprocess.run(
                [sys.executable, "-u", "run_movie_portable.py", *arguments],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if result.returncode:
            raise SystemExit(
                f"{name} failed ({result.returncode}); see {run / (name + '.log')}"
            )
        print(name, "completed", flush=True)

    arguments = [
        "calibrate",
        "--sembench-root",
        str(ROOT.parent / "SemBench"),
        "--embedding-model",
        str(ROOT.parent / "models/JevEmbed-Qwen3-Embedding-4B"),
        "--llm-provider",
        "anthropic",
        "--llm-model",
        "claude-sonnet-4-5-20250929",
        "--output",
        str(run),
        "--workers",
        str(args.workers),
    ]
    if args.label_cache is not None:
        arguments.extend(["--label-cache", str(args.label_cache.resolve())])
    if (run / "generated_pools.json").exists():
        arguments.extend(["--pools", str(run / "generated_pools.json")])
    stage("calibrate", arguments)
    stage("predict_per_query", ["predict-per-query", "--run-dir", str(run)])
    print("Both experiment stages completed:", run, flush=True)


if __name__ == "__main__":
    main()

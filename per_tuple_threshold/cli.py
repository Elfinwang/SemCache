"""Command-line interface.

python -m per_tuple_threshold calibrate [options]
python -m per_tuple_threshold predict --run-dir DIR [options]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from per_tuple_threshold import config
from per_tuple_threshold.embedding import configure_offline_mode
from per_tuple_threshold.pipeline import io
from per_tuple_threshold.predicates import PREDICATES
from per_tuple_threshold.prediction.model import TrainingConfig


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--predicates",
        nargs="+",
        default=None,
        metavar="ID",
        help="Predicate ids to run (default: all). Choices: "
        + ", ".join(p.id for p in PREDICATES),
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m per_tuple_threshold",
        description="Per-tuple similarity thresholds for vCache-style semantic caching.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    calibrate = commands.add_parser(
        "calibrate",
        help="Generate q' with the LLM, label tuples, and fit t(d) with vCache's estimator.",
    )
    calibrate.add_argument(
        "--sembench-root",
        type=Path,
        default=config.default_sembench_root(),
        help=f"SemBench checkout (env {config.SEMBENCH_ROOT_ENV}; default: %(default)s).",
    )
    calibrate.add_argument(
        "--embedding-model",
        default=config.default_embedding_model(),
        help=f"HF model id or local directory (env {config.EMBEDDING_MODEL_ENV}; default: %(default)s).",
    )
    calibrate.add_argument(
        "--llm-provider",
        choices=sorted(config.DEFAULT_LLM_MODELS),
        default=None,
        help=(
            f"LLM provider for generation and labeling (env {config.LLM_PROVIDER_ENV}; "
            "default: inferred from --llm-model, else anthropic)."
        ),
    )
    calibrate.add_argument(
        "--llm-model",
        default=None,
        help=(
            f"Model name (env {config.LLM_MODEL_ENV}; default per provider: "
            + ", ".join(
                f"{name}={model}" for name, model in config.DEFAULT_LLM_MODELS.items()
            )
            + ")."
        ),
    )
    calibrate.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Run directory (default: {config.RESULTS_DIR}/run_<timestamp>).",
    )
    calibrate.add_argument(
        "--pools",
        type=Path,
        default=None,
        help="Reuse a saved generated_pools.json instead of calling the LLM to generate q'.",
    )
    calibrate.add_argument(
        "--label-cache",
        type=Path,
        default=None,
        help="Seed this run's LLM label cache from an existing llm_cache.json.",
    )
    calibrate.add_argument(
        "--workers", type=int, default=8, help="Parallel LLM requests."
    )
    _add_common(calibrate)

    per_query = commands.add_parser(
        "predict-per-query",
        aliases=["predict"],
        help="Train one tuple-embedding-only MLP per fixed base query.",
    )
    per_query.add_argument("--run-dir", type=Path, required=True)
    per_query.add_argument("--hidden-dim", type=int, default=32)
    per_query.add_argument("--epochs", type=int, default=400)
    per_query.add_argument("--learning-rate", type=float, default=0.001)
    per_query.add_argument("--weight-decay", type=float, default=0.01)
    per_query.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command in {"predict-per-query", "predict"}:
        from per_tuple_threshold.pipeline.per_query import main as run_per_query

        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
        )
        run_per_query(
            args.run_dir,
            TrainingConfig(
                hidden_dim=args.hidden_dim,
                epochs=args.epochs,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                seed=args.seed,
            ),
        )
        return
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    predicate_ids = tuple(args.predicates) if args.predicates else None

    embedding_model = args.embedding_model
    if embedding_model is None:
        embedding_model = io.read_json(args.run_dir / io.RUN_CONFIG)["embedding_model"]
    configure_offline_mode(embedding_model)

    if args.command == "calibrate":
        from per_tuple_threshold.pipeline.calibrate import (
            CalibrationConfig,
            run_calibration,
        )

        llm_provider, llm_model = config.resolve_llm(args.llm_model, args.llm_provider)
        run_dir = run_calibration(
            CalibrationConfig(
                output_dir=args.output or io.timestamped_dir(config.RESULTS_DIR, "run"),
                sembench_root=args.sembench_root,
                embedding_model=embedding_model,
                llm_provider=llm_provider,
                llm_model=llm_model,
                predicate_ids=predicate_ids,
                pools_path=args.pools,
                label_cache_path=args.label_cache,
                workers=args.workers,
            )
        )
    logging.getLogger(__name__).info("Results written to %s", run_dir)

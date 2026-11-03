"""Expanded per-query, tuple-embedding-only experiment; safe to resume by stage."""

import logging
from argparse import ArgumentParser
from pathlib import Path

from per_tuple_threshold.pipeline.documents import embed_documents
from per_tuple_threshold.pipeline.expanded_movie import label, prepare


def main():
    parser = ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--source", type=Path)
    parser.add_argument("--sembench-root", type=Path, default=root.parent / "SemBench")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=["prepare", "labels", "embed", "train", "all"],
        default="all",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit-batches", type=int)
    parser.add_argument("--general-tuples", type=int, default=128)
    parser.add_argument("--taken-tuples", type=int, default=96)
    parser.add_argument("--pair-tuples", type=int, default=64)
    parser.add_argument("--score-tuples", type=int, default=128)
    args = parser.parse_args()
    if args.stage in {"prepare", "all"} and args.source is None:
        parser.error("--source is required for prepare and all stages")
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(run / f"{args.stage}.log"),
        ],
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.stage in ["prepare", "all"]:
        prepare(
            args.source.resolve(),
            run,
            args.sembench_root,
            general_size=args.general_tuples,
            taken_size=args.taken_tuples,
            pair_size=args.pair_tuples,
            score_size=args.score_tuples,
        )
    if args.stage in ["labels", "all"]:
        if not label(run, args.workers, args.batch_size, args.limit_batches):
            print(
                "Partial reference labels saved; rerun labels without --limit-batches to complete.",
                flush=True,
            )
            return
    if args.stage in ["embed", "all"]:
        embed_documents(run)
    if args.stage in ["train", "all"]:
        from per_tuple_threshold.pipeline.per_query import main as train

        train(run)


if __name__ == "__main__":
    main()

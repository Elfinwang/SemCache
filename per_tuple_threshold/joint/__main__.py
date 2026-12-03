from __future__ import annotations

import argparse
from pathlib import Path

from .data import prepare, read_json, write_json
from .encoder import DEFAULT_EMBEDDING_MODEL
from .storage import artifact_dir, configure, DEFAULT_ARTIFACT_ROOT

ROOT = Path(__file__).resolve().parents[2]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["train", "evaluate"],
                   help="Internal training/evaluation stages; use joint.experiment for the complete workflow")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT,
                   help="Large outputs live under ROOT/run_name; reports remain in --run")
    p.add_argument("--dataset", choices=["movie", "agnews", "20ng"], default="movie")
    p.add_argument("--source", type=Path)
    p.add_argument("--limit", type=int, default=0, help="0: full source; >0: explicitly labelled pilot")
    p.add_argument("--fractions", type=float, nargs=4, default=[.1, .2, .1, .6],
                   metavar=("FT", "MLP", "VALIDATION", "TEST"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--llm-model", default="gemini-2.5-flash-lite")
    p.add_argument("--llm-provider", choices=["anthropic", "openai"], default="anthropic",
                   help="API protocol; model need not match provider through a compatible gateway")
    p.add_argument("--embedding-model", type=Path, default=Path(DEFAULT_EMBEDDING_MODEL),
                   help="Local Sentence Transformer model directory")
    p.add_argument("--modes", nargs="+", choices=["query", "concat", "sum"], default=["concat"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--train-batch-size", type=int, default=256)
    p.add_argument("--micro-batch-size", type=int, default=16)
    p.add_argument("--encode-batch-size", type=int, default=16)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=.0005)
    p.add_argument("--momentum", type=float, default=.9)
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--temperature", type=float, default=.07)
    p.add_argument("--mine-pool", type=int, default=1024)
    p.add_argument("--mine-every", type=int, default=1,
                   help="Legacy option; candidate embeddings are recomputed every step")
    p.add_argument("--hard-anchors", type=int, default=16,
                   help="Legacy option; hard-negative mining now covers every anchor")
    p.add_argument("--hard-top-k", type=int, default=3)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--mlp-epochs", type=int, default=200)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--risk", type=float, default=.05)
    p.add_argument("--original-only", action="store_true")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    configure(run, args.artifact_root)
    if args.stage in ("train", "evaluate", "all"):
        import importlib.metadata
        import platform
        versions = {}
        for package in ("numpy", "pandas", "torch", "sentence-transformers", "peft", "scikit-learn", "statsmodels"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = "NOT INSTALLED"
        write_json(run / "environment.json", dict(python=platform.python_version(), packages=versions))
    if args.stage in ("prepare", "all"):
        source = args.source or (ROOT / "files/movie/data/sf_2000/Reviews.csv"
                    if args.dataset == "movie" else ROOT / "data/20ng.csv")
        config = dict(dataset=args.dataset, source=str(source.resolve()), limit=args.limit,
                      fractions=args.fractions, seed=args.seed, llm_model=args.llm_model,
                      llm_provider=args.llm_provider)
        manifest = prepare(config, run)
        print(dict(unique=manifest["unique_rows"], counts=manifest["counts"]), flush=True)
    else:
        manifest = read_json(run / "manifest.json")
    if args.stage in ("variants", "labels", "all"):
        raise ValueError("Use per_tuple_threshold.joint.experiment for bounded variant generation and labeling")
    if args.stage in ("train", "evaluate", "all"):
        from .encoder import JointEncoder
        from .training import finetune_supcon
        from .evaluation import evaluate
        labels = read_json(artifact_dir(run) / "labels.json")
        for mode in args.modes:
            adapter = artifact_dir(run) / "adapters" / mode
            if args.stage in ("train", "all") and not args.original_only:
                finetune_supcon(manifest, labels, run, args.embedding_model, mode, args.device,
                    steps=args.steps, batch_size=args.train_batch_size, micro=args.micro_batch_size,
                    learning_rate=args.learning_rate, seed=manifest["config"]["seed"],
                    max_length=args.max_length, encoder=None, temperature=args.temperature,
                    momentum=args.momentum, weight_decay=args.weight_decay,
                    mine_pool=args.mine_pool, mine_every=args.mine_every, hard_anchors=args.hard_anchors,
                    hard_top_k=args.hard_top_k, eval_every=args.eval_every)
            if args.stage in ("evaluate", "all"):
                evaluate(manifest, labels, run, args.embedding_model, mode, args.device,
                    None, args.encode_batch_size, args.max_length, args.mlp_epochs, args.risk, None,
                    convergence=False)
                if not args.original_only:
                    if not (adapter / "training.json").exists():
                        raise ValueError(f"Missing trained adapter: {adapter}")
                    evaluate(manifest, labels, run, args.embedding_model, mode, args.device,
                        adapter, args.encode_batch_size, args.max_length, args.mlp_epochs, args.risk, None,
                        convergence=False)


if __name__ == "__main__":
    main()

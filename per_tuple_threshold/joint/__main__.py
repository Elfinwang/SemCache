"""Staged CLI; every expensive stage is resumable and independently runnable."""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import prepare, read_json, write_json
from .storage import artifact_dir, configure, DEFAULT_ARTIFACT_ROOT

ROOT = Path(__file__).resolve().parents[2]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["train", "evaluate", "report"],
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
    p.add_argument("--embedding-model", type=Path,
                   help="Local JevEmbed 4B or 0.6B directory; required for training and evaluation")
    p.add_argument("--modes", nargs="+", choices=["query", "concat", "sum"], default=["query", "concat", "sum"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--train-batch-size", type=int, default=4)
    p.add_argument("--encode-batch-size", type=int, default=16)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=8e-5)
    p.add_argument("--mlp-epochs", type=int, default=200)
    p.add_argument("--training-profile", choices=["legacy", "coverage-v6", "base-local", "conditional-v1"], default="legacy")
    p.add_argument("--max-ft-epochs", type=int, default=8)
    p.add_argument("--ft-patience", type=int, default=2)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--risk", type=float, default=.05)
    p.add_argument("--original-only", action="store_true")
    p.add_argument("--no-report", action="store_true",
                   help="Parallel mode workers defer the aggregate report to their coordinator")
    return p


def report(run):
    manifest = read_json(run / "manifest.json")
    paths = sorted((run / "evaluation").glob("*/report.json"))
    reports = [read_json(p) for p in paths]
    lines = ["# Query–tuple JevEmbed experiment", "",
             f"Dataset: {manifest['config']['dataset']}; source rows={manifest['source_rows']}; "
             f"unique sampled texts={manifest['unique_rows']}; pilot={bool(manifest['config']['limit'])}.", "",
             f"Tuple splits: {manifest['counts']}. Test: unseen tuple AND unseen variant.", "",
             "| Encoder | Policy | Reuse | Precision | Final agreement | Guarded reuse | Guarded precision |",
             "|---|---|---:|---:|---:|---:|---:|"]
    def f(value):
        return "N/A" if value is None else f"{value:.4f}"
    for r in reports:
        for method, v in r["methods"].items():
            a, b = v["raw"], v["guarded"]
            lines.append(f"| {r['tag']} | {method} | {f(a['reuse_rate'])} | {f(a['reuse_precision'])} | "
                         f"{f(a['final_answer_agreement'])} | {f(b['reuse_rate'])} | {f(b['reuse_precision'])} |")
    lines += ["", "Precision is answer agreement with the selected reference LLM, not human semantic correctness.",
              "Fallback invokes that same reference, so final agreement includes fallback answers.",
              "No advantage is assumed: inspect both coverage and errors at comparable validation-selected risk.",
              "Wilson guards are diagnostics, not an online vCache statistical guarantee.",
              "Detailed reports include tuple-cluster bootstrap intervals, fit failures and all decisions."]
    lines += ["", f"Large artifacts: {artifact_dir(run)}; reports remain in this directory."]
    if (artifact_dir(run) / "labels.json").exists():
        labels = read_json(artifact_dir(run) / 'labels.json')
        lines += ["", f"Reference usage: {labels['usage']}",
                  f"Label protocol: {labels.get('labeling_protocol', 'single_tuple_v1')}"]
    (run / "REPORT.md").write_text("\n".join(lines) + "\n")
    write_json(run / "summary.json", dict(manifest=manifest["fingerprint"], reports=reports))
    print("\n".join(lines), flush=True)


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
        from .encoder import finetune, JointEncoder
        from .evaluation import evaluate
        labels = read_json(artifact_dir(run) / "labels.json")
        encoder = JointEncoder(args.embedding_model, args.modes[0], args.device, args.max_length)
        for mode in args.modes:
            adapter = artifact_dir(run) / "adapters" / mode
            if args.stage in ("train", "all") and not args.original_only:
                if args.training_profile == "conditional-v1":
                    from .training import finetune_conditional
                    finetune_conditional(manifest,labels,run,args.embedding_model,mode,args.device,
                        args.steps,args.train_batch_size,args.learning_rate,manifest["config"]["seed"],
                        args.max_length,encoder)
                elif args.training_profile in ("coverage-v6", "base-local"):
                    from .training import finetune_coverage
                    finetune_coverage(manifest, labels, run, args.embedding_model, mode, args.device,
                        args.train_batch_size, args.learning_rate, manifest["config"]["seed"],
                        args.max_length, encoder, args.max_ft_epochs, args.ft_patience,
                        base_local=args.training_profile == "base-local")
                else:
                    finetune(manifest, labels, run, args.embedding_model, mode, args.device,
                             args.steps, args.train_batch_size, args.learning_rate,
                             manifest["config"]["seed"], args.max_length, encoder)
            if args.stage in ("evaluate", "all"):
                evaluate(manifest, labels, run, args.embedding_model, mode, args.device,
                    None, args.encode_batch_size, args.max_length, args.mlp_epochs, args.risk, encoder,
                    convergence=args.training_profile == "coverage-v6")
                if not args.original_only:
                    if not (adapter / "training.json").exists():
                        raise ValueError(f"Missing trained adapter: {adapter}")
                    evaluate(manifest, labels, run, args.embedding_model, mode, args.device,
                        adapter, args.encode_batch_size, args.max_length, args.mlp_epochs, args.risk, encoder,
                        convergence=args.training_profile == "coverage-v6")
        encoder.close()
    if args.stage in ("report", "evaluate", "all") and not args.no_report:
        report(run)


if __name__ == "__main__":
    main()

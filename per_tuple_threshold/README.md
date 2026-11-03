# Query-Specific Per-Tuple Thresholds

For each fixed base query `q`, this package trains an independent model
`g_q(e(d)) -> t_q(d)` to predict a reuse threshold for every tuple `d`.
The base query selects the model; its numerical input is only the tuple
embedding. Identical query text and answer type across tasks use the same model.

A cached answer `LLM(q, d)` is reused for an arriving query `q'` when
`cosine(e(q), e(q')) >= t_q(d)`. Otherwise, the reference LLM answers `q'`.
Threshold prediction does not compute or initialize cached answers.

## Method

1. Generate query variants in six categories: opposite, paraphrase, intensity,
   should_reuse, should_not_reuse, and unrelated. Retain minimal polarity flips
   and negations, including exact positive/negative replacements.
2. Reserve held-out queries for evaluation. The first two opposite queries are
   held out; all remaining opposite queries are fitted. Other categories use
   controlled cosine targets, with ties resolved deterministically.
3. Assign every remaining candidate to fitting. Each cleaned candidate belongs
   to exactly one of fit or eval.
4. For each sampled tuple, label the base and variant queries. Fit observations
   compare variant answers with the cached base answer. The original vCache
   logistic estimator produces the reference tuple threshold. Undefined
   thresholds remain unavailable and are excluded from neural training.
5. Train a separate MLP per base query using raw document embeddings. Predict
   thresholds for every tuple in that query's inference population.

The standard full pool reserves 14 held-out queries: four paraphrases and two
of each other category. Initial fit selections use the following targets before
held-out selection; all remaining candidates are subsequently added to fit.

| Category | Initial fit selection | Held-out selection |
| --- | --- | --- |
| opposite | All after the first two | First two, independent of cosine |
| paraphrase | 0.93, 0.89, 0.85, 0.81, 0.77, 0.73, 0.69, 0.65 | 0.91, 0.83, 0.75, 0.67 |
| intensity | 0.78, 0.66, 0.54 | 0.78, 0.54 |
| should_reuse | 0.84, 0.72 | 0.84, 0.72 |
| should_not_reuse | 0.58, 0.44, 0.32 | 0.58, 0.32 |
| unrelated | Four lowest similarities | Next two lowest similarities |

Selections use distinct query texts. Counts depend on the cleaned pool size.
The generator never sees the similarity targets.

## Model and data isolation

Each model uses `embedding_dimension -> 32 ReLU -> 1 sigmoid`, with training-only
standardization. Defaults are MSE loss, Adam, 400 epochs, learning rate 0.001,
weight decay 0.01, and seed 0. The embedding encoder remains frozen.

Training and target tuples are separated globally by underlying review.
Pair tuples and their constituent reviews cannot cross the split. Expanded
samples additionally remove training records containing text identical to a
target review. Repeated query/tuple examples are deduplicated, their available
fit observations are pooled, and held-out query texts are excluded across tasks
using the same model.

Each query-specific model estimates its own margin with up to five grouped OOF
folds. Each fold refits preprocessing and model weights using its training
partition only. The margin is
`clip(Q90(reference_threshold - OOF_prediction), 0, 0.2)`.
The adjusted threshold is `clip(prediction + margin, 0, 1)`.

## Layout

```text
per_tuple_threshold/
  calibration/             Query generation, fit/eval selection, vCache estimator
  data/                    Movie review loading and deterministic sampling
  integrations/vcache.py   Numerical estimator loading without serving backends
  llm/                     Reference clients, cached labels and batch labeling
  pipeline/
    calibrate.py           Reference calibration and query-vector artifacts
    documents.py           Resumable document encoding and inference populations
    expanded_movie.py      Expanded-sample preparation and reference labels
    per_query.py           Query-specific training, inference and evaluation
  prediction/
    dataset.py             Task loading and global review isolation
    splitting.py           Tuple splits and connected review groups
    model.py               Standardized MLP and checkpoint serialization
    evaluation.py          Static baselines and verified-policy replay
    embedding_only/        Query-specific model and grouped training
  serving.py               Threshold-based reuse decisions
```

## Setup

Run commands from the `SemCache` repository root with Python 3.10–3.12.
Install `per_tuple_threshold/requirements.txt` in a virtual environment. The
numerical estimator loader does not require optional CUDA/vLLM serving backends.
Provide a SemBench checkout containing the movie `Reviews.csv` and an embedding
model compatible with Sentence Transformers.

```bash
python -m pip install -r per_tuple_threshold/requirements.txt
export ANTHROPIC_API_KEY='<your-key>'
# Optional: ANTHROPIC_BASE_URL, LLM_REQUEST_TIMEOUT (seconds; default 60).
```

OpenAI-compatible providers are also supported through `--llm-provider openai`,
`OPENAI_API_KEY`, and optional `OPENAI_BASE_URL`. Query encoding uses the model's
saved query prompt when available; document encoding uses no query prompt.

Embedding runtime overrides are `EMBEDDING_DEVICE`, `EMBEDDING_DTYPE`,
`EMBEDDING_BATCH_SIZE`, `EMBEDDING_MAX_LENGTH`, and
`EMBEDDING_ATTN_IMPLEMENTATION`. For local MPS runs, batch size 1 and eager
attention can avoid non-finite batched embeddings. Model/runtime fingerprints
are recorded; cached document vectors must match the recorded encoder and tuple
texts. Changing the encoder requires recalibrating similarities and thresholds.

## Run

Calibrate the frozen movie sample, then train query-specific models:

```bash
python -m per_tuple_threshold calibrate \
  --sembench-root /path/to/SemBench \
  --embedding-model /path/to/embedding-model \
  --llm-provider anthropic \
  --llm-model claude-sonnet-4-5-20250929 \
  --output experiments/per_tuple_threshold/results/movie

python -m per_tuple_threshold predict \
  --run-dir experiments/per_tuple_threshold/results/movie
```

`predict-per-query` is an alias for the same prediction workflow. Missing
document vectors are encoded automatically. General queries cover all reviews
in the recorded source CSV; specialized queries cover their movie populations.
Pair queries cover the sampled pairs. No variant labels are required for
inference-only tuples.

`calibrate --pools <generated_pools.json>` reuses a generated candidate pool;
`--label-cache <llm_cache.json>` seeds labels from an existing run. Use a new run
directory when changing the protocol or split so previous results remain intact.

For the local JevEmbed-4B configuration with sibling SemBench/model directories:

```bash
python run_movie_experiment.py --output experiments/per_tuple_threshold/results/movie
```

Expand the tuple sample using a calibrated source run:

```bash
python run_embedding_only_movie.py \
  --source experiments/per_tuple_threshold/results/movie \
  --run-dir experiments/per_tuple_threshold/results/movie_expanded \
  --stage all
```

Stages are `prepare`, `labels`, `embed`, and `train`. Defaults request
128 general reviews, 96 Taken 3 reviews, 128 Ant-Man score reviews, and 64
disjoint review pairs. These populations can overlap and are not independent
sample counts. Expanded runs use batch-question reference labeling with
successful answers journaled after each batch. This protocol can produce
different labels from single-question requests; comparisons should identify the
protocol used. Document vectors are saved in blocks for resumption.

## Artifacts

| Path relative to the run directory | Contents |
| --- | --- |
| `run_config.json`, `generated_pools.json`, `selected_variants.json` | Configuration, candidates and fit/eval roles |
| `query_vectors.npz`, `query_vectors.meta.json` | Query vectors and encoder fingerprint |
| `query_similarities.csv`, `similarity_summary.json` | Candidate similarities and category summaries |
| `calibration/<predicate>.json`, `tuple_thresholds.csv` | Reference observations, thresholds and failure reasons |
| `document_embeddings.npz`, `document_embeddings.meta.json` | Tuple vectors and cache provenance |
| `per_query_prediction/checkpoints/<model_id>.pt` | Query-specific weights, preprocessing and margin |
| `per_query_prediction/all_tuple_thresholds.csv` | Unique query/tuple predictions with fit, target or inference-only roles |
| `per_query_prediction/oof_predictions.csv` | Grouped out-of-fold predictions |
| `per_query_prediction/metrics.json`, `regression_metrics.json` | Cache-decision and threshold-regression metrics |
| `per_query_prediction/split_audit.json`, `models.json` | Split audit and model routing |
| `ACTIVE_PREDICTION.json` | Query IDs and checkpoint locations |

Expanded runs also save the frozen sample manifest, reference-answer journal and
label statistics. Outputs remain local under the ignored experiment results
directory. Credentials are read from environment variables.

## Evaluation and limitations

Cache evaluation reports reuse rate, correctness among reuses, final answer
agreement, false reuses, decision accuracy and simulated reference fallbacks.
Regression metrics score unique query/tuple pairs with defined reference
thresholds. Unlabeled inference-only rows have no measured answer quality.

Baselines include pooled calibration thresholds, directly calibrated tuple
thresholds, and original verified-policy replay. Replay uses warm-started pooled
per-task state and a fixed base candidate; it is not a full retrieval or
independent-entry cold-start benchmark. These baselines do not train a shared
neural predictor.

Logistic thresholds are fitted match-probability crossings, not certified safe
boundaries. OOF margins provide no formal correctness guarantee. Small sample
sizes, undefined-label selection, LLM errors and high-similarity opposite queries
remain limitations. Threshold prediction does not eliminate the cost of initial
base answers, calibration or fallback calls.

## Tests

```bash
python run_movie_portable.py test
```

Tests use synthetic inputs and mocked reference clients; they require neither
model downloads nor LLM requests.

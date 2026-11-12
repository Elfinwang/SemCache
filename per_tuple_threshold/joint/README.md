# Query–tuple embedding fine-tuning and per-tuple thresholds

This directory contains the research pipeline for comparing a shared
per-query reuse threshold with a threshold predicted for each `(base query,
document)` request. The public entry point is
`python -m per_tuple_threshold.joint.experiment`.
The [method specification](METHOD.md) gives the exact training losses,
threshold policies, and leakage boundaries.
The [query catalog](../../queries/README.md) contains the 20 base queries
and 50 saved variants per base for each dataset.

## What is implemented

For a base predicate `b`, a variant `q`, and a document `d`, the system
compares the reference LLM's answers to `(b, d)` and `(q, d)`. It uses the
following request representations:

| Mode | Request representation |
| --- | --- |
| `query` | Normalized embedding of `q`; a document-free ablation |
| `concat` | Normalized embedding of `Query: q\nDocument: d` |
| `sum` | Normalized sum of separately normalized query and document embeddings |

All similarity scores use `s = (1 + cosine) / 2`. Original and fine-tuned
JevEmbed are evaluated separately for each mode. A LoRA adapter is saved for
each fine-tuned mode; the downloaded JevEmbed weights are never modified.

### Two selectable embedding objectives

`--supervision conditional-ranking` For each FT document it compares a base request
with one same-answer and one different-answer fit variant. The main loss is
base-conditioned softplus ranking, plus local positive/negative constraints.
For `concat` and `sum`, a weaker auxiliary loss compares different documents
under the same query. See `training.py::finetune_conditional`.

`--supervision endpoint-mse`
For sampled endpoint pairs `x=(q_i,d_m)` and `x'=(q_j,d_n)`, its target is
`y=1[LLM(x)==LLM(x')]` and its loss is `mean((s(x,x')-y)^2)`. It samples
same-document/different-query, same-query/different-document, and pairs where
both differ. It does **not** enumerate the quadratic set of all endpoint pairs.
See `encoder.py::finetune` and `encoder.py::endpoint_pairs`.

The two objectives must use **different run directories**: their adapters,
vector caches, and evaluation reports are separate artifacts.

## Inputs and downloads

1. Clone this SemCache repository. Install Python 3.12, PyTorch with a CUDA
   build suitable for your machine, and the joint experiment dependencies:

   ```bash
   python -m pip install -e . --no-deps
   python -m pip install -r per_tuple_threshold/joint/requirements.txt
   ```

2. Download JevEmbed independently. The upstream code is
   [HITsz-TMG/JevEmbed](https://github.com/HITsz-TMG/JevEmbed). The released
   weights are [JevEmbed-Qwen3-Embedding-4B](https://huggingface.co/HIT-TMG/JevEmbed-Qwen3-Embedding-4B)
   and [JevEmbed-Qwen3-Embedding-0.6B](https://huggingface.co/HIT-TMG/JevEmbed-Qwen3-Embedding-0.6B).
   For example, use `hf download HIT-TMG/JevEmbed-Qwen3-Embedding-4B
   --local-dir /your/local/models/JevEmbed-4B`, then pass that local directory
   as `--embedding-model`. **Do not commit model files or adapters.** The 4B
   and 0.6B models are alternatives; results from one size are not directly
   interchangeable with those from the other.

3. Obtain the Movie `Reviews.csv` from the [SemBench repository](https://github.com/SemBench/SemBench),
   at [`files/movie/data/sf_2000/Reviews.csv`](https://github.com/SemBench/SemBench/blob/main/files/movie/data/sf_2000/Reviews.csv).
   The CSV must have `id`, `reviewId`, `reviewText`, and `scoreSentiment`
   columns. Place it at `files/movie/data/sf_2000/Reviews.csv` inside this
   SemCache checkout, or pass its location with `--input-csv`.
   By default, `--limit 0` selects
   **the entire input CSV**; it does not make a 1000-row pilot. Exact duplicate
   review texts stay in the run but are assigned to the same split.

4. For the optional 20 Newsgroups run, provide a CSV with `text` and `label`
   columns via `--dataset 20ng --input-csv /path/to/20ng.csv`. No SemReuse
   checkout is required. The default base-query CSVs and their previously
   generated variants are organized under `queries/movie/` and `queries/20ng/`.
   Override the base queries with `--base-queries` if desired. The variant
   CSVs are readable snapshots for sharing; the default `variants` stage
   regenerates variants using the current FT documents and chosen LLM.
   These CSVs contain queries, not dataset rows.

5. Set an API key and endpoint for an Anthropic-compatible or OpenAI-compatible
   LLM gateway. Choose both the protocol and model explicitly:

   ```bash
   export ANTHROPIC_AUTH_TOKEN="..."
   export ANTHROPIC_BASE_URL="https://your-gateway.example/v1"
   # Or use OPENAI_API_KEY and OPENAI_BASE_URL with --llm-provider openai.
   ```

   `--llm-model` defaults to `gemini-2.5-flash-lite` but is configurable.
   A second model is used for gateway content blocks **only if**
   `--safety-fallback-model MODEL` is supplied. Its use is audited. Mixing
   label models can change the reference answer distribution; report it.

## Quick start: full Movie sf_2000

Run the stages separately so each expensive stage can resume from exact
prompt caches and frozen manifests. Replace the paths and model name with
your local values. Use the same `--run`, input, base queries, and LLM settings
for every labeling stage.

```bash
COMMON="--dataset movie --input-csv /your/data/sf_2000/Reviews.csv \
  --run outputs/movie_sf2000 --artifact-root outputs/artifacts \
  --llm-provider anthropic --llm-model gemini-2.5-flash-lite"

python -m per_tuple_threshold.joint.experiment prepare  $COMMON
python -m per_tuple_threshold.joint.experiment variants $COMMON
python -m per_tuple_threshold.joint.experiment labels   $COMMON

python -m per_tuple_threshold.joint.experiment train \
  $COMMON --embedding-model /your/local/models/JevEmbed-4B \
  --supervision conditional-ranking --modes query sum concat

python -m per_tuple_threshold.joint.experiment evaluate \
  $COMMON --embedding-model /your/local/models/JevEmbed-4B \
  --supervision conditional-ranking --modes query sum concat
```

The `all` stage runs
every stage sequentially; the staged commands are easier to monitor and
resume. GPU-heavy modes run one after another by default.

For a persistent shell job, redirect stdout and stderr to a local log:

```bash
nohup python -u -m per_tuple_threshold.joint.experiment train \
  $COMMON --embedding-model /your/local/models/JevEmbed-4B \
  --supervision conditional-ranking --modes query sum concat \
  > outputs/movie_train.log 2>&1 < /dev/null &
```

Ensure `outputs/` exists before launching this example. Avoid concurrent
writers to the same `--run` or its SQLite reference cache.

## Variant generation: bounded, data-informed, and auditable

Each base query receives 50 variants across six categories: `paraphrase`,
`opposite`, `intensity`, `should_reuse`, `should_not_reuse`, and `unrelated`.
The role split is **26 fit / 12 validation / 12 test**. Category names are
design hypotheses; they are not labels or guarantees of semantic equivalence.

The portable generator makes **one** candidate-generation request for each
base/category combination. If the JSON is malformed or too few distinct
candidate texts are returned, it makes at most two additional requests by
default (`--max-generation-attempts 3`). After generation, it labels candidates on 32 FT-only
probe documents and greedily favors distinct measured YES sets within each
category. This probe is a selection aid, not proof of behavior on test data.
The generator retains exactly 50 queries if enough structurally valid
candidates exist; it records rejected candidates and measured YES-set
profiles in `fast50_<base>_<category>.json`.


## Calibration, MLP, and evaluation

Rows are partitioned into FT 20%, MLP calibration 30%, validation 10%, and
test 40%, with group-aware handling of duplicate text. Every base has a
separate threshold MLP. On each MLP-calibration document, the 26 fit variants
yield pairs of `(similarity to base, answer agreement with base)`. The
upstream vCache estimator fits a teacher threshold `t(base,d)` from those
observations. The MLP regresses this threshold from the **same mode and
encoder checkpoint** used at inference. A separate classifier predicts
whether the vCache fit is valid; rejection results in `ABSTAIN`.

The per-query baseline pools observations from the **same MLP-calibration
documents** to fit one threshold per base.

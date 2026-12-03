# Full-parameter embedding fine-tuning

This guide describes supervised contrastive fine-tuning of
`clembi/ModernBERT-base-embed` using cached YES/NO answers. Run commands from
the repository root.

## Method

Each input is formatted as `Query: <query>\nDocument: <tuple>`. All model
parameters are trained: inputs with the same answer form positive pairs, and
inputs with different answers form negative pairs. Self-comparisons are
excluded. The contrastive loss uses negatives in its denominator and defaults
to a temperature of `0.07`.

Each step samples up to 256 anchors and refreshes a candidate pool. It tries to
add one hard negative for every anchor, skipping anchors without an eligible
candidate. A negative must have a different answer, query, and tuple. The
selected samples are re-encoded with gradients for the training loss. No
additional class balancing is applied.

## Setup

Install a CUDA-compatible PyTorch build, then install the dependencies and
download the model:

```bash
python -m pip install -e . --no-deps
python -m pip install -r per_tuple_threshold/joint/requirements.txt
python -m pip install huggingface_hub
hf download clembi/ModernBERT-base-embed \
  --local-dir models/ModernBERT-base-embed
```

## Prepare data

Place the labeled files `M01.jsonl` through `M20.jsonl` in
`data/movie_cached/`. Each line must contain `tuple_id`, `source_row`,
`physical_id`, `review`, and an `answers` list. Each answer contains
`query_id`, `query_type`, `category`, `query_text`, and a YES/NO `answer`.
Each predicate must have one base query and 50 variants. The data must be
obtained separately.

```bash
python -m per_tuple_threshold.joint.prepare_cached \
  --input-dir data/movie_cached \
  --output-dir outputs/full_sgd \
  --seed 20261201
```

The target tuple split is 40% training, 20% calibration, 10% validation, and
30% test. The variants are assigned to 26 fit, 12 validation, and 12 test
queries. Duplicate texts remain in the same split; actual counts may vary.
Preparation writes `manifest.json`, `labels.json`, and `audit.json` and does
not overwrite an existing prepared run.

## Train

```bash
nohup python -u -m per_tuple_threshold.joint.full_training \
  --run outputs/full_sgd \
  --model models/ModernBERT-base-embed \
  --device cuda:0 \
  --epochs 6 \
  --batch-size 256 \
  --micro-batch-size 16 \
  --learning-rate 0.005 \
  --temperature 0.07 \
  --save-every 250 \
  > outputs/full_sgd/train.log 2>&1 < /dev/null &

tail -f outputs/full_sgd/train.log
```

Training uses SGD with warmup and cosine decay. Full-model checkpoints,
training metrics, and settings are saved under the run directory. The best
checkpoint is selected by validation cosine gap, with validation loss as a
tie-breaker. Add `--activation-checkpointing` if GPU memory is insufficient.



## Reuse evaluation

The results discussed in the experiments use vCache thresholds fitted from
cached fit-variant answers for each base-query–tuple pair, rather than MLP
predictions. Reuse rate and precision are measured against the cached answers
of held-out variants. 

# Top-k vote

Top-k vote reuses the similarity-weighted majority answer among the k nearest cached requests. At k = 1 this is ordinary top-1 reuse.

It reads a [`joint`](../joint/README.md) run's concat vectors. Set `JOINT_SAVE_TEST_VECTORS`[To what?] when evaluating that run; the switch is off by default.

## How it works

For each test request (a reworded question on a review):

1. **Catalog:** every cached base question on every review in the same split.
2. **Neighbours:** the k catalog entries with the highest similarity \(s = (1 + \cos) / 2\).
3. **Answer:** the similarity-weighted majority of their cached answers.
4. **Score:** the winning side's share of the weight × the top-1 similarity.

## Running it

Save the vectors during `joint` evaluation. Use a fresh run folder; a rerun reuses cached vectors and skips this write. `$COMMON` is the flag set in the [joint quick start](../joint/README.md).

```bash
JOINT_SAVE_TEST_VECTORS=all python -m per_tuple_threshold.joint.experiment evaluate \
  $COMMON --embedding-model /your/models/JevEmbed-4B --modes concat
```

`=1` keeps the test reviews' vectors, enough to run without `--reuse`. `=all` also keeps the fit and validation vectors that `--reuse` needs.

```bash
python -m per_tuple_threshold.topk.vote --run outputs/movie_sf2000 --out outputs/topk \
  [--pseudo-runs outputs/topk/pr] [--reuse]
```

| Output | What it is |
|---|---|
| `decisions.csv` | One row per request, encoder (Original / FT), and k ∈ {1, 3, 5, 10, 20, 50}: score and whether the answer matches the LLM |
| `--pseudo-runs DIR` | Per-k `test_decisions.csv` files (k = 1 vs k = K) for a vCache replay |
| `--reuse` → `reuse_topk.csv` | SemCache per-query threshold plus 95% guard for each k: reuse rate and precision, raw and guarded |

Tests: `python -m pytest tests/test_per_tuple_threshold/test_topk_vote.py`.

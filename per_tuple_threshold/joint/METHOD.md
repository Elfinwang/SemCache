# Method and experimental protocol

## 1. Objects and partitions

An endpoint is a predicate applied to a document: `x=(q,d)`. For a base
predicate `b`, the cache stores the reference answer to `(b,d)` and asks
whether that answer can be reused for a variant `(q,d)`.

Documents are divided into disjoint FT (20%), MLP calibration (30%),
validation (10%), and test (40%) partitions. Identical normalized document
texts share a partition. Each base has 50 generated variants: 26 fit, 12
validation, and 12 test. Only FT documents may inform variant selection.
The final measurement combines **unseen test documents and unseen test
variants**.

## 2. Request representations

For mode `query`, `concat`, or `sum`, let `R_theta(q,d)` be the normalized
JevEmbed request representation. The similarity used throughout training,
threshold calibration, and serving is

```text
s_theta((q,d),(b,d)) = (1 + cosine(R_theta(q,d), R_theta(b,d))) / 2.
```

The `query` ablation omits `d`; `concat` encodes a single text containing
both fields; `sum` adds separate normalized embeddings and renormalizes.
Each mode has an independent LoRA adapter and independent cached vectors.

## 3. Reference labels and embedding fine-tuning

Let `a(q,d)` be the reference LLM's YES/NO answer. The CLI exposes two
fine-tuning objectives.

### Default: base-conditioned ranking

For FT document `d`, choose fit variants `q+` and `q-` such that
`a(q+,d)=a(b,d)` and `a(q-,d)!=a(b,d)`. Define their similarities to the
base request as `s+` and `s-`. The implementation minimizes

```text
L_rank  = mean(softplus(8 * (s- - s+ + 0.12))) / 8
L_local = 0.25 * [mean((1 - s+)^2) + mean(relu(s- - 0.45)^2)]
```

For `concat` and `sum`, an auxiliary same-query/cross-document term is
added. Let `u=s_theta((q,d1),(q,d2))` and
`y=1[a(q,d1)=a(q,d2)]`:

```text
L_doc = mean(y * relu(0.85-u)^2 + (1-y) * relu(u-0.65)^2)
L_total = L_rank + L_local + 0.2 * L_doc.
```

For `query`, `L_total=L_rank+L_local` because the representation contains
no document. Checkpoints are selected by validation loss on held-out
documents; test labels are never used to select them.

### Alternative: endpoint-level MSE

For sampled endpoint pairs `x=(q_i,d_m)` and `x'=(q_j,d_n)`, define
`y=1[a(x)=a(x')]`. The alternative objective is

```text
L_endpoint = mean((s_theta(x,x') - y)^2).
```

The sampler covers same-document/different-query, same-query/different-
document, and different-query/different-document pairs. It balances binary
pair targets. The endpoint count is approximately `|Q|*|D_FT|`; the
implementation samples pairs rather than enumerating their quadratic
Cartesian product.

## 4. Threshold policies

For every MLP-calibration document `d` and each of the 26 fit variants,
record `(s_theta((q,d),(b,d)), 1[a(q,d)=a(b,d)])`. Call the upstream vCache
logistic estimator to obtain a point teacher threshold `t_hat(b,d)`.

The **per-query baseline** pools the observations from exactly the same
MLP-calibration documents and fits one threshold `t_hat(b)` for each base.

The **tuple MLP** trains one small network per base to predict
`t_hat(b,d)` from `R_theta(b,d)`. A separate validity classifier may
abstain on requests expected to have an invalid fit. The MLP receives the
representation produced by the same original or fine-tuned encoder that
provides the similarity score at serving time.

For test request `(q,d)`, the raw policies reuse when, respectively,

```text
per-query: s_theta((q,d),(b,d)) >= t_hat(b)
tuple MLP: validity_accept(b,d) and
           s_theta((q,d),(b,d)) >= MLP_b(R_theta(b,d)).
```

Both policies abstain and call the reference LLM when the condition fails.
The query-only MLP receives the same input for every document of a base;
it is therefore a per-base constant-threshold ablation in practice.

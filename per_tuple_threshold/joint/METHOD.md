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
Sentence Transformer request representation. The similarity used in threshold calibration and serving is

```text
s_theta((q,d),(b,d)) = (1 + cosine(R_theta(q,d), R_theta(b,d))) / 2.
```

The `query` ablation omits `d`; `concat` encodes a single text containing
both fields; `sum` adds separate normalized embeddings and renormalizes.

## 3. Reference labels and embedding fine-tuning

Let `a(q,d)` be the cached reference LLM YES/NO answer. Each optimizer
step selects a shuffled mini-batch of FT endpoints and an unbalanced random FT
candidate pool. Every anchor gets an opposite-answer hard negative when one is
available; the candidate must differ in both query and tuple. Selected examples
are deduplicated and included in the loss. Missing candidates are skipped.
Both mining embeddings and the candidate pool are recomputed every step. No
minority-class oversampling is used. Mining changes actual batch pair proportions,
so the original dataset's pair proportions are not guaranteed per batch.

For normalized embeddings `z`, positive set `P(i)` and negative set `N(i)`,
training uses raw cosine similarity, temperature `tau=0.07`, and

```text
L_i = logsumexp_{n in N(i)}(z_i dot z_n / tau)
      - mean_{p in P(i)}(z_i dot z_p / tau)
L = mean_{i with positive and negative partners}(L_i).
```

Answers are pooled globally across predicates: this is an assumption to validate,
not a claim that all same-answer requests are semantically interchangeable. The loss can be negative. 
The largest same-answer minus different-answer cosine gap selects the checkpoint;
loss breaks exact ties. This reduces the risk of choosing a collapsed embedding,
but does not guarantee improved cache decisions. No test data enters training, mining, or checkpoint selection. The learning
rate and batch size are tunable and require validation for each dataset.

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

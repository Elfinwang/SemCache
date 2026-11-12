"""JevEmbed representations and endpoint-level LoRA supervision.

concat: normalize(E('Query: ...\nDocument: ...'))
sum:    normalize(normalize(E_query(q)) + normalize(E_document(d)))
query:  normalize(E_query(q)), an explicit query-only ablation.

Training target is 1[a(q_i,d_m) == a(q_j,d_n)], never a tuple-averaged rate.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path

import numpy as np

from .data import digest, read_json, write_json
from .storage import artifact_dir

MODES = ("query", "concat", "sum")


def pair_text(question, document):
    return f"Query: {question}\nDocument: {document}"


def endpoint_pairs(manifest, labels, split, n, seed):
    """Balance labels, sample same-tuple / same-query / cross-both pairs.

    Endpoints must belong to the same base-predicate task (answer spaces are
    not pooled across unrelated predicates). Only fit-role queries are used.
    """
    rng = np.random.default_rng(seed)
    ids = [r["id"] for r in manifest["rows"] if r["split"] == split]
    tasks = list(labels["tasks"].values())
    result, attempts = [], 0
    while len(result) < n and attempts < n * 200:
        attempts += 1
        task = tasks[int(rng.integers(len(tasks)))]
        queries = [q["text"] for q in task["queries"] if q["role"] in ("base", "fit")]
        d1, d2 = [ids[int(rng.integers(len(ids)))] for _ in range(2)]
        q1, q2 = [queries[int(rng.integers(len(queries)))] for _ in range(2)]
        # Sample types independently: some type/target combinations may not
        # exist (e.g. two exactly opposite queries on the same document).
        kind = int(rng.integers(3))
        if kind == 0:
            d2 = d1
        elif kind == 1:
            q2 = q1
        if (q1, d1) == (q2, d2):
            continue
        target = int(task["answers"][d1][q1] == task["answers"][d2][q2])
        if target != len(result) % 2:
            continue
        result.append(dict(q1=q1, d1=d1, q2=q2, d2=d2, target=target, kind=kind))
    if len(result) < n:
        raise ValueError("Not enough positive AND negative endpoint pairs")
    return result


class JointEncoder:
    def __init__(self, model_path, mode, device="cuda:0", max_length=256, adapter=None):
        if mode not in MODES:
            raise ValueError(mode)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from sentence_transformers import SentenceTransformer

        self.mode, self.device = mode, device
        self.model = SentenceTransformer(str(model_path), device=device,
            model_kwargs={"torch_dtype": torch.bfloat16 if device.startswith("cuda") else torch.float32,
                          "attn_implementation": "sdpa"},
            tokenizer_kwargs={"padding_side": "left"})
        self.model.max_seq_length = max_length
        self.prompt = (self.model.prompts or {}).get("query", "")
        self.prompt_length = int(self.model.tokenize([self.prompt])["input_ids"].shape[-1] - 1) if self.prompt else 0
        if adapter:
            from peft import PeftModel
            self.model[0].auto_model = PeftModel.from_pretrained(self.model[0].auto_model, str(adapter))
        self.model.eval()

    def _forward(self, texts, query=False):
        import torch.nn.functional as F
        from sentence_transformers.util import batch_to_device

        prefix = self.prompt if query else ""
        features = batch_to_device(self.model.tokenize([prefix + t for t in texts]), self.device)
        if query and prefix:
            features["prompt_length"] = self.prompt_length
        return F.normalize(self.model(features)["sentence_embedding"].float(), dim=-1)

    def forward(self, questions, documents):
        import torch.nn.functional as F

        if self.mode == "query":
            return self._forward(questions, query=True)
        if self.mode == "concat":
            return self._forward([pair_text(q, d) for q, d in zip(questions, documents)])
        return F.normalize(self._forward(questions, query=True) + self._forward(documents), dim=-1)

    def encode(self, questions, documents, batch_size=16):
        import torch

        self.model.eval()
        rows = []
        # Deduplicate endpoints before encoding, including query-only repetitions.
        keys = [(q, "" if self.mode == "query" else d) for q, d in zip(questions, documents)]
        unique = list(dict.fromkeys(keys))
        for i in range(0, len(unique), batch_size):
            block = unique[i:i + batch_size]
            with torch.no_grad():
                values = self.forward([v[0] for v in block], [v[1] for v in block]).cpu().numpy()
            if not np.isfinite(values).all():
                raise RuntimeError("Non-finite embedding")
            rows.extend(values)
        lookup = dict(zip(unique, rows))
        return np.stack([lookup[k] for k in keys])

    def close(self):
        import torch
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def finetune(manifest, labels, run, model_path, mode, device, steps=100, batch_size=4,
             learning_rate=8e-5, seed=0, max_length=256, encoder=None):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model

    output = artifact_dir(run) / "adapters" / mode
    settings = dict(manifest=manifest["fingerprint"], labels=digest(labels), base=str(model_path),
                    mode=mode, steps=steps, batch_size=batch_size, learning_rate=learning_rate,
                    seed=seed, max_length=max_length)
    if (output / "training.json").exists():
        previous = read_json(output / "training.json")
        if previous["settings"] != settings:
            raise ValueError("Adapter settings changed: use a fresh run")
        return output
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    owns_encoder = encoder is None
    encoder = encoder or JointEncoder(model_path, mode, device, max_length)
    encoder.mode = mode
    transformer = encoder.model[0].auto_model
    transformer.enable_input_require_grads()
    transformer.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft = get_peft_model(transformer, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
        bias="none", task_type=TaskType.FEATURE_EXTRACTION,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    encoder.model[0].auto_model = peft
    parameters = [p for p in encoder.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.01)
    documents = {r["id"]: r["text"] for r in manifest["rows"]}
    training = endpoint_pairs(manifest, labels, "ft", steps * batch_size, seed)
    validation = endpoint_pairs(manifest, labels, "validation", 96, seed + 1)
    write_json(output / "pair_audit.json", dict(training=training, validation=validation))
    best, best_step, history = float("inf"), 0, []

    def score_pairs(pairs, gradient=False):
        left = encoder.forward([p["q1"] for p in pairs], [documents[p["d1"]] for p in pairs])
        right = encoder.forward([p["q2"] for p in pairs], [documents[p["d2"]] for p in pairs])
        # Same affine transform is used for training, vCache fitting and inference.
        return ((left * right).sum(-1).clamp(-1, 1) + 1) / 2

    def validate():
        encoder.model.eval()
        losses = []
        with torch.no_grad():
            for i in range(0, len(validation), batch_size):
                block = validation[i:i + batch_size]
                target = torch.tensor([p["target"] for p in block], device=device, dtype=torch.float32)
                losses.extend((score_pairs(block) - target).square().cpu().tolist())
        return float(np.mean(losses))

    # Epoch zero is eligible: don't force a worse adapter into the final result.
    output.mkdir(parents=True, exist_ok=True)
    best = validate()
    peft.save_pretrained(output)
    history.append(dict(step=0, validation_mse=best))
    for step in range(steps):
        encoder.model.train()
        block = training[step * batch_size:(step + 1) * batch_size]
        target = torch.tensor([p["target"] for p in block], device=device, dtype=torch.float32)
        scores = score_pairs(block)
        loss = (scores - target).square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        if (step + 1) % max(1, steps // 4) == 0 or step + 1 == steps:
            val = validate()
            history.append(dict(step=step + 1, training_mse=float(loss.detach()), validation_mse=val))
            if val < best:
                best, best_step = val, step + 1
                peft.save_pretrained(output)
            print(f"{mode}: step={step+1}/{steps}, loss={float(loss.detach()):.4f}, validation={val:.4f}", flush=True)
    write_json(output / "training.json", dict(settings=settings, best_step=best_step,
               history=history, supervision="individual_endpoint_answer_equality",
               checkpoint_selection="validation_tuples_fit_queries_only",
               ft_pool_tuples=sum(r["split"] == "ft" for r in manifest["rows"]),
               sampled_ft_tuples=len({p[k] for p in training for k in ("d1", "d2")}),
               sampled_ft_fraction=len({p[k] for p in training for k in ("d1", "d2")})/len(manifest["rows"])))
    # Unload, do NOT merge: the next mode must start from the unchanged base.
    encoder.model[0].auto_model = peft.unload()
    del optimizer, parameters, peft, transformer
    if owns_encoder:
        encoder.close()
    return output

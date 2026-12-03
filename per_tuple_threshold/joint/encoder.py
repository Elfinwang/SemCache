"""Sentence Transformer query/document representations.

concat: normalize(E('Query: ...\nDocument: ...'))
sum:    normalize(normalize(E_query(q)) + normalize(E_document(d)))
query:  normalize(E_query(q)), an explicit query-only ablation.

Training target is 1[a(q_i,d_m) == a(q_j,d_n)], never a tuple-averaged rate.
"""

from __future__ import annotations

import gc
import os
import numpy as np


MODES = ("query", "concat", "sum")
DEFAULT_EMBEDDING_MODEL = "models/ModernBERT-base-embed"


def pair_text(question, document):
    return f"Query: {question}\nDocument: {document}"


class JointEncoder:
    def __init__(self, model_path, mode, device="cuda:0", max_length=256, adapter=None, model_dtype=None):
        if mode not in MODES:
            raise ValueError(mode)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from sentence_transformers import SentenceTransformer

        self.mode, self.device = mode, device
        self.model = SentenceTransformer(str(model_path), device=device,
            model_kwargs={"torch_dtype": model_dtype or (torch.bfloat16 if device.startswith("cuda") else torch.float32),
                          "attn_implementation": "sdpa"},
            tokenizer_kwargs={"padding_side": "left"})
        # BERT uses absolute positions: left padding would change a request's
        # positions depending on the other texts in its batch.
        if getattr(self.model[0].auto_model.config, "model_type", None) == "bert":
            self.model.tokenizer.padding_side = "right"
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

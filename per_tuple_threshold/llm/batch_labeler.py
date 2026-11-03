"""Resumable reference labeling with multiple questions per tuple.

Batch responses and protocol metadata are persisted independently of the
single-question reference cache.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .client import make_client
from .labeler import build_prompt, parse_label

logger = logging.getLogger(__name__)


def answer_key(model: str, kind: str, question: str, context: str) -> str:
    return hashlib.sha256(
        f"{model}\n{kind}\n{build_prompt(kind, question, context)}".encode()
    ).hexdigest()


def batch_prompt(kind: str, context: str, questions: list[str]) -> str:
    instruction = "a single integer from 1 to 5" if kind == "score" else "YES or NO"
    suffix = (
        "Reply with one integer from 1 to 5, not YES/NO."
        if kind == "score"
        else "Reply with YES or NO."
    )
    numbered = "\n".join(f"{i + 1}. {q} {suffix}" for i, q in enumerate(questions))
    return (
        f"Answer each question independently using ONLY the review context below. "
        f"For every question return {instruction}. Do not assume that the questions agree. "
        "For YES/NO claims not established by the review, answer NO. "
        "Return only a JSON array of strings, in question order, with exactly "
        f"{len(questions)} entries. No explanations.\n\nCONTEXT:\n{context}\n\nQUESTIONS:\n{numbered}\n\n"
        f"FINAL OUTPUT REQUIREMENT: exactly {len(questions)} JSON string entries; each entry must be {instruction}."
    )


class BatchReferenceLabeler:
    def __init__(self, provider: str, model: str, cache_path: Path):
        self.provider, self.model, self.cache_path = provider, model, cache_path
        self.cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        self.journal = cache_path.with_suffix(".jsonl")
        if self.journal.exists():
            for line in self.journal.read_text().splitlines():
                if line.strip():
                    item = json.loads(line)
                    self.cache[item["key"]] = item["value"]
        self.lock = threading.Lock()
        self.local = threading.local()
        self.requests = 0

    def _client(self):
        if not hasattr(self.local, "client"):
            self.local.client = make_client(self.provider, self.model)
        return self.local.client

    def _write(self):
        temporary = self.cache_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.cache, ensure_ascii=False))
        temporary.replace(self.cache_path)

    def batch(self, kind: str, context: str, questions: list[str]) -> int:
        prompt = batch_prompt(kind, context, questions)
        batch_id = hashlib.sha256(f"{self.model}\n{prompt}".encode()).hexdigest()
        last = None
        text = ""
        messages = [{"role": "user", "content": prompt}]
        for attempt in range(4):
            try:
                with self.lock:
                    self.requests += 1
                text = self._client().complete(
                    messages,
                    max_tokens=max(512, 8 * len(questions) + 128),
                    temperature=0,
                )
                # Providers occasionally wrap otherwise-valid JSON in a code fence.
                start, end = text.find("["), text.rfind("]")
                if start < 0 or end < start:
                    raise ValueError("Missing JSON answer array")
                values = json.loads(text[start : end + 1])
                if not isinstance(values, list) or len(values) != len(questions):
                    raise ValueError("Incorrect answer count")
                answers = [parse_label(str(v), kind) for v in values]
                with self.lock:
                    for question, answer in zip(questions, answers):
                        key = answer_key(self.model, kind, question, context)
                        self.cache[key] = dict(
                            answer=answer,
                            protocol="batch_questions_one_tuple_v1",
                            batch_id=batch_id,
                        )
                    with self.journal.open("a") as journal:
                        for question in questions:
                            key = answer_key(self.model, kind, question, context)
                            journal.write(
                                json.dumps(dict(key=key, value=self.cache[key])) + "\n"
                            )
                return len(answers)
            except Exception as exc:
                last = exc
                if isinstance(exc, ValueError):
                    requirement = (
                        "an integer from 1 to 5; YES/NO is invalid"
                        if kind == "score"
                        else "YES or NO"
                    )
                    messages = [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": text[:12000]},
                        {
                            "role": "user",
                            "content": f"Return exactly {len(questions)} JSON array entries, each {requirement}. No other text.",
                        },
                    ]
                # Do not log request objects, credentials, or complete error bodies.
                logger.warning(
                    "Reference batch failed (%s; detail=%s), attempt %d/4",
                    type(exc).__name__,
                    str(exc.__cause__)[:180] if exc.__cause__ else str(exc)[:100],
                    attempt + 1,
                )
                if isinstance(exc, ValueError) and attempt >= 1 and len(questions) > 1:
                    middle = len(questions) // 2
                    logger.info(
                        "Splitting malformed %d-question batch into smaller batches",
                        len(questions),
                    )
                    return self.batch(kind, context, questions[:middle]) + self.batch(
                        kind, context, questions[middle:]
                    )
                if attempt < 3:
                    time.sleep(min(2**attempt, 8))
        raise RuntimeError(
            f"Reference batch failed after retries ({type(last).__name__})"
        ) from None

    def run(
        self,
        jobs: list[tuple[str, str, str, str]],
        workers: int = 8,
        batch_size: int = 64,
        limit_batches: int | None = None,
    ) -> dict:
        # jobs: (kind, context, question, role). Never batch different tuple texts.
        grouped = {}
        for kind, context, question, role in jobs:
            key = answer_key(self.model, kind, question, context)
            if key not in self.cache:
                grouped.setdefault((kind, context, role), {}).setdefault(key, question)
        # A question shared by several tasks is assigned to just one request.
        seen = set()
        batches = []
        for (kind, context, role), questions in grouped.items():
            missing = [q for key, q in questions.items() if key not in seen]
            seen.update(questions)
            for start in range(0, len(missing), batch_size):
                batches.append((kind, context, missing[start : start + batch_size]))
        total = len(batches)
        if limit_batches is not None:
            batches = batches[:limit_batches]
        logger.info(
            "Reference work: %d missing answers, %d pending batches; running %d",
            len(seen),
            total,
            len(batches),
        )
        start = time.monotonic()
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = [pool.submit(self.batch, *batch) for batch in batches]
            try:
                for future in as_completed(pending):
                    done += 1
                    future.result()
                    if done % 10 == 0 or done == len(pending):
                        logger.info(
                            "Reference batches %d/%d; cached answers %d; elapsed %.0fs",
                            done,
                            len(pending),
                            len(self.cache),
                            time.monotonic() - start,
                        )
            except BaseException:
                for future in pending:
                    future.cancel()
                raise
        with self.lock:
            self._write()
        return dict(
            planned_batches=total,
            completed_batches=done,
            attempted_requests=self.requests,
            cached_answers=len(self.cache),
            elapsed_seconds=time.monotonic() - start,
            protocol="batch_questions_one_tuple_v1",
        )

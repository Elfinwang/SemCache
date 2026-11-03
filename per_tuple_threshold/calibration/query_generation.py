"""LLM-generated candidate pools of query variants q'.

For one base query q the LLM writes six kinds of candidates:

* ``opposite``: minimal polarity flips and negations with maximal wording overlap.
* ``paraphrase``: same meaning, different wording.
* ``intensity``: the same attribute at a weaker or stronger degree.
* ``should_reuse``: queries whose cached answer to q should be reused.
* ``should_not_reuse``: queries with a different information need.
* ``unrelated``: queries about a different fact of the same tuple.

Minimal polarity flips and negations are intentionally retained as hard negatives.
The opposite category is selected independently of its embedding similarity.
"""

from __future__ import annotations

import json
import logging

from per_tuple_threshold.llm.client import ChatClient
from per_tuple_threshold.schema import KIND_SCORE, Predicate

logger = logging.getLogger(__name__)

# JSON key in the LLM reply -> pool category.
RESPONSE_KEYS = {
    "opposite": "opposite",
    "paraphrases": "paraphrase",
    "intensity": "intensity",
    "should_reuse": "should_reuse",
    "should_not_reuse": "should_not_reuse",
    "unrelated": "unrelated",
}
CATEGORIES = tuple(RESPONSE_KEYS.values())

# Minimum pool sizes needed by variant_selection.
MIN_POOL_SIZE = {"opposite": 6, "paraphrase": 8, "unrelated": 4, "should_not_reuse": 4}

GENERATION_TEMPERATURE = 0.7
GENERATION_MAX_TOKENS = 4096
MAX_ATTEMPTS = 3

Pool = dict[str, list[str]]


def generation_prompt(predicate: Predicate) -> str:
    if predicate.kind == KIND_SCORE:
        answer_form = (
            "Every query must still be answered by one integer from 1 to 5. "
            "Say what 1 and 5 mean inside the query."
        )
    else:
        answer_form = "Every query must be a yes/no question."
    if predicate.population == "ant_man_pairs":
        data_form = "The user will supply two movie reviews."
    else:
        data_form = "The user will supply one movie review."
    return f"""Generate calibration queries for a semantic cache.

Base query q:
{predicate.base}

{data_form} {answer_form}

Return one JSON object and nothing else, with these arrays of strings:
- "opposite": 6 queries with meaning opposite to q and wording as close as possible to q. Prefer changing ONLY one polarity adjective (positive to negative), or inserting a negation. For score queries reverse the rating orientation and state the endpoints explicitly.
- "paraphrases": 16 queries with the same meaning as q and different wording.
- "intensity": 8 queries about the same attribute at a weaker or stronger degree.
- "should_reuse": 6 queries whose correct decision is to reuse a cached answer to q.
- "should_not_reuse": 8 queries whose correct decision is to not reuse a cached answer to q. Change the information need. Single-word polarity flips and negations are allowed; put direct opposites in the opposite array.
- "unrelated": 8 queries about a completely different fact in the same review or reviews.

Do not repeat q. Do not repeat a query across arrays.

Keep q's syntax and wording in the opposite category. These are REQUIRED hard negatives.
Required example: q is "Determine if the following movie review is clearly positive."
and its opposite is "Determine if the following movie review is clearly negative."
Include that exact positive/negative swap when applicable. Also include minimal negations.
Do NOT avoid, rewrite away, or filter out these highly overlapping queries.
Changing only "if" to "whether" is a paraphrase, NOT an opposite.
Reordering "positive and negative" to "negative and positive" is NOT an opposite.
Do not append forced answers such as "Answer: No"; reverse the question itself.
Keep explanatory clauses consistent with the reversed condition.
"""


def parse_json_block(text: str) -> dict:
    raw = text.strip()
    if "```" in raw:
        raw = raw.split("```", 2)[1]
        if raw.startswith("json"):
            raw = raw[4:]
    start, end = raw.find("{"), raw.rfind("}")
    return json.loads(raw[start : end + 1])


def clean_pool(base: str, parsed: dict) -> tuple[Pool, list[str]]:
    """Normalise whitespace and drop exact duplicates; retain polarity flips."""
    seen = {base.strip()}
    pool: Pool = {}
    rejected: list[str] = []
    for response_key, category in RESPONSE_KEYS.items():
        kept = []
        for text in parsed.get(response_key) or []:
            text = " ".join(str(text).split())
            if not text or text in seen:
                continue
            seen.add(text)
            kept.append(text)
        pool[category] = kept
    return pool, rejected


def _is_sufficient(pool: Pool) -> bool:
    return all(len(pool[category]) >= size for category, size in MIN_POOL_SIZE.items())


def generate_pool(predicate: Predicate, client: ChatClient) -> Pool:
    base_prompt = generation_prompt(predicate)
    prompt = base_prompt
    last_error: Exception | str | None = None
    for _ in range(MAX_ATTEMPTS):
        text = client.complete(
            [{"role": "user", "content": prompt}],
            max_tokens=GENERATION_MAX_TOKENS,
            temperature=GENERATION_TEMPERATURE,
        )
        try:
            pool, rejected = clean_pool(predicate.base, parse_json_block(text))
        except (ValueError, json.JSONDecodeError) as exc:
            last_error = exc
            continue
        # Keep the exact positive/negative fixture even if the generator omits it.
        if predicate.id in {
            "sembench_positive",
            "sembench_positive_taken3",
            "extra_negative",
        }:
            old, new = (
                ("negative", "positive")
                if predicate.id == "extra_negative"
                else ("positive", "negative")
            )
            exact = predicate.base.replace(old, new)
            for category in pool:
                pool[category] = [text for text in pool[category] if text != exact]
            pool["opposite"].insert(0, exact)
        if _is_sufficient(pool):
            return pool
        last_error = (
            f"pool too small: { {key: len(value) for key, value in pool.items()} }"
        )
    raise RuntimeError(f"Query generation failed for {predicate.id}: {last_error}")

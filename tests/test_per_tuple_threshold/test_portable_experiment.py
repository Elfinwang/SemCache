"""Small local checks for the public query--tuple experiment entry point."""

import csv
import hashlib
import json
import re

import pytest

from per_tuple_threshold.joint import experiment
from per_tuple_threshold.joint.experiment import prepare


def test_movie_prepare_uses_all_rows_by_default_and_freezes_inputs(tmp_path):
    source = tmp_path / "Reviews.csv"
    with source.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "reviewId", "reviewText", "scoreSentiment"])
        writer.writeheader()
        writer.writerows({"id": index, "reviewId": index,
                          "reviewText": f"Distinct review {index}",
                          "scoreSentiment": "POSITIVE" if index % 2 else "NEGATIVE"}
                         for index in range(100))
    bases = tmp_path / "bases.csv"
    bases.write_text("query_id,query_text\nM01,Is the review positive?\n")
    run = tmp_path / "run"
    manifest, _ = prepare("movie", 0, run, bases, source,
                          "example-model", "anthropic", None, 0, "prepare")
    assert len(manifest["rows"]) == 100
    assert sum(manifest["counts"].values()) == 100
    assert manifest["config"]["limit"] == 0
    assert prepare("movie", 0, run, bases, source,
                   "example-model", "anthropic", None, 0, "prepare")[0] == manifest
    bases.write_text("query_id,query_text\nM01,Is this a good movie?\n")
    with pytest.raises(ValueError, match="different data or split settings"):
        prepare("movie", 0, run, bases, source,
                "example-model", "anthropic", None, 0, "prepare")


def test_variant_generation_is_bounded_and_uses_ft_probe(tmp_path, monkeypatch):
    manifest = {
        "fingerprint": "test-manifest",
        "config": {"seed": 0},
        "bases": {"M01": "Is this movie good?"},
        "rows": [dict(id=f"d{i}", text=f"Review {i}", stratum="x", split="ft")
                 for i in range(32)],
    }

    class FakeClient:
        calls = 0

        def complete(self, prompt, max_tokens):
            self.calls += 1
            category = re.search(r"category '([^']+)'", prompt).group(1)
            relation = {"opposite": "contrary", "unrelated": "different_attribute"}.get(
                category, "narrower")
            return json.dumps([dict(text=f"Does {category} property {i} hold?",
                                    category=category, axis=f"axis_{i%3}",
                                    level=i%4, relation=relation)
                               for i in range(12)])

    def fake_labels(client, rows, queries, workers):
        return {row["id"]: [int(hashlib.sha256(f"{row['id']}|{q}".encode()).digest()[0] % 2)
                            for q in queries] for row in rows}

    monkeypatch.setattr(experiment, "label_rows", fake_labels)
    client = FakeClient()
    result = experiment.generate(manifest, tmp_path, client, workers=2)
    variants = result["tasks"]["M01"]["variants"]
    assert client.calls == 6  # One generation request per category.
    assert len(variants) == 50
    assert sum(item["role"] == "fit" for item in variants) == 26
    assert sum(item["role"] == "validation" for item in variants) == 12
    assert sum(item["role"] == "test" for item in variants) == 12
    assert all(item["profile"] for item in variants)

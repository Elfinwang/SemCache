"""Prepare a leakage-free joint experiment from the cached JSONL files."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np

from .data import digest, write_json
from .supcon import _group_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with M01.jsonl through M20.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    SOURCE, OUT, SEED = args.input_dir, args.output_dir, args.seed
    if any((OUT / name).exists() for name in ("manifest.json", "labels.json", "audit.json")):
        raise FileExistsError("Output already contains prepared data; use a new directory")
    rng = np.random.default_rng(SEED)
    files = sorted(SOURCE.glob('M[0-9][0-9].jsonl'))
    if [p.stem for p in files] != [f'M{i:02}' for i in range(1, 21)]:
        raise ValueError('Expected M01.jsonl through M20.jsonl')
    rows, tasks, source_hashes = {}, {}, {}
    for path in files:
        source_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        queries, answers = None, {}
        with path.open() as stream:
            for line in stream:
                record = json.loads(line)
                tid, text = record['tuple_id'], record['review']
                row = dict(id=tid, text=text, physical_id=record['physical_id'], source_index=record['source_row'])
                if tid in rows and rows[tid] != row:
                    raise ValueError(f'inconsistent tuple {tid}')
                rows[tid] = row
                if tid in answers:
                    raise ValueError(f'duplicate tuple {path}/{tid}')
                qs = [(a['query_id'], a['query_text'], a['query_type'], a['category']) for a in record['answers']]
                if queries is None:
                    queries = qs
                if qs != queries or len(qs) != 51:
                    raise ValueError(f'inconsistent query inventory {path}/{tid}')
                answer = {a['query_text']: {'yes': 1, 'no': 0}[a['answer'].strip().lower()] for a in record['answers']}
                if len(answer) != 51:
                    raise ValueError(f'duplicate query text {path}/{tid}')
                answers[tid] = answer
        base = [q for q in queries if q[2] == 'base']
        variants = [q for q in queries if q[2] == 'variant']
        if len(base) != 1 or len(variants) != 50:
            raise ValueError(f'Expected one base and 50 variants: {path.name}')
        order = rng.permutation(len(variants))
        query_list = [dict(text=base[0][1], role='base', category=base[0][3], query_id=base[0][0])]
        for i, idx in enumerate(order):
            q = variants[int(idx)]
            query_list.append(dict(text=q[1], role='fit' if i < 26 else 'validation' if i < 38 else 'test',
                                   category=q[3], query_id=q[0]))
        tasks[path.stem] = dict(queries=query_list, answers=answers)

    total = len(rows)
    targets = dict(ft=round(total*.4), mlp=round(total*.2), validation=round(total*.1))
    targets['test'] = total - sum(targets.values())
    split_rows = _group_split(list(rows.values()), targets, rng)
    split_rows.sort(key=lambda r: r['id'])
    physical = collections.defaultdict(set)
    for r in split_rows:
        physical[r['physical_id']].add(r['split'])
    if any(len(v) > 1 for v in physical.values()):
        raise ValueError('physical IDs span splits')
    bases = {name: next(q['text'] for q in task['queries'] if q['role'] == 'base') for name, task in tasks.items()}
    manifest = dict(config=dict(seed=SEED, fractions=[.4,.2,.1,.3], query_roles=[26,12,12],
                                source_files_sha256=source_hashes),
                    rows=split_rows, bases=bases,
                    counts=dict(collections.Counter(r['split'] for r in split_rows)))
    manifest['fingerprint'] = digest(manifest)
    labels = dict(manifest=manifest['fingerprint'], tasks=tasks, usage=dict(api_calls=0))
    lookup = {r['id']:r['split'] for r in split_rows}
    counts = collections.Counter()
    coverage = {}
    for name, task in tasks.items():
        role_queries = {q['text'] for q in task['queries'] if q['role'] in ('base','fit')}
        coverage[name] = dict(collections.Counter(lookup[tid] for tid in task['answers']))
        for tid, answers in task['answers'].items():
            if lookup[tid] == 'ft':
                counts.update('yes' if a else 'no' for q,a in answers.items() if q in role_queries)
    y,n = counts['yes'],counts['no']
    pairs = {'yes_yes':y*(y-1)//2, 'yes_no':y*n, 'no_no':n*(n-1)//2}
    audit = dict(tuple_targets=targets, tuple_counts=manifest['counts'], coverage=coverage,
                 ft_labels=dict(counts), ft_unordered_pair_counts=pairs,
                 ft_unordered_pair_fraction={k:v/sum(pairs.values()) for k,v in pairs.items()},
                 note='All possible unordered distinct FT request pairs; not sampled batch proportions.')
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT/'manifest.json',manifest)
    write_json(OUT/'labels.json',labels)
    write_json(OUT/'audit.json',audit)
    print(json.dumps(audit,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()

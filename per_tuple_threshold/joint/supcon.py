"""Global answer-supervised contrastive learning on query/document endpoints.

The denominator contains negatives ONLY. No regression, hinge, triplet, or
margin term is added. Hard positives/negatives enter through batch construction.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import digest, read_json, write_json
from .encoder import JointEncoder, pair_text

SPLITS = ('ft', 'mlp', 'validation', 'test')


def lora_targets(model):
    """Choose attention projections for the actual pretrained architecture."""
    model_type = getattr(model.config, 'model_type', None)
    if model_type == 'bert':
        return ['query', 'key', 'value', 'attention.output.dense']
    if model_type == 'modernbert':
        return ['attn.Wqkv', 'attn.Wo']
    if model_type in ('qwen3', 'qwen2'):
        return ['q_proj', 'k_proj', 'v_proj', 'o_proj']
    raise ValueError(f'Unsupported model architecture for LoRA: {model_type!r}')


def make_optimizer(parameters, args):
    return torch.optim.SGD(parameters, lr=args.lr, momentum=args.momentum,
                           weight_decay=args.weight_decay)


def answer_pair_masks(labels):
    """Return same-label positive and different-label negative masks, excluding self."""
    y = labels.reshape(-1)
    same = y[:, None] == y[None, :]
    nonself = ~torch.eye(len(y), dtype=torch.bool, device=y.device)
    return same & nonself, ~same & nonself


def negative_only_supcon(embeddings, labels, temperature=0.07):
    """Mean_i [logsumexp_{n:y_n!=y_i}(cos(i,n)/tau)
                  - mean_{p!=i:y_p=y_i} cos(i,p)/tau].

    Self comparisons never participate. Anchors without BOTH a positive and a
    negative are excluded explicitly; an entirely invalid batch is an error.
    Float32 logsumexp avoids overflow. This objective can legitimately be < 0.
    """
    if temperature <= 0:
        raise ValueError('temperature must be positive')
    z = F.normalize(embeddings.float(), dim=-1)
    y = labels.reshape(-1)
    if z.ndim != 2 or len(z) != len(y) or not torch.isfinite(z).all():
        raise ValueError('invalid embeddings/labels')
    if not ((y == 0) | (y == 1)).all():
        raise ValueError('only cached binary YES/NO labels are allowed')
    pos, neg = answer_pair_masks(y)
    valid = pos.any(1) & neg.any(1)
    if not valid.any():
        raise ValueError('batch needs positive and negative partners')
    logits = (z @ z.T) / temperature
    numerator = (logits[valid] * pos[valid]).sum(1) / pos[valid].sum(1)
    denominator = torch.logsumexp(logits[valid].masked_fill(~neg[valid], -torch.inf), dim=1)
    return (denominator - numerator).mean()


def _group_split(rows, target, rng):
    """Assign whole text groups near requested ROW counts; retain every row."""
    groups = collections.defaultdict(list)
    for row in rows:
        groups[' '.join(row['text'].split())].append(row)
    keys = list(groups)
    rng.shuffle(keys)
    # Large groups first, random tie order. Assign by remaining row deficit.
    keys.sort(key=lambda k: len(groups[k]), reverse=True)
    counts = {s: 0 for s in target}
    result = []
    for key in keys:
        side = max(target, key=lambda s: target[s] - counts[s])
        result.extend(dict(r, split=side) for r in groups[key])
        counts[side] += len(groups[key])
    return result


def prepare(source_run, artifacts, output, seed):
    """Repartition the complete SF_2000 CSV without fetching any labels.

    The 26 fit variants cover the old ft/mlp/validation pool (1200 rows).
    The 12 old validation variants are additionally used wherever already cached.
    Cached test variants exist for the old test pool (800 rows). Repartition
    the former 800/400 and the latter 200/600, and split old test QUERIES 6/6.
    This preserves complete Cartesian label coverage for each new role.
    """
    import pandas as pd
    old = read_json(source_run / 'manifest.json')
    labels_path = artifacts / 'labels.json'
    labels = read_json(labels_path)
    source = Path(old['config']['source'])
    if hashlib.sha256(source.read_bytes()).hexdigest() != old['source_sha256']:
        raise ValueError('cached source CSV checksum changed')
    frame = pd.read_csv(source, keep_default_na=False)
    if len(frame) != 2000 or len(old['rows']) != len(frame):
        raise ValueError('expected all 2000 SF_2000 rows, without filtering')
    rows = []
    for i, rec in enumerate(frame.itertuples(index=False)):
        rows.append(dict(id=f'movie:{i}', source_index=i, physical_id=f'{rec.id}:{rec.reviewId}',
                         text=str(rec.reviewText), stratum=str(rec.scoreSentiment)))
    by_id = {r['id']: r for r in old['rows']}
    for row in rows:
        if row['text'] != by_id[row['id']]['text']:
            raise ValueError('CSV row identity changed')
    rng = np.random.default_rng(seed)
    fitting = [r for r in rows if by_id[r['id']]['split'] != 'test']
    heldout = [r for r in rows if by_id[r['id']]['split'] == 'test']
    if len(fitting) != 1200 or len(heldout) != 800:
        raise ValueError('unexpected cached role coverage')
    rows = (_group_split(fitting, dict(ft=800, mlp=400), rng)
            + _group_split(heldout, dict(validation=200, test=600), rng))
    rows.sort(key=lambda r: r['source_index'])
    for key in ('physical_id',):
        groups = collections.defaultdict(set)
        for row in rows:
            groups[row[key]].add(row['split'])
        if any(len(g) > 1 for g in groups.values()):
            raise ValueError(f'{key} leakage')
    text_roles = collections.defaultdict(set)
    for row in rows:
        text_roles[' '.join(row['text'].split())].add(row['split'])
    if any(len(g) > 1 for g in text_roles.values()):
        raise ValueError('duplicate text leakage')
    query_file = Path(__file__).resolve().parents[2] / 'experiments/per_tuple_threshold/query_sets/movie_20_bases.csv'
    with query_file.open() as stream:
        bases = {r['query_id']: r['query_text'] for r in csv.DictReader(stream)}
    if set(bases) != {f'M{i:02d}' for i in range(1, 21)}:
        raise ValueError('expected exactly M01 through M20')
    tasks = {}
    for name, base in bases.items():
        task = labels['tasks'][name]
        if next(q['text'] for q in task['queries'] if q['role'] == 'base') != base:
            raise ValueError('base query changed')
        fits = [q for q in task['queries'] if q['role'] == 'fit']
        extras = [q for q in task['queries'] if q['role'] == 'validation']
        hold = [q for q in task['queries'] if q['role'] == 'test']
        if len(fits) != 26 or len(hold) != 12:
            raise ValueError('expected 26 cached fit and 12 cached test variants')
        order = rng.permutation(len(hold))
        queries = [dict(text=base, role='base', family='base')]
        queries += [dict(q, role='fit', cached_role='fit') for q in fits]
        queries += [dict(q, role='fit', cached_role='validation', partial_cache=True) for q in extras]
        if len(queries) + len(hold) != 51:
            raise ValueError('all 50 generated variants must be retained')
        queries += [dict(hold[int(j)], role='validation' if i < 6 else 'test')
                    for i, j in enumerate(order)]
        # Copy only real cached answers. Never infer labels from variant category.
        answers = {}
        for row in rows:
            role = 'fit' if row['split'] in ('ft', 'mlp') else row['split']
            cached = task['answers'][row['id']]
            required = [q['text'] for q in queries if q['role'] in ('base', role) and not q.get('partial_cache')]
            qs = [q['text'] for q in queries if q['role'] in ('base', role) and q['text'] in cached]
            missing = [q for q in required if q not in cached]
            if missing:
                raise ValueError(f'missing cached answers: {name}/{row["id"]}/{len(missing)}')
            if any(type(cached[q]) not in (int, bool) or cached[q] not in (0, 1) for q in qs):
                raise ValueError('invalid cached binary answer')
            answers[row['id']] = {q: int(cached[q]) for q in qs}
        tasks[name] = dict(queries=queries, answers=answers)
    manifest = dict(config=dict(source=str(source), source_run=str(source_run.resolve()),
        labels_source=str(labels_path), seed=seed, fractions=[.4,.2,.1,.3],
        split_protocol='whole_text_groups_with_cached_role_coverage', llm_api_calls=0),
        source_sha256=old['source_sha256'], source_rows=len(frame), retained_rows=len(rows),
        unique_texts=len(text_roles), bases=bases, rows=rows,
        counts={s:sum(r['split']==s for r in rows) for s in SPLITS},
        queries={k:collections.Counter(q['role'] for q in t['queries']) for k,t in tasks.items()},
        endpoint_counts={s:sum(len(t['answers'][r['id']]) for t in tasks.values()
                              for r in rows if r['split']==s) for s in SPLITS},
        note='All 2000 rows and all 50 variants per base retained. 26 fit variants have complete coverage in fitting pool; 12 former validation variants are used wherever cached fitting labels exist. The 12 former test variants are split 6 validation/6 test. No missing label is inferred.')
    manifest['fingerprint'] = digest(manifest)
    payload = dict(manifest=manifest['fingerprint'], tasks=tasks, usage=dict(api_calls=0),
                   source_labels_sha256=hashlib.sha256(labels_path.read_bytes()).hexdigest())
    output.mkdir(parents=True, exist_ok=True)
    if (output/'manifest.json').exists() and read_json(output/'manifest.json') != manifest:
        raise ValueError('immutable manifest changed: use a new output directory')
    write_json(output/'manifest.json',manifest)
    write_json(output/'labels.json',payload)
    write_json(output/'status.json',dict(stage='prepared', optimizer_steps=0, counts=manifest['counts']))
    print(json.dumps({k:manifest[k] for k in ('counts','endpoint_counts','queries')},ensure_ascii=False),flush=True)
    write_json(output/'query_inventory.json',{k:t['queries'] for k,t in tasks.items()})
    return manifest,payload


class Endpoints:
    """One endpoint = (query, tuple, cached binary answer), across ALL tasks."""
    def __init__(self, manifest, labels, split):
        self.rows = {r['id']:r for r in manifest['rows'] if r['split']==split}
        self.items=[]
        for name, task in labels['tasks'].items():
            role='fit' if split in ('ft','mlp') else split
            qs=[q['text'] for q in task['queries'] if q['role'] in ('base',role)]
            for tid in self.rows:
                if tid not in task['answers']:
                    continue
                for q in qs:
                    if q not in task['answers'][tid]:
                        continue
                    self.items.append((name,tid,q,task['answers'][tid][q]))
        self.y=np.asarray([r[3] for r in self.items],np.int64)
        self.classes=[np.flatnonzero(self.y==c) for c in (0,1)]
        if min(map(len,self.classes))<2:
            raise ValueError('need at least two endpoints of each answer class')

    def forward(self,encoder,indices):
        items=[self.items[int(i)] for i in indices]
        return encoder.forward([i[2] for i in items],[self.rows[i[1]]['text'] for i in items])

    def describe(self,i):
        task,tid,q,y=self.items[int(i)]
        return dict(predicate=task,tuple_id=tid,query=q,answer=y,document=self.rows[tid]['text'])


def encode_indices(encoder,pool,indices,micro):
    result=[]
    for start in range(0,len(indices),micro):
        result.append(pool.forward(encoder,indices[start:start+micro]))
    return torch.cat(result)


def mine_current_batch(encoder, pool, anchors, rng, micro, mine_pool=1024, top_k=1):
    """Try to add one opposite-answer hard negative for every anchor.

    Candidates must have a different query and tuple. A naturally sampled
    candidate pool is encoded with current parameters on every call. Missing
    candidates are skipped, and shared endpoints occur once in the loss batch.
    """
    if mine_pool < 1 or top_k < 1:
        raise ValueError('mine_pool and top_k must be positive')
    anchors = list(map(int, anchors))
    pool_indices = rng.choice(len(pool.items), min(mine_pool, len(pool.items)), replace=False)
    was_training = encoder.model.training
    encoder.model.eval()
    try:
        # Ranking is discrete; selected endpoints are re-encoded with gradients.
        with torch.no_grad():
            anchor_vectors = encode_indices(encoder, pool, anchors, micro).cpu().numpy()
            pool_vectors = encode_indices(encoder, pool, pool_indices, micro).cpu().numpy()
        selected, audit = list(anchors), []
        targets = pool.y[pool_indices]
        for j, idx in enumerate(anchors):
            anchor = pool.items[idx]
            eligible = np.asarray([
                int(i) != idx and pool.items[int(i)][1] != anchor[1]
                and pool.items[int(i)][2] != anchor[2] for i in pool_indices
            ])
            candidates = np.flatnonzero(eligible & (targets != anchor[3]))
            if not len(candidates):
                continue
            similarities = pool_vectors[candidates] @ anchor_vectors[j]
            top = np.argsort(similarities)[-min(top_k, len(candidates)):]
            chosen = int(rng.choice(top))
            partner = int(pool_indices[candidates[chosen]])
            selected.append(partner)
            audit.append(dict(anchor=idx, negative=partner, similarity=float(similarities[chosen])))
        return list(dict.fromkeys(selected)), audit
    finally:
        encoder.model.train(was_training)


def direct_train_step(encoder,pool,indices,micro,temperature):
    """Recompute all embeddings with a graph and backpropagate batch loss."""
    encoder.model.train()
    z=encode_indices(encoder,pool,indices,micro)
    y=torch.as_tensor(pool.y[indices],device=z.device)
    loss=negative_only_supcon(z,y,temperature)
    loss.backward()
    return loss.item()


def gradient_diagnostics(named_parameters):
    """Summarize parameter gradients before clipping; zeros are not failures by themselves."""
    result = dict(total_tensors=0, missing_tensors=0, zero_tensors=0,
                  total_elements=0, zero_gradient_elements=0)
    for _, p in named_parameters:
        if not p.requires_grad:
            continue
        result['total_tensors'] += 1
        result['total_elements'] += p.numel()
        if p.grad is None:
            result['missing_tensors'] += 1
            continue
        zeros = p.grad.numel() - int(torch.count_nonzero(p.grad).item())
        result['zero_gradient_elements'] += zeros
        result['zero_tensors'] += int(zeros == p.grad.numel())
    return result


def gradient_cache_step(encoder,pool,indices,micro,temperature,cached=None):
    """Legacy name; cached embeddings are ignored and recomputed with gradients."""
    return direct_train_step(encoder,pool,indices,micro,temperature)


def _sample_rows(manifest,split,n,seed):
    rows=[r for r in manifest['rows'] if r['split']==split]
    if n and len(rows)>n:
        order=np.random.default_rng(seed).choice(len(rows),n,replace=False)
        rows=[rows[int(i)] for i in sorted(order)]
    return rows


def _csv(path,rows):
    if not rows:return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def evaluate(encoder,manifest,labels,output,step,full=False,micro=16,seed=0):
    """Re-fit threshold models on MLP tuples; choose safety margin on validation.

    Full evaluation uses all 2000 tuples. Test is opened only in full evaluation
    AFTER checkpoint selection. All accuracy is agreement with cached teacher
    answers. Fallback is simulated from that cache and makes no LLM API calls.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from per_tuple_threshold.prediction.model import ThresholdPredictor,TrainingConfig
    from .evaluation import fit_threshold,metrics,choose_margin
    encoder.model.eval()
    directory=output/('final' if full else 'periodic')/f'step_{step:06d}'
    directory.mkdir(parents=True,exist_ok=True)
    sizes=dict(ft=0 if full else 8,mlp=0 if full else 24,
               validation=0 if full else 12,test=0)
    sides=SPLITS if full else SPLITS[:-1]
    rows_by={s:_sample_rows(manifest,s,sizes[s],seed+SPLITS.index(s)) for s in sides}
    rows=[r for s in sides for r in rows_by[s]]
    predictions=[];decisions={method:{s:[] for s in sides} for method in ('per_query','tuple_mlp')}
    task_reports={};examples=[]
    for name,task in labels['tasks'].items():
        # Cached datasets may have different tuple coverage per predicate.
        # Restrict all computations to observed labels; never fabricate answers.
        task_rows_by = {s:[r for r in rows_by[s] if r['id'] in task['answers']] for s in sides}
        task_rows = [r for s in sides for r in task_rows_by[s]]
        base=manifest['bases'][name]
        keys=[(r['id'],base) for r in task_rows]
        qs=[base]*len(task_rows);docs=[r['text'] for r in task_rows]
        base_vectors=encoder.encode(qs,docs,micro).astype(np.float32)
        index={r['id']:i for i,r in enumerate(task_rows)}
        observations={}
        for side in sides:
            role='fit' if side in ('ft','mlp') else side
            variants=[q['text'] for q in task['queries'] if q['role']==role]
            requests=[(r,q) for r in task_rows_by[side] for q in variants if q in task['answers'][r['id']]]
            for start in range(0,len(requests),256):
                block=requests[start:start+256]
                z=encoder.encode([q for r,q in block],[r['text'] for r,q in block],micro)
                b=base_vectors[[index[r['id']] for r,q in block]]
                scores=np.clip(((b*z).sum(1)+1)/2,0,1)
                for (r,q),score in zip(block,scores):
                    a=task['answers'][r['id']]
                    observations[r['id'],q]=(float(score),int(a[base]==a[q]))
        fits=[q['text'] for q in task['queries'] if q['role']=='fit']
        train_rows=task_rows_by['mlp'];thresholds=[];reasons=[];pooled_s=[];pooled_y=[]
        for row in train_rows:
            values=[observations[row['id'],q] for q in fits if (row['id'],q) in observations]
            s,y=map(list,zip(*values));t,reason=fit_threshold(s,y)
            thresholds.append(t);reasons.append(reason);pooled_s.extend(s);pooled_y.extend(y)
        per_query,reason=fit_threshold(pooled_s,pooled_y)
        x=base_vectors[[index[r['id']] for r in train_rows]]
        target=np.asarray(thresholds);valid=np.isfinite(target)
        scaler=StandardScaler().fit(x)
        gate=None
        if valid.all() or not valid.any():accepted=np.full(len(task_rows),bool(valid.all()))
        else:
            gate=LogisticRegression(C=.1,max_iter=500,random_state=seed).fit(scaler.transform(x),valid.astype(int))
            accepted=gate.predict_proba(scaler.transform(base_vectors))[:,1]>=.5
        predicted=np.full(len(task_rows),math.inf)
        if valid.sum()>=6:
            predictor=ThresholdPredictor(x.shape[1],TrainingConfig(epochs=180,seed=seed))
            # This seeds torch internally; restore RNG to keep eval independent of training.
            rng_state=torch.get_rng_state()
            try:predictor.fit(x[valid],target[valid].astype(np.float32))
            finally:torch.set_rng_state(rng_state)
            raw=predictor.predict(base_vectors);predicted[accepted]=raw[accepted]
            if full:
                predictor.save(directory/f'{name}_threshold_mlp.pt',dict(
                    feature='normalized_query_document_concat_embedding',base=base,manifest=manifest['fingerprint'],
                    train_split='mlp',embedding_step=step))
        if full:
            np.savez_compressed(directory/f'{name}_validity_gate.npz',mean=scaler.mean_,scale=scaler.scale_,
                constant=np.asarray(int(valid.all()) if valid.all() or not valid.any() else -1),
                coef=gate.coef_ if gate is not None else np.empty(0),
                intercept=gate.intercept_ if gate is not None else np.empty(0))
        for i,r in enumerate(task_rows):
            predictions.append(dict(predicate=name,tuple_id=r['id'],split=r['split'],
                threshold=float(predicted[i]) if np.isfinite(predicted[i]) else 'ABSTAIN'))
        task_reports[name]=dict(calibration_tuples=len(train_rows),fit_variants=len(fits),
            valid_thresholds=int(valid.sum()),fit_reasons=dict(collections.Counter(reasons)),
            pooled_threshold=per_query if np.isfinite(per_query) else 'ABSTAIN')
        for side in sides:
            role='fit' if side in ('ft','mlp') else side
            variants=[q['text'] for q in task['queries'] if q['role']==role]
            for r in task_rows_by[side]:
                for q in variants:
                    if (r['id'],q) not in observations:
                        continue
                    score,match=observations[r['id'],q]
                    common=dict(predicate=name,tuple_id=r['id'],query=q,score=score,match=match,
                                cached_answer=task['answers'][r['id']][base],answer=task['answers'][r['id']][q])
                    decisions['tuple_mlp'][side].append(dict(common,threshold=predicted[index[r['id']]]))
                    decisions['per_query'][side].append(dict(common,threshold=per_query))
        print(f'eval step={step} full={full} {name} thresholds_valid={int(valid.sum())}/{len(valid)}',flush=True)
    results={};decision_rows=[];predicate_metrics=[]
    for method,by_side in decisions.items():
        val=by_side['validation']
        margin,guard=choose_margin([r['score'] for r in val],[r['threshold'] for r in val],
                                  [r['match'] for r in val],max_risk=.05)
        results[method]=dict(margin=margin if np.isfinite(margin) else 'ABSTAIN',guard=guard,splits={})
        for side,records in by_side.items():
            s=np.asarray([r['score'] for r in records]);t=np.asarray([r['threshold'] for r in records])
            y=np.asarray([r['match'] for r in records],bool);ids=[r['tuple_id'] for r in records]
            raw=s>=t;safe=s>=t+margin
            results[method]['splits'][side]=dict(raw=metrics(raw,y,ids if full else None),
                                                guarded=metrics(safe,y,ids if full else None))
            for predicate in manifest['bases']:
                take=np.asarray([r['predicate']==predicate for r in records])
                for policy,mask in (('raw',raw),('guarded',safe)):
                    predicate_metrics.append(dict(method=method,split=side,predicate=predicate,policy=policy,
                        **metrics(mask[take],y[take])))
            # Bound example output, select both correct and incorrect decisions.
            for state in ('correct_reuse','wrong_reuse','correct_fallback','unnecessary_fallback'):
                mask={'correct_reuse':safe&y,'wrong_reuse':safe&~y,
                      'correct_fallback':~safe&~y,'unnecessary_fallback':~safe&y}[state]
                example_ids=[]
                for predicate in manifest['bases']:
                    example_ids.extend([i for i in np.flatnonzero(mask) if records[int(i)]['predicate']==predicate][:2])
                for i in example_ids:
                    rec=records[int(i)];doc=next(r['text'] for r in rows_by[side] if r['id']==rec['tuple_id'])
                    examples.append(dict(**{**rec,'threshold':rec['threshold'] if np.isfinite(rec['threshold']) else 'ABSTAIN'},
                        method=method,split=side,case=state,document=doc,base=manifest['bases'][rec['predicate']]))
            if full:
                for rec,reuse,guarded in zip(records,raw,safe):
                    decision_rows.append(dict(**{**rec,'threshold':rec['threshold'] if np.isfinite(rec['threshold']) else 'ABSTAIN'},
                        method=method,split=side,reused=bool(reuse),guarded_reused=bool(guarded)))
    report=dict(step=step,full=full,manifest=manifest['fingerprint'],methods=results,tasks=task_reports,
        counts={s:len(r) for s,r in rows_by.items()},accuracy_reference='cached_LLM_answers_not_human_ground_truth',
        final_answer_agreement_assumes_cached_teacher_fallback=True,
        threshold_method='upstream_vCache_point_estimator_and_MLP_with_validity_gate',
        periodic_metrics_are_fixed_subset_estimates=not full,llm_api_calls=0)
    write_json(directory/'report.json',report);write_json(directory/'examples.json',examples)
    _csv(directory/'all_tuple_thresholds.csv',predictions)
    _csv(directory/'per_query_metrics.csv',predicate_metrics)
    if full:_csv(directory/'decisions.csv',decision_rows)
    print(json.dumps(dict(step=step,full=full,metrics=results)),flush=True)
    return report


def track_pairs(encoder,train,val,output,step,micro,seed):
    """Fixed cross-query AND cross-tuple positive and hard-negative examples."""
    path=output/'tracking_pairs.json'
    pools={'ft':train,'validation':val}
    if path.exists():pairs=read_json(path)
    else:
        rng=np.random.default_rng(seed+100);pairs=[]
        for side,pool in pools.items():
            ids=rng.choice(len(pool.items),min(512,len(pool.items)),replace=False)
            with torch.no_grad():
                z=encode_indices(encoder,pool,ids,micro).cpu().numpy()
            for j in range(min(32,len(ids))):
                anchor=int(ids[j]);a=pool.items[anchor]
                good=np.asarray([int(i)!=anchor and pool.items[int(i)][1]!=a[1] and pool.items[int(i)][2]!=a[2] for i in ids])
                for c in (0,1):
                    candidates=np.flatnonzero(good & ((pool.y[ids]==a[3]) == bool(c)))
                    if not len(candidates):continue
                    scores=z[candidates]@z[j]
                    k=int(candidates[np.argmax(scores)]) if not c else int(rng.choice(candidates))
                    pairs.append(dict(split=side,left=anchor,right=int(ids[k]),same_answer=bool(c),
                                      baseline_cosine=float(z[j]@z[k]),kind='random_positive' if c else 'baseline_hard_negative'))
        write_json(path,pairs)
    records=[]
    for side,pool in pools.items():
        block=[p for p in pairs if p['split']==side]
        ids=list(dict.fromkeys(i for p in block for i in (p['left'],p['right'])))
        with torch.no_grad():
            z=encode_indices(encoder,pool,ids,micro).cpu().numpy()
        index={v:i for i,v in enumerate(ids)}
        for p in block:
            cosine=float(z[index[p['left']]]@z[index[p['right']]])
            records.append(dict(**p,step=step,cosine=cosine,delta=cosine-p['baseline_cosine'],
                improved=(cosine-p['baseline_cosine'])*(1 if p['same_answer'] else -1)>0,
                left_endpoint=pool.describe(p['left']),right_endpoint=pool.describe(p['right'])))
    summary={}
    for side in pools:
        for same in (False,True):
            group=[r for r in records if r['split']==side and r['same_answer']==same]
            summary[f'{side}_{"positive" if same else "hard_negative"}']=dict(n=len(group),
                cosine_mean=float(np.mean([r['cosine'] for r in group])),
                delta_mean=float(np.mean([r['delta'] for r in group])),improved=sum(r['improved'] for r in group))
    write_json(output/'tracking'/f'step_{step:06d}.json',dict(summary=summary,examples=records))
    return summary

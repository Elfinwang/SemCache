"""Full Cartesian endpoint coverage, resumable epochs and validation stopping.

An epoch visits every (FT tuple, base-or-fit query, task) as an anchor once.
It does NOT enumerate the quadratic Cartesian product of endpoint pairs.
"""
from __future__ import annotations

from collections import Counter
import math

import numpy as np

from .data import digest, read_json, write_json
from .storage import artifact_dir


def finetune_conditional(manifest, labels, run, model_path, mode, device,
                         steps=120, batch_size=2, learning_rate=2e-5,
                         seed=0, max_length=256, encoder=None):
    """Base-conditioned ranking with a weaker same-query cross-tuple term.

    Validation uses different tuples and only fit-role queries. Query-only is
    an explicit ablation: document supervision cannot be represented by it.
    """
    import random
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, TaskType, get_peft_model
    from .encoder import JointEncoder

    output = artifact_dir(run) / "adapters" / mode
    settings = dict(manifest=manifest["fingerprint"], labels=digest(labels),
                    base=str(model_path), mode=mode, max_length=max_length,
                    steps=steps, batch_size=batch_size, learning_rate=learning_rate,
                    seed=seed, profile="conditional_ranking_same_query_v1")
    record = output / "training.json"
    if record.exists():
        if read_json(record)["settings"] != settings:
            raise ValueError("Adapter settings differ; use a fresh run")
        return output
    docs = {r["id"]: r["text"] for r in manifest["rows"]}
    tasks = labels["tasks"]
    def examples(split):
        rng = random.Random(seed + (0 if split == "ft" else 1))
        ids = [r["id"] for r in manifest["rows"] if r["split"] == split]
        triples, same_q = [], []
        for name, task in tasks.items():
            base = next(q["text"] for q in task["queries"] if q["role"] == "base")
            queries = [q["text"] for q in task["queries"] if q["role"] == "fit"]
            for d in ids:
                answer = task["answers"][d][base]
                pos = [q for q in queries if task["answers"][d][q] == answer]
                neg = [q for q in queries if task["answers"][d][q] != answer]
                if pos and neg:
                    triples.append((base,rng.choice(pos),rng.choice(neg),d))
            for q in [base,*queries]:
                by_answer = {v:[d for d in ids if task["answers"][d][q] == v] for v in (0,1)}
                for side in by_answer.values():
                    if len(side) > 1:
                        d1,d2 = rng.sample(side,2)
                        same_q.append((q,d1,d2,1))
                if by_answer[0] and by_answer[1]:
                    same_q.append((q,rng.choice(by_answer[0]),rng.choice(by_answer[1]),0))
        if not triples or not same_q:
            raise ValueError(f"{split}: missing conditional triples or same-query pairs")
        return triples,same_q
    training = examples("ft")
    validation = examples("validation")
    # Examples are ordered by base query. Sample across that order so model
    # selection covers all bases rather than only the first one.
    validation_triples = validation[0][::max(1, len(validation[0]) // 40)][:40]
    validation_pairs = validation[1][::max(1, len(validation[1]) // 40)][:40]
    rng = random.Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    owns = encoder is None
    encoder = encoder or JointEncoder(model_path, mode, device, max_length)
    encoder.mode = mode
    transformer = encoder.model[0].auto_model
    transformer.enable_input_require_grads()
    transformer.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    peft = get_peft_model(transformer,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,
        bias="none",task_type=TaskType.FEATURE_EXTRACTION,
        target_modules=["q_proj","k_proj","v_proj","o_proj"]))
    encoder.model[0].auto_model = peft
    params = [p for p in encoder.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params,lr=learning_rate)
    def sim(q1,d1,q2,d2):
        left = encoder.forward(q1,[docs[d] for d in d1])
        right = encoder.forward(q2,[docs[d] for d in d2])
        return ((left*right).sum(-1)+1)/2
    def loss_for(triples,pairs):
        base,pos,neg,doc = zip(*triples)
        score_pos = sim(base,doc,pos,doc)
        score_neg = sim(base,doc,neg,doc)
        rank = F.softplus(8*(score_neg-score_pos+.12)).mean()/8
        local = .25*((1-score_pos).square().mean()+F.relu(score_neg-.45).square().mean())
        q,d1,d2,y = zip(*pairs)
        score_doc = sim(q,d1,q,d2)
        target = torch.tensor(y,dtype=score_doc.dtype,device=device)
        auxiliary = (target*F.relu(.85-score_doc).square()
                     +(1-target)*F.relu(score_doc-.65).square()).mean()
        return (rank+local+(.2*auxiliary if mode != "query" else 0),
                dict(rank=float(rank.detach()),local=float(local.detach()),
                     same_query=float(auxiliary.detach())))
    output.mkdir(parents=True,exist_ok=True)
    history=[]; best=float("inf")
    for step in range(1,steps+1):
        encoder.model.train()
        block_t = rng.choices(training[0],k=batch_size)
        positive = [p for p in training[1] if p[3]]
        negative = [p for p in training[1] if not p[3]]
        block_d = [rng.choice(positive),rng.choice(negative)] if positive and negative else rng.choices(training[1],k=2)
        loss,components = loss_for(block_t,block_d)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.)
        optimizer.step()
        if step % 100 == 0 or step == steps:
            encoder.model.eval()
            with torch.no_grad():
                val,_ = loss_for(validation_triples,validation_pairs)
            score = float(val)
            if score < best:
                best = score
                peft.save_pretrained(output)
            history.append(dict(step=step,validation=score,training=float(loss.detach()),**components))
            print(mode,history[-1],flush=True)
    write_json(record,dict(settings=settings,history=history,
        supervision="base_conditional_ranking_plus_same_query_cross_tuple",
        train_triples=len(training[0]),train_same_query_pairs=len(training[1]),
        validation_triples=len(validation[0]),validation_same_query_pairs=len(validation[1])))
    encoder.model[0].auto_model = peft.unload()
    if owns:
        encoder.close()
    return output


def coverage_pairs(manifest, labels, seed, base_local=False):
    """Cover all train endpoints, prioritising same-tuple query changes."""
    rng = np.random.default_rng(seed)
    ids = [r["id"] for r in manifest["rows"] if r["split"] == "ft"]
    if len(ids) < 2:
        raise ValueError("Need at least two FT tuples")
    pairs = []
    for name, task in labels["tasks"].items():
        queries = [q["text"] for q in task["queries"] if q["role"] in {"base", "fit"}]
        base = next(q["text"] for q in task["queries"] if q["role"] == "base")
        if len(queries) < 2:
            raise ValueError("Need base and fit queries")
        for d in ids:
            if base_local:
                # Every comparison has the serving-time anchor (base, d).
                # Balance agree/disagree within each tuple where possible.
                candidates = [q for q in queries if q != base]
                by_label = {label: [q for q in candidates if
                    int(task["answers"][d][q] == task["answers"][d][base]) == label]
                    for label in (0, 1)}
                for i in range(len(candidates)):
                    wanted = i % 2
                    pool = by_label[wanted] or by_label[1-wanted]
                    q = pool[int(rng.integers(len(pool)))]
                    pairs.append(dict(task=name, d1=d, q1=base, d2=d, q2=q, kind=0,
                        target=int(task["answers"][d][base] == task["answers"][d][q])))
                continue
            for q in queries:
                wanted = (len(pairs) % 2) ^ task["answers"][d][q]
                candidates = [v for v in queries if v != q and task["answers"][d][v] == wanted]
                if not candidates:
                    candidates = [v for v in queries if v != q]
                d2, q2, kind = d, candidates[int(rng.integers(len(candidates)))], 0
                if rng.random() < .2:
                    while d2 == d:
                        d2 = ids[int(rng.integers(len(ids)))]
                    q2, kind = queries[int(rng.integers(len(queries)))], 2
                pairs.append(dict(task=name, d1=d, q1=q, d2=d2, q2=q2, kind=kind,
                    target=int(task["answers"][d][q] == task["answers"][d2][q2])))
    order = rng.permutation(len(pairs))
    return [pairs[i] for i in order]


def finetune_coverage(manifest, labels, run, model_path, mode, device, batch_size=4,
                      learning_rate=2e-5, seed=0, max_length=256, encoder=None,
                      max_epochs=8, patience=2, min_delta=1e-4, validation_pairs=1024,
                      base_local=False):
    """Select completed-epoch checkpoints; refuse evaluation if not plateaued.

    Plateau means no validation-MSE improvement >= min_delta for `patience`
    completed epochs, not a claim of mathematical/global convergence.
    Restarting continues the last completed epoch using resume.pt.
    """
    import torch
    from peft import (LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict,
                      set_peft_model_state_dict)
    from .encoder import JointEncoder, endpoint_pairs

    if not base_local and not math.isclose(manifest["config"]["fractions"][0], .2):
        raise ValueError("Full coverage profile requires a 20% FT split")
    for task in labels["tasks"].values():
        if sum(q["role"] == "fit" for q in task["queries"]) < (2 if base_local else 50):
            raise ValueError("Full coverage profile requires >=50 FIT variants per task")
    output = artifact_dir(run) / "adapters" / mode
    settings = dict(manifest=manifest["fingerprint"], labels=digest(labels), base=str(model_path),
        mode=mode, batch_size=batch_size, learning_rate=learning_rate, seed=seed,
        max_length=max_length, max_epochs=max_epochs, patience=patience,
        min_delta=min_delta, validation_pairs=validation_pairs,
        profile="base_local_v1" if base_local else "full_cartesian_coverage_v6")
    record_path, resume_path = output / "training.json", output / "resume.pt"
    if record_path.exists():
        record = read_json(record_path)
        if record["settings"] != settings:
            raise ValueError("Training configuration changed; choose a fresh run")
        if record.get("converged"):
            return output
        if record.get("stop_reason") == "max_epochs_without_plateau":
            raise RuntimeError("Epoch budget exhausted without plateau; inspect training.json, do not evaluate")
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    owns_encoder = encoder is None
    encoder = encoder or JointEncoder(model_path, mode, device, max_length)
    encoder.mode = mode
    transformer = encoder.model[0].auto_model
    transformer.enable_input_require_grads()
    transformer.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft = get_peft_model(transformer, LoraConfig(r=16, lora_alpha=32, lora_dropout=.05,
        bias="none", task_type=TaskType.FEATURE_EXTRACTION,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    encoder.model[0].auto_model = peft
    parameters = [p for p in encoder.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=0)
    documents = {r["id"]: r["text"] for r in manifest["rows"]}
    if base_local:
        validation_manifest = dict(manifest, rows=[dict(r, split="ft") for r in manifest["rows"]
                                                   if r["split"] == "validation"])
        validation = coverage_pairs(validation_manifest, labels, seed+1, base_local=True)
        validation = validation[:validation_pairs]
    else:
        validation = endpoint_pairs(manifest, labels, "validation", validation_pairs, seed+1)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "validation_pairs.json", validation)

    def loss_for(block):
        left = encoder.forward([p["q1"] for p in block], [documents[p["d1"]] for p in block])
        right = encoder.forward([p["q2"] for p in block], [documents[p["d2"]] for p in block])
        target = torch.tensor([p["target"] for p in block], device=device, dtype=torch.float32)
        return ((((left*right).sum(-1).clamp(-1,1)+1)/2)-target).square().mean()

    def validate():
        encoder.model.eval()
        total = 0.
        with torch.no_grad():
            for start in range(0, len(validation), batch_size):
                block = validation[start:start+batch_size]
                total += float(loss_for(block))*len(block)
        return total / len(validation)

    start_epoch, best, best_epoch, stale, steps = 0, math.inf, 0, 0, 0
    history = []
    if resume_path.exists():
        saved = torch.load(resume_path, map_location=device, weights_only=True)
        if saved["settings"] != settings:
            raise ValueError("Resume checkpoint configuration mismatch")
        set_peft_model_state_dict(peft, saved["adapter"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start_epoch, best, best_epoch, stale, steps = [saved[k] for k in ("epoch", "best", "best_epoch", "stale", "steps")]
        history = saved["history"]
    else:
        history.append(dict(epoch=0, validation_mse=validate(), eligible_checkpoint=False))
    converged = False
    for epoch in range(start_epoch, max_epochs):
        torch.manual_seed(seed+epoch)
        pairs = coverage_pairs(manifest, labels, seed+epoch, base_local=base_local)
        write_json(output / f"pairs_epoch_{epoch+1}.json", pairs)
        encoder.model.train()
        total = 0.
        for start in range(0, len(pairs), batch_size):
            block = pairs[start:start+batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(block)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.)
            optimizer.step()
            steps += 1
            total += float(loss.detach())*len(block)
            if steps % 100 == 0:
                print(f"{mode}: epoch={epoch+1}, anchors={min(start+batch_size,len(pairs))}/{len(pairs)}, step={steps}, loss={float(loss.detach()):.5f}", flush=True)
        val = validate()
        scheduler.step(val)
        improved = val < best-min_delta
        stale = 0 if improved else stale+1
        if improved:
            best, best_epoch = val, epoch+1
            peft.save_pretrained(output)
        history.append(dict(epoch=epoch+1, step=steps, training_mse=total/len(pairs), validation_mse=val,
            anchors=len(pairs), targets=dict(Counter(p["target"] for p in pairs)),
            ft_tuples=len({p["d1"] for p in pairs}), learning_rate=optimizer.param_groups[0]["lr"]))
        converged = stale >= patience
        stop = "validation_plateau" if converged else ("max_epochs_without_plateau" if epoch+1 == max_epochs else "training")
        temporary = resume_path.with_suffix(".tmp")
        torch.save(dict(settings=settings, adapter=get_peft_model_state_dict(peft), optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(), epoch=epoch+1, best=best, best_epoch=best_epoch,
            stale=stale, steps=steps, history=history), temporary)
        temporary.replace(resume_path)
        write_json(record_path, dict(settings=settings, history=history, best_epoch=best_epoch,
            converged=converged, stop_reason=stop, optimizer_steps=steps,
            ft_pool_tuples=manifest["counts"]["ft"], sampled_ft_tuples=manifest["counts"]["ft"],
            sampled_ft_fraction=manifest["counts"]["ft"]/len(manifest["rows"]),
            endpoint_coverage="every FT tuple x every base/fit query x every task per completed epoch",
            supervision="base_anchored_same_tuple_answer_match" if base_local else "individual_endpoint_answer_equality",
            checkpoint_selection="completed_epochs_validation_MSE"))
        print(f"{mode}: epoch={epoch+1} complete, val={val:.5f}, best={best:.5f}, stop={stop}", flush=True)
        if converged:
            break
    encoder.model[0].auto_model = peft.unload()
    del optimizer, scheduler, parameters, peft, transformer
    if owns_encoder:
        encoder.close()
    if not converged:
        raise RuntimeError("No validation plateau within epoch budget; saved checkpoint, evaluation blocked")
    return output

"""Mini-batch supervised contrastive embedding fine-tuning."""
from __future__ import annotations

import math

import numpy as np

from .data import digest, read_json, write_json
from .storage import artifact_dir


def finetune_supcon(manifest, labels, run, model_path, mode, device,
                    steps=600, batch_size=256, micro=16, learning_rate=0.0005,
                    seed=0, max_length=256, encoder=None,
                    momentum=.9, weight_decay=.01, temperature=.07,
                    mine_pool=1024, mine_every=1, hard_anchors=16,
                    hard_top_k=3, eval_every=100):
    """Train on shuffled mini-batches of labeled requests with hard mining.

    The validation batch is fixed for meaningful checkpoint comparisons.
    Evaluation never supplies endpoints for training or mining.
    """
    import torch
    from .encoder import JointEncoder
    from .supcon import (Endpoints, answer_pair_masks, encode_indices, direct_train_step, gradient_diagnostics,
                         make_optimizer, mine_current_batch, negative_only_supcon)
    from types import SimpleNamespace

    if min(steps, batch_size, micro, mine_pool, mine_every, hard_top_k, eval_every) <= 0:
        raise ValueError('training, mining, and evaluation sizes must be positive')
    if hard_anchors < 0 or temperature <= 0 or learning_rate <= 0:
        raise ValueError('invalid mining, temperature, or learning rate')
    if not 0 <= momentum < 1 or weight_decay < 0:
        raise ValueError('invalid optimizer settings')
    if labels.get('manifest') != manifest['fingerprint']:
        raise ValueError('Labels do not belong to this manifest')
    output = artifact_dir(run) / 'adapters' / mode
    settings = dict(manifest=manifest['fingerprint'], labels=digest(labels), base=str(model_path),
                    mode=mode, max_length=max_length, steps=steps, batch_size=batch_size,
                    micro=micro, learning_rate=learning_rate, seed=seed,
                    profile='negative_only_supcon_v1', optimizer='sgd', finetuning='full',
                    momentum=momentum, weight_decay=weight_decay, temperature=temperature,
                    mine_pool=mine_pool, mine_every=1, hard_anchors='all',
                    pair_balance='none',
                    missing_mined_partner='skip missing negative and retain anchor',
                    hard_top_k=hard_top_k, eval_every=eval_every,
                    checkpoint_selection='validation_cosine_gap_v1')
    record = output / 'training.json'
    if record.exists():
        if read_json(record)['settings'] != settings:
            raise ValueError('Adapter settings differ; use a fresh run')
        return output
    if (output / 'modules.json').exists() or (output / 'adapter_config.json').exists():
        raise FileExistsError('Incomplete or incompatible checkpoint exists; choose a fresh run')
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(seed)
    train = Endpoints(manifest, labels, 'ft')
    validation = Endpoints(manifest, labels, 'validation')
    # Fixed, balanced validation endpoints make loss comparable across steps.
    n = min(128, *(len(group) for group in validation.classes))
    validation_ids = np.concatenate([rng.choice(group, n, replace=False)
                                     for group in validation.classes]).tolist()
    owns = encoder is None
    encoder = encoder or JointEncoder(model_path, mode, device, max_length, model_dtype=torch.float32)
    encoder.mode = mode
    encoder.model.float()
    base = encoder.model[0].auto_model
    if hasattr(base.config, 'use_cache'):
        base.config.use_cache = False
    if hasattr(base, 'gradient_checkpointing_disable'):
        base.gradient_checkpointing_disable()
    for p in encoder.model.parameters():
        p.requires_grad_(True)
    params = list(encoder.model.parameters())
    opt = make_optimizer(params, SimpleNamespace(lr=learning_rate,
                                                 momentum=momentum, weight_decay=weight_decay))
    warmup = max(1, int(steps * .05))
    def lr_factor(index):
        if index < warmup:
            return (index + 1) / warmup
        progress = (index - warmup + 1) / (steps - warmup + 1)
        return .5 * (1 + math.cos(math.pi * min(1., progress)))
    # The first SGD step receives a non-zero warmup learning rate.
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    output.mkdir(parents=True, exist_ok=True)

    def validate():
        encoder.model.eval()
        with torch.no_grad():
            z = encode_indices(encoder, validation, validation_ids, micro)
        y = torch.as_tensor(validation.y[validation_ids], device=z.device)
        loss = float(negative_only_supcon(z, y, temperature))
        similarity = z.float() @ z.float().T
        positive, negative = answer_pair_masks(y)
        gap = float(similarity[positive].mean() - similarity[negative].mean())
        if not math.isfinite(loss) or not math.isfinite(gap):
            raise RuntimeError('Non-finite validation metrics')
        return loss, gap

    best, best_gap = validate()
    best_step = 0
    encoder.model.save_pretrained(str(output))
    history = [dict(step=0, validation_loss=best, validation_cosine_gap=best_gap)]
    write_json(output / 'training_progress.json', dict(settings=settings, history=history,
                                                       best_step=best_step, complete=False))
    order, offset = rng.permutation(len(train.items)), 0
    audit = []
    for step in range(1, steps + 1):
        if offset >= len(order):
            order, offset = rng.permutation(len(train.items)), 0
        anchors = order[offset:offset + batch_size]
        offset += len(anchors)
        indices, mined = mine_current_batch(encoder, train, anchors, rng, micro,
                                             mine_pool=mine_pool, top_k=hard_top_k)
        opt.zero_grad(set_to_none=True)
        loss = direct_train_step(encoder, train, indices, micro, temperature)
        diagnostics = gradient_diagnostics(encoder.model.named_parameters()) if step % eval_every == 0 or step == steps else None
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.))
        if not math.isfinite(loss) or not math.isfinite(norm):
            raise RuntimeError('Non-finite SupCon loss or gradient')
        step_lr = opt.param_groups[0]['lr']
        opt.step()
        scheduler.step()
        if len(audit) < 100:
            audit.extend(dict(step=step, anchor=train.describe(p['anchor']),
                              negative=train.describe(p['negative']), similarity=p['similarity'])
                         for p in mined[:min(4, 100-len(audit))])
        if step % eval_every == 0 or step == steps:
            val, gap = validate()
            if gap > best_gap or (gap == best_gap and val < best):
                best, best_gap, best_step = val, gap, step
                encoder.model.save_pretrained(str(output))
            history.append(dict(step=step, training_loss=loss, validation_loss=val, validation_cosine_gap=gap,
                                anchors=len(anchors), batch_endpoints=len(indices),
                                hard_negatives=len(mined), hard_negatives_skipped=len(anchors)-len(mined), grad_norm=norm,
                                gradient_diagnostics=diagnostics,
                                learning_rate=step_lr))
            write_json(output / 'training_progress.json', dict(settings=settings, history=history,
                best_step=best_step, complete=False))
            print(f'{mode}: step={step}/{steps}, train={loss:.5f}, validation={val:.5f}, gap={gap:.5f}', flush=True)
    write_json(output / 'hard_negative_examples.json', audit)
    write_json(record, dict(settings=settings, history=history, best_step=best_step,
                            validation_endpoints=len(validation_ids),
                            checkpoint_selection='maximum_fixed_balanced_validation_cosine_gap_then_loss',
                            trainable_parameters=sum(p.numel() for p in params)))
    write_json(output / 'training_progress.json', dict(settings=settings, history=history,
                                                       best_step=best_step, complete=True))
    if owns:
        encoder.close()
    return output

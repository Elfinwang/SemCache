"""Full-parameter supervised-contrastive fine-tuning with SGD."""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from per_tuple_threshold.joint.data import read_json, write_json
from per_tuple_threshold.joint.encoder import JointEncoder
from per_tuple_threshold.joint.supcon import (Endpoints, answer_pair_masks, encode_indices,
    direct_train_step, gradient_diagnostics, mine_current_batch, negative_only_supcon)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Directory containing manifest.json and labels.json")
    parser.add_argument("--model", type=Path, required=True, help="Local Sentence Transformer model directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256, help="Number of anchors per step")
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--mine-pool", type=int, default=1024)
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--resume-step", type=int, default=0)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.micro_batch_size, args.eval_every, args.save_every, args.mine_pool) <= 0:
        parser.error("epoch, batch, mining, evaluation and save sizes must be positive")
    if args.resume_step < 0 or not math.isfinite(args.temperature) or args.temperature <= 0 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning rate and temperature must be positive, and resume step non-negative")
    OUT, MODEL, DEVICE = args.run, args.model, args.device
    RESUME_STEP, TEMPERATURE = args.resume_step, args.temperature
    ACTIVATION_CHECKPOINTING = args.activation_checkpointing
    SEED, BATCH, MICRO = args.seed, args.batch_size, args.micro_batch_size
    EVAL, SAVE, REUSE_EVAL, EPOCHS = args.eval_every, args.save_every, args.save_every, args.epochs
    if not RESUME_STEP and (OUT/'steps.jsonl').exists():
        raise FileExistsError('Run already contains a training log; use a new directory')
    if RESUME_STEP:
        log_path = OUT/'steps.jsonl'
        if not log_path.exists():
            raise FileNotFoundError('Resume requires the original training log')
        with log_path.open(encoding='utf-8') as stream:
            logged_steps = [json.loads(line)['step'] for line in stream if line.strip()]
        if not logged_steps or logged_steps[-1] != RESUME_STEP:
            raise ValueError('The last logged step must equal --resume-step; use a new run to avoid overwriting history')
        previous = read_json(OUT/'settings.json')
        expected = dict(model=str(MODEL), seed=SEED, epochs=EPOCHS, anchors=BATCH, micro=MICRO,
                        temperature=TEMPERATURE, eval_every=EVAL, save_every=SAVE,
                        mine_pool=args.mine_pool, lr=args.learning_rate,
                        activation_checkpointing=ACTIVATION_CHECKPOINTING)
        mismatches = [key for key, value in expected.items() if previous.get(key) != value]
        if mismatches:
            raise ValueError(f'Resume settings differ: {", ".join(mismatches)}')
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    rng = np.random.default_rng(SEED)
    manifest = read_json(OUT/'manifest.json')
    labels = read_json(OUT/'labels.json')
    if labels.get('manifest') != manifest.get('fingerprint'):
        raise ValueError('Labels do not match the manifest')
    train = Endpoints(manifest, labels, 'ft')
    validation = Endpoints(manifest, labels, 'validation')
    test = Endpoints(manifest, labels, 'test')
    fixed = {}
    for name,pool in [('validation',validation),('test',test)]:
        n = min(128, *(len(c) for c in pool.classes))
        fixed[name] = np.concatenate([rng.choice(c,n,replace=False) for c in pool.classes])

    model_to_load = OUT/'checkpoints'/f'step_{RESUME_STEP:06d}' if RESUME_STEP else MODEL
    encoder = JointEncoder(model_to_load,'concat',DEVICE,256,model_dtype=torch.float32)
    # Full fine-tuning in FP32 avoids losing small updates to BF16 parameter rounding.
    encoder.model.float()
    base = encoder.model[0].auto_model
    if ACTIVATION_CHECKPOINTING:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    elif hasattr(base, 'gradient_checkpointing_disable'):
        base.gradient_checkpointing_disable()
    for p in encoder.model.parameters():
        p.requires_grad_(True)
    params = list(encoder.model.parameters())
    assert params and all(p.requires_grad for p in params)
    optimizer_name = 'sgd'
    opt = torch.optim.SGD(params, lr=args.learning_rate, momentum=.9, weight_decay=.01)
    order = rng.permutation(len(train.items))
    steps_per_epoch = math.ceil(len(order)/BATCH)
    steps = EPOCHS * steps_per_epoch
    warmup = max(1,int(steps*.05))
    def factor(i):
        if i < warmup: return (i+1)/warmup
        return .5*(1+math.cos(math.pi*min(1.,(i-warmup+1)/(steps-warmup+1))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt,factor)
    if RESUME_STEP:
        state = torch.load(OUT/'checkpoints'/f'step_{RESUME_STEP:06d}'/'training_state.pt',
                           map_location='cpu', weights_only=False)
        if state['step'] != RESUME_STEP or not 0 < RESUME_STEP < steps:
            raise ValueError('invalid continuation checkpoint')
        opt.load_state_dict(state['optimizer'])
        rng.bit_generator.state = state['numpy_rng']
        torch.set_rng_state(state['torch_rng'])
        if torch.cuda.is_available() and state.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        order = state['order']
        scheduler.load_state_dict(state['scheduler'])
    settings = dict(model=str(MODEL), seed=SEED, epochs=EPOCHS, steps=steps, steps_per_epoch=steps_per_epoch, anchors=BATCH, micro=MICRO,
                    temperature=TEMPERATURE, activation_checkpointing=ACTIVATION_CHECKPOINTING, eval_every=EVAL, save_every=SAVE, reuse_eval_every=REUSE_EVAL, train_requests=len(order),
                    optimizer=optimizer_name, lr=args.learning_rate, weight_decay=.01, finetuning='full',
                    trainable_parameters=sum(p.numel() for p in params),
                    total_parameters=sum(p.numel() for p in encoder.model.parameters()),
                    parameter_dtype='float32',
                    batch_sampling='natural anchors and candidate pool; no class rebalancing',
                    hard_anchors='all', hard_negative_top_k=1, mine_pool=args.mine_pool, mine_every=1,
                    missing_mined_partner='skip missing negative and retain anchor',
                    best='maximum validation cosine gap; validation loss breaks ties',
                    periodic_test='report only; never used for selection')
    if RESUME_STEP:
        settings['continuation'] = f'resumed from full checkpoint at step {RESUME_STEP}'
    write_json(OUT/'settings.json',settings)
    print(json.dumps(settings),flush=True)

    def measure(pool,ids):
        encoder.model.eval()
        with torch.no_grad():
            z=encode_indices(encoder,pool,ids,MICRO)
        y=torch.as_tensor(pool.y[ids],device=z.device)
        loss=float(negative_only_supcon(z,y,TEMPERATURE))
        sim=z.float()@z.float().T
        pos,neg=answer_pair_masks(y)
        return loss,float(sim[pos].mean()-sim[neg].mean())

    best_gap,best_loss,best_step=-math.inf,math.inf,None
    pair_total=state['pair_total'] if RESUME_STEP else np.zeros(3,dtype=np.int64)
    if RESUME_STEP and (OUT/'best.json').exists():
        best = read_json(OUT/'best.json')
        best_gap,best_loss,best_step=best['validation_cosine_gap'],best['validation_loss'],best['step']
    log=OUT/'steps.jsonl'
    if log.exists() and not RESUME_STEP: raise FileExistsError(log)
    for step in range(RESUME_STEP + 1 if RESUME_STEP else 0,steps+1):
        row={'step':step}
        if step:
            epoch_step = (step - 1) % steps_per_epoch
            if epoch_step == 0 and step > 1:
                order = rng.permutation(len(train.items))
            anchors=order[epoch_step*BATCH:(epoch_step+1)*BATCH]
            indices,mined=mine_current_batch(encoder,train,anchors,rng,MICRO,
                                              mine_pool=args.mine_pool,top_k=1)
            y=int(train.y[indices].sum());n=len(indices)-y
            pair=np.array([y*(y-1)//2,y*n,n*(n-1)//2],dtype=np.int64)
            pair_total+=pair
            opt.zero_grad(set_to_none=True)
            loss=direct_train_step(encoder,train,indices,MICRO,TEMPERATURE)
            if step == 1 or step % EVAL == 0:
                row['gradient_diagnostics']=gradient_diagnostics(encoder.model.named_parameters())
            norm=float(torch.nn.utils.clip_grad_norm_(params,1.))
            if not math.isfinite(loss) or not math.isfinite(norm): raise RuntimeError('nonfinite loss or gradient')
            lr=opt.param_groups[0]['lr'];opt.step();scheduler.step()
            row.update(training_loss=loss,anchors=len(anchors),batch_endpoints=len(indices),
                       batch_yes=y,batch_no=n,pairs=pair.tolist(),hard_negatives=len(mined),
                       hard_negatives_skipped=len(anchors)-len(mined),
                       learning_rate=lr,grad_norm=norm)
        save = step % SAVE == 0 or step == steps
        if step % EVAL == 0 or save:
            val,gap=measure(validation,fixed['validation'])
            test_loss,test_gap=measure(test,fixed['test'])
            row.update(validation_loss=val,validation_cosine_gap=gap,test_loss=test_loss,test_cosine_gap=test_gap)
        if save:
            ckpt=OUT/'checkpoints'/f'step_{step:06d}'
            ckpt.mkdir(parents=True,exist_ok=False)
            encoder.model.save_pretrained(str(ckpt))
            torch.save(dict(step=step,optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
                            numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                            order=order,pair_total=pair_total),ckpt/'training_state.pt')
            if gap>best_gap or (gap==best_gap and val<best_loss):
                best_gap,best_loss,best_step=gap,val,step
                write_json(OUT/'best.json',dict(step=step,validation_cosine_gap=gap,validation_loss=val))
        with log.open('a') as f: f.write(json.dumps(row)+'\n')
        if step % EVAL == 0 or save:
            print(json.dumps(row),flush=True)
        if step and step % REUSE_EVAL == 0:
            (OUT/'checkpoints'/f'step_{step:06d}'/'READY').write_text('ready\n')
        write_json(OUT/'status.json',dict(step=step,steps=steps,best_step=best_step,
            cumulative_pair_counts=pair_total.tolist(),
            cumulative_pair_fractions=(pair_total/pair_total.sum()).tolist() if pair_total.sum() else None,
            complete=step==steps))


if __name__ == "__main__":
    main()

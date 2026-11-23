"""Bounded SFT experiment with fixed before/after scenarios; existing trainers are untouched."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import unicodedata

import torch
import torch.nn.functional as F

from .data import SFTDataset, load_sft_jsonl, special_ids
from .model import GPT, ModelConfig
from .persona import PERSONA_SYSTEM
from .tokenizer import load_tokenizer
from .chat import build_prompt


def collate(items, indices):
    length = max(len(items[i][0]) for i in indices)
    x = torch.zeros((len(indices), length), dtype=torch.long)
    y = torch.full_like(x, -100)
    for b, i in enumerate(indices):
        ids, labels = items[i]
        x[b, :len(ids)] = torch.tensor(ids)
        y[b, :len(labels)-1] = torch.tensor(labels[1:])
    return x, y


def mask_to_last_answer(items, assistant_id):
    for ids, labels in items:
        last = max(i for i, token in enumerate(ids) if token == assistant_id)
        labels[:last+1] = [-100] * (last+1)


def build_entity_weights(ds, rows, tok, sid, factor):
    if len(ds.items)!=len(rows):
        raise ValueError('Dataset filtering changed row alignment')
    weights=[]
    for (ids,labels),row in zip(ds.items,rows):
        w=[1.0 if label!=-100 else 0.0 for label in labels]
        entity=row.get('answer_entity')
        if entity:
            answer=row['messages'][-1]['content'].strip()
            if answer.count(entity)!=1:raise ValueError('Entity must occur exactly once in final answer')
            start=answer.index(entity);end=start+len(entity)
            enc=tok.encode(answer,add_special_tokens=False)
            offset=max(i for i,v in enumerate(ids) if v==sid['<|assistant|>'])+1
            if ids[offset:offset+len(enc.ids)]!=enc.ids:raise ValueError('Final answer token alignment mismatch')
            found=False
            for j,(a,b) in enumerate(enc.offsets):
                if b>start and a<end:
                    if labels[offset+j]==-100:raise ValueError('Entity not supervised')
                    w[offset+j]=factor;found=True
            if not found:raise ValueError('No entity tokens matched')
        weights.append(w)
    return weights


def collate_weighted(items, indices, weights):
    x,y=collate(items,indices);w=torch.zeros_like(y,dtype=torch.float32)
    for b,i in enumerate(indices):
        nxt=weights[i][1:]
        w[b,:len(nxt)]=torch.tensor(nxt,dtype=torch.float32)
    w.masked_fill_(y==-100,0)
    return x,y,w


def weighted_ce(logits,labels,weights):
    losses=F.cross_entropy(logits.float().reshape(-1,logits.size(-1)),labels.reshape(-1),ignore_index=-100,reduction='none').view_as(weights)
    return (losses*weights).sum()/weights.sum().clamp_min(1)


def anchor_kl(student,teacher,mask):
    if not bool(mask.any()):return student.sum()*0
    return F.kl_div(F.log_softmax(student[mask].float(),dim=-1),
                    F.softmax(teacher[mask].detach().float(),dim=-1),reduction='batchmean')


def take_indices(order, cursor, size, count, rng):
    picks = []
    while len(picks) < count:
        if cursor >= len(order):
            order = list(range(size)); rng.shuffle(order); cursor = 0
        take = min(count-len(picks), len(order)-cursor)
        picks.extend(order[cursor:cursor+take]); cursor += take
    return order, cursor, picks


def save_checkpoint(path, model, opt, step, best_val, order, cursor, rng, args):
    path = Path(path)
    state = {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
             "optimizer": opt.state_dict(), "step": step, "best_val": best_val,
             "order": order, "cursor": cursor, "python_rng": rng.getstate(),
             "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
             "args": args, "config": model.cfg.__dict__ if hasattr(model, "cfg") else None}
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, tmp); os.replace(tmp, path)


@torch.no_grad()
def evaluate(model, ds, device, batch_size=2, weights=None):
    model.eval(); total, tokens = 0.0, 0
    for offset in range(0, len(ds), batch_size):
        indices=list(range(offset,min(offset+batch_size,len(ds))))
        x,y,w=collate_weighted(ds.items,indices,weights) if weights is not None else (*collate(ds.items,indices),None)
        x, y = x.to(device), y.to(device)
        count = float(w.sum()) if w is not None else int((y != -100).sum())
        if not count:
            continue
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            if w is None:
                _,loss=model(x,y)
            else:
                logits,_=model(x);loss=weighted_ce(logits,y,w.to(device))
        total += loss.item() * count; tokens += count
    if not tokens:
        raise ValueError('No supervised validation tokens')
    return total/tokens


@torch.no_grad()
def answer_scenarios(model, tok, sid, cases, device):
    model.eval(); answers = []
    for case in cases:
        ids = build_prompt(tok, sid, case['history'], PERSONA_SYSTEM)
        out = torch.tensor([ids], device=device)
        generated = []
        for _ in range(80):
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                logits, _ = model(out[:, -512:])
            tid = int(logits[0, -1].argmax())
            if tid in (sid['<|sep|>'], sid['<|eos|>']):
                break
            generated.append(tid)
            out = torch.cat([out, torch.tensor([[tid]], device=device)], dim=1)
        answers.append({**case, 'answer': tok.decode(generated, skip_special_tokens=True),
                        'generated_tokens': len(generated), 'hit_token_limit': len(generated) == 80})
    return answers


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def find_scenario_overlaps(cases, paths):
    def key(history):
        return tuple((role, ''.join(unicodedata.normalize('NFKC',text).split())) for role,text in history)
    wanted={key(case['history']) for case in cases}
    overlaps=[]
    for path in paths:
        with Path(path).open(encoding='utf-8') as source:
            for line_no,line in enumerate(source,1):
                if not line.strip():continue
                row=json.loads(line); history=[]
                for m in row.get('messages',[]):
                    if m.get('role') not in ('user','assistant'):continue
                    if m['role']=='assistant' and key(history) in wanted:
                        overlaps.append({'source':str(path),'line':line_no})
                    history.append((m['role'],m.get('content') or ''))
    return overlaps


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out-dir', default='runs/trial_20261103')
    ap.add_argument('--init', default='runs/sft26/best.pt')
    ap.add_argument('--steps', type=int, default=1000)
    ap.add_argument('--micro-batch', type=int, default=2)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-6)
    ap.add_argument('--seed', type=int, default=20261103)
    ap.add_argument('--train-data', default='data/persona/optimized_v1/train.jsonl')
    ap.add_argument('--valid-data', default='data/persona/optimized_v1/valid.jsonl')
    ap.add_argument('--scenarios', default='data/persona/trial_scenarios_20261103.json')
    ap.add_argument('--min-lr', type=float, default=5e-7)
    ap.add_argument('--last-answer-only', action='store_true')
    ap.add_argument('--compare-checkpoint', default=None)
    ap.add_argument('--entity-weight', type=float, default=1.0)
    ap.add_argument('--anchor-weight', type=float, default=0.0)
    args = ap.parse_args()
    out = Path(args.out_dir)
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}')
    if min(args.steps, args.micro_batch, args.grad_accum) < 1:
        raise ValueError('Positive steps and batch sizes required')
    if args.entity_weight<1 or args.anchor_weight<0:raise ValueError('Invalid objective weights')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rng = random.Random(args.seed); torch.manual_seed(args.seed)
    tok = load_tokenizer('data/tokenizer/char16k.json'); sid = special_ids(tok)
    cases_path = Path(args.scenarios)
    cases = json.loads(cases_path.read_text(encoding='utf-8'))
    overlaps=find_scenario_overlaps(cases,Path('data/persona').rglob('*.jsonl'))
    if overlaps:
        raise ValueError(f'Scenario full context already supervised in persona data: {overlaps[:5]}')
    out.mkdir(parents=True, exist_ok=False)
    settings = {**vars(args), 'device': str(device), 'max_len': 512,
                'scenario_sha256': hashlib.sha256(cases_path.read_bytes()).hexdigest(),
                'init_sha256': hashlib.file_digest(open(args.init, 'rb'), 'sha256').hexdigest(),
                'scenario_full_context_matches_in_historical_persona': 0,
                'leakage_rule':'NFKC and whitespace-normalized full context before every assistant turn; not semantic deduplication',
                'train_sha256':hashlib.sha256(Path(args.train_data).read_bytes()).hexdigest(),
                'valid_sha256':hashlib.sha256(Path(args.valid_data).read_bytes()).hexdigest(),
                'selection_metric':f'Entity-weighted token CE, entity factor {args.entity_weight}; KL excluded',
                'decoding': 'greedy, max 80 tokens, no rule fallback'}
    dump(out/'args.json', settings)
    raw_train=[json.loads(l) for l in Path(args.train_data).read_text(encoding='utf-8').splitlines() if l.strip()]
    raw_valid=[json.loads(l) for l in Path(args.valid_data).read_text(encoding='utf-8').splitlines() if l.strip()]
    train = SFTDataset([r['messages'] for r in raw_train], tok, sid, PERSONA_SYSTEM, 512)
    valid = SFTDataset([r['messages'] for r in raw_valid], tok, sid, PERSONA_SYSTEM, 512)
    if args.last_answer_only:
        mask_to_last_answer(train.items, sid['<|assistant|>'])
        mask_to_last_answer(valid.items, sid['<|assistant|>'])
    train_weights=build_entity_weights(train,raw_train,tok,sid,args.entity_weight)
    valid_weights=build_entity_weights(valid,raw_valid,tok,sid,args.entity_weight)
    ckpt = torch.load(args.init, map_location='cpu', weights_only=False)
    model = GPT(ModelConfig(**ckpt['config'])).to(device)
    model.load_state_dict(ckpt['model']); del ckpt
    print(f'Loaded {len(train)} train / {len(valid)} valid; {model.num_params()/1e6:.1f}M params', flush=True)
    baseline = evaluate(model, valid, device, args.micro_batch,valid_weights)
    baseline_plain=evaluate(model,valid,device,args.micro_batch)
    dump(out/'before.json', {'val_loss': baseline,'plain_val_loss':baseline_plain, 'answers': answer_scenarios(model,tok,sid,cases,device)})
    print(f'Baseline full validation loss: {baseline:.6f}', flush=True)
    if args.compare_checkpoint:
        comparison = torch.load(args.compare_checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(comparison['model']); del comparison
        dump(out/'previous_method.json', {'checkpoint':args.compare_checkpoint,
            'val_loss':evaluate(model,valid,device,args.micro_batch,valid_weights),
            'answers':answer_scenarios(model,tok,sid,cases,device)})
        original = torch.load(args.init, map_location='cpu', weights_only=False)
        model.load_state_dict(original['model']); del original
    teacher=None
    if args.anchor_weight:
        original=torch.load(args.init,map_location='cpu',weights_only=False)
        teacher=GPT(model.cfg).to(device);teacher.load_state_dict(original['model']);del original
        teacher.eval();teacher.requires_grad_(False)
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    opt = torch.optim.AdamW([{'params':decay,'weight_decay':0.1},{'params':no_decay,'weight_decay':0.0}],
                            lr=args.lr, betas=(0.9,0.95))
    order = list(range(len(train))); rng.shuffle(order); cursor = 0
    best = float('inf'); best_step = 0; started = time.monotonic()
    effective = args.micro_batch*args.grad_accum
    with (out/'metrics.jsonl').open('x',encoding='utf-8') as metrics:
        for step in range(1,args.steps+1):
            model.train()
            lr = args.lr*step/50 if step<=50 else args.min_lr+0.5*(args.lr-args.min_lr)*(1+math.cos(math.pi*(step-50)/max(1,args.steps-50)))
            for g in opt.param_groups: g['lr']=lr
            order,cursor,picks = take_indices(order,cursor,len(train),effective,rng)
            batches = [collate_weighted(train.items,picks[i:i+args.micro_batch],train_weights) for i in range(0,effective,args.micro_batch)]
            total_labels = sum(float(w.sum()) for _,_,w in batches)
            opt.zero_grad(set_to_none=True); step_loss=0.0
            for micro_index,(x,y,w) in enumerate(batches):
                weight=float(w.sum())/total_labels
                x,y,w=x.to(device),y.to(device),w.to(device)
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
                    logits,_=model(x);loss=weighted_ce(logits,y,w);weighted=loss*weight
                    if teacher is not None:
                        local=picks[micro_index*args.micro_batch:(micro_index+1)*args.micro_batch]
                        flags=torch.tensor([raw_train[i].get('task')=='replay' for i in local],device=device)
                        anchor_mask=(y!=-100)&flags[:,None]
                        if bool(anchor_mask.any()):
                            with torch.no_grad():teacher_logits,_=teacher(x)
                            weighted=weighted+args.anchor_weight*anchor_kl(logits,teacher_logits,anchor_mask)*anchor_mask.sum()/total_labels
                            del teacher_logits
                weighted.backward();step_loss+=weighted.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            if step%50==0:
                row={'kind':'train','step':step,'loss':step_loss,'lr':lr,'elapsed_s':time.monotonic()-started}
                metrics.write(json.dumps(row)+'\n');metrics.flush();print(row,flush=True)
            if step%250==0 or step==args.steps:
                val=evaluate(model,valid,device,args.micro_batch,valid_weights)
                if val<best:
                    best=val;best_step=step
                    save_checkpoint(out/'best.pt',model,opt,step,best,order,cursor,rng,settings)
                save_checkpoint(out/'last.pt',model,opt,step,best,order,cursor,rng,settings)
                row={'kind':'eval','step':step,'val_loss':val,'best_step':best_step}
                metrics.write(json.dumps(row)+'\n');metrics.flush();print(row,flush=True)
                if Path('PAUSE').exists():
                    raise RuntimeError('PAUSE requested; checkpoint saved')
    ckpt=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(ckpt['model']);del ckpt
    restored_val=evaluate(model,valid,device,args.micro_batch,valid_weights)
    dump(out/'after.json',{'val_loss':restored_val,'selected_step':best_step,
                           'plain_val_loss':evaluate(model,valid,device,args.micro_batch),
                           'answers':answer_scenarios(model,tok,sid,cases,device)})
    dump(out/'summary.json',{'status':'done','steps':args.steps,'examples_drawn':args.steps*effective,
         'train_rows':len(train),'baseline_val_loss':baseline,'selected_val_loss':restored_val,
         'selected_step':best_step,'elapsed_training_and_final_eval_s':time.monotonic()-started,
         'selection_metric':settings['selection_metric'],
         'peak_cuda_allocated_mib':torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else None,
         'limitations':['Validation may have been seen by historical checkpoints.',
                        'Scenario exact-match screening does not establish semantic novelty.',
                        'Single short run; multiple changes combined; no causal attribution.',
                        'Scenario responses use raw model, no webchat memory or rule fallbacks.']})
    print('Trial complete: '+str(out),flush=True)


if __name__=='__main__':
    main()

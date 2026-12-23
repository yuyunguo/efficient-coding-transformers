#!/usr/bin/env python
"""Train one (task, arch, seed) on the v2 benchmark. Data lives on the GPU. Resumable (skips finished runs).

Selection: best-val checkpoint. Reporting: accuracy of that checkpoint on an independent TEST split, on the
val split, and on a 10k train subset in eval mode (to separate under-fitting from poor generalization).
"""
import math
import sys, os, json, time, argparse, random, copy, socket
import numpy as np, torch, torch.nn as nn, yaml
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REPO); os.chdir(REPO)
from datasets_v2 import make_dataset
from datasets_v2.tasks import held_out
from training.trainer import get_model

PRESETS = {'swin_mini': {'embed_dim': 24, 'depths': [2, 2, 2, 2], 'num_heads': [1, 2, 4, 8]},  # ~1.3M params, ViT is 0.70M
           # Tokenization controls for ViT (default patch 8 -> 16x16 tokens).
           'vit_p4': {'patch_size': 4, 'fused_attn': True}, 'vit_p16': {'patch_size': 16}, 'vit_convstem': {'stem': 'conv'},
           'vit_convstem_gn': {'stem': 'conv_gn'},  # same stem with GroupNorm (no BN running stats)
           # Breadth / size controls (2026-11-08).
           'vit_s': {'embed_dim': 384, 'depth': 12, 'num_heads': 6, 'fused_attn': True},  # ViT-S/8, ~21M params
           'cnn_small': {'channels': [16, 32, 64], 'hidden_dim': 40},  # ~0.68M params, matched to ViT (0.70M)
           # Gap 4 probes: classifier dropout (default 0.5 elsewhere).
           'cnn_small_do0': {'channels': [16, 32, 64], 'hidden_dim': 40, 'dropout': 0.0},
           'cnn_small_do25': {'channels': [16, 32, 64], 'hidden_dim': 40, 'dropout': 0.25},
           # MLP (hidden 512, depth 3) and ConvNeXt-T use their constructor defaults: --arch mlp / --arch convnext.
           }
CFG = {'feature': 'synthetic_feature', 'relational': 'synthetic_relational',
       'compositional': 'synthetic_compositional', 'multistep': 'synthetic_compositional_multistep'}

# Autocast dtype (module level: evaluate() needs it). Default fp16; ECT_AMP=bf16 opts into bf16.
AMP_DTYPE = torch.float16
FACTORED = False      # label_mode 'factored': 20 logits = shape A (8) + shape B (8) + relation (4); label = a*32 + b*4 + r


def split_factors(y):
    return y // 32, (y // 4) % 8, y % 4


def task_loss(out, y, reduction='mean'):
    if not FACTORED: return nn.functional.cross_entropy(out, y, reduction=reduction)
    return sum(nn.functional.cross_entropy(o, t, reduction=reduction) for o, t in zip(out.split([8, 8, 4], 1), split_factors(y)))


def task_hits(out, y):
    """Per-sample correctness. Factored: exact match, all three factors right."""
    if not FACTORED: return out.argmax(1) == y
    return torch.stack([o.argmax(1) == t for o, t in zip(out.split([8, 8, 4], 1), split_factors(y))]).all(0)


@torch.no_grad()
def factor_eval(model, x, y, dev, amp):
    """Joint and per-factor accuracy (%), eval mode."""
    model.eval(); c = np.zeros(4)
    for xb, yb in batches(x, y, 256, dev, False):
        with torch.amp.autocast('cuda', enabled=amp, dtype=AMP_DTYPE): out = model(xb)
        h = [o.argmax(1) == t for o, t in zip(out.split([8, 8, 4], 1), split_factors(yb))]
        c += [torch.stack(h).all(0).sum().item()] + [q.sum().item() for q in h]
    return dict(zip(('joint', 'shapeA', 'shapeB', 'relation'), (100.0 * c / len(x)).tolist()))


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def build_cfg(task, arch, num_classes, image_size):
    cfg = yaml.safe_load(open(f'configs/{CFG[task]}.yaml'))
    cfg['model']['architecture'] = arch
    cfg['model'].update(cfg.get('architecture_model', {}).get(arch, {}))
    cfg['dataset']['num_classes'] = num_classes; cfg['model']['num_classes'] = num_classes
    cfg['dataset']['image_size'] = image_size
    return cfg


def to_gpu(ds, dev):
    return torch.from_numpy(ds.images_u8).to(dev).unsqueeze(1), ds.labels.to(dev)


def batches(x, y, bs, dev, shuffle, gen=None):
    n = len(x); idx = torch.randperm(n, device=dev, generator=gen) if shuffle else torch.arange(n, device=dev)
    for i in range(0, n, bs):
        j = idx[i:i + bs]
        yield x[j].float().div_(255.0), y[j]


@torch.no_grad()
def evaluate(model, x, y, dev, amp):
    model.eval(); loss = correct = 0.0
    for xb, yb in batches(x, y, 256, dev, False):
        with torch.amp.autocast('cuda', enabled=amp, dtype=AMP_DTYPE):
            out = model(xb)
        loss += task_loss(out.float(), yb, 'sum').item(); correct += task_hits(out, yb).sum().item()
    return loss / len(x), 100.0 * correct / len(x)


@torch.no_grad()
def aux_eval(model, heads, pooled, feats, x, ys, dev, amp):
    """Accuracy of each auxiliary head on the val split (hook output of the last stage -> pooled -> head)."""
    model.eval(); corr = {n: 0 for n in heads}
    for i in range(0, len(x), 500):
        xb = x[i:i + 500].float().div_(255.0)
        with torch.amp.autocast('cuda', enabled=amp, dtype=AMP_DTYPE):
            model(xb)
        z = pooled(feats['f']).float()
        for n, h in heads.items():
            corr[n] += (h(z).argmax(1) == ys[n][i:i + 500]).sum().item()
    return {f'aux_val_acc_{n}': 100.0 * c / len(x) for n, c in corr.items()}


def batch_pr(f):
    """Differentiable participation ratio of a batch of flattened features: tr(G)^2 / ||G||_F^2, G = centered X X^T.
    Equals (sum lambda)^2 / sum lambda^2 of the batch covariance spectrum; bounded above by batch size - 1."""
    f = f.reshape(f.shape[0], -1).double(); f = f - f.mean(0, keepdim=True)
    g = f @ f.T
    return g.trace() ** 2 / (g * g).sum().clamp_min(1e-30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True); ap.add_argument('--arch', required=True)
    ap.add_argument('--seed', type=int, default=42); ap.add_argument('--dataset_seed', type=int, default=0)
    ap.add_argument('--label_mode', default=None); ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--patience', type=int, default=20); ap.add_argument('--out', default='outputs_v2')
    ap.add_argument('--lr', type=float, default=None); ap.add_argument('--sched', default=None); ap.add_argument('--tag', default=''); ap.add_argument('--abs_pos', action='store_true'); ap.add_argument('--clip', type=float, default=0.0)
    ap.add_argument('--opt', default=None); ap.add_argument('--wd', type=float, default=None); ap.add_argument('--warmup', type=int, default=None)
    ap.add_argument('--model_json', default=None, help='JSON dict merged into cfg[model], e.g. a smaller Swin')
    ap.add_argument('--stop_at', type=float, default=None, help='stop once val acc >= this; best ckpt (strict >) cannot change after 100%')
    ap.add_argument('--dead_epoch', type=int, default=0, help='if >0: at this epoch, stop when best val <= chance + dead_margin (run did not train)')
    ap.add_argument('--dead_margin', type=float, default=1.0)
    ap.add_argument('--save_epochs', default='', help='comma list of epochs (0 = init) at which to save ckpt_ep{N}.pth for trajectory analysis')
    ap.add_argument('--pr_reg', default='none', choices=['none', 'up', 'cap'],
                    help='Gap 1 causal test. up: loss -= lambda*log(PR_batch); cap: loss += lambda*relu(log(PR_batch) - log(pr_cap)). '
                         'PR is taken at the last stage (vit/swin: model.norm output; cnn: model.features output).')
    ap.add_argument('--pr_lambda', type=float, default=0.0); ap.add_argument('--pr_cap', type=float, default=5.0)
    ap.add_argument('--aux', default='none', choices=['none', 'relation', 'shapes', 'shuffled_relation', 'position'],
                    help='Plateau test (compositional task only). Adds linear auxiliary heads on the same last-stage representation the '
                         'classifier reads (vit: CLS after norm; swin: mean-pooled norm output; cnn: flattened features), trained with '
                         'CE on a factor of the scene: relation (4 classes), shapes (shape A + shape B, 8 classes each), or relation labels '
                         'permuted across training samples (noise control). Loss = main CE + aux_weight * sum(aux CE). aux_weight 0 keeps '
                         'the heads but gives them no gradient (concurrent control). Default none: code path unchanged.')
    ap.add_argument('--aux_weight', type=float, default=0.0)
    ap.add_argument('--holdout', default='none', choices=['none', 'triple', 'pair'],
                    help='Held-out factor combinations (label_mode factored). Train/val/test use seen combinations only; the held-out '
                         'ones are evaluated separately and never used for selection. Which 64 of 256 cells: --holdout_k (default seed %% 4).')
    ap.add_argument('--holdout_k', type=int, default=None)
    ap.add_argument('--holdout_ref', action='store_true', help='reference arm: train on ALL combinations, evaluate on both held-out cell sets')
    a = ap.parse_args()
    global FACTORED
    FACTORED = a.label_mode == 'factored'
    assert FACTORED or (a.holdout == 'none' and not a.holdout_ref), 'held-out combinations need --label_mode factored'
    assert not (a.holdout_ref and a.holdout != 'none')
    assert not (FACTORED and a.aux != 'none')
    hk = a.seed % 4 if a.holdout_k is None else a.holdout_k
    seen = None if a.holdout == 'none' else (lambda f, _h=held_out(a.holdout, hk): not _h(f))
    ood_kinds = ['triple', 'pair'] if a.holdout_ref else [] if a.holdout == 'none' else [a.holdout]

    dev = torch.device('cuda:0'); amp = True
    # Opt-in bf16 (ECT_AMP=bf16): ConvNeXt-T's LayerScale init (1e-6) produces ~1e-9 gradients that
    # flush to zero under fp16 AMP, permanently freezing the residual path (see audit/overfit512_convnext.json).
    global AMP_DTYPE
    AMP_DTYPE = torch.bfloat16 if os.environ.get('ECT_AMP', 'fp16') == 'bf16' else torch.float16
    amp_dtype = AMP_DTYPE
    base = yaml.safe_load(open(f'configs/{CFG[a.task]}.yaml'))['dataset']
    n_tr, n_va = base['train_samples'], base['val_samples']
    tr = make_dataset(a.task, 'train', n_tr, a.dataset_seed, a.label_mode, seen)
    mode = tr.label_mode
    run_dir = f'{a.out}/{a.task}__{mode}__ds{a.dataset_seed}/{a.arch}{a.tag}_seed{a.seed}'
    if os.path.exists(f'{run_dir}/result.json'):
        print('exists, skipping', run_dir); return
    os.makedirs(run_dir, exist_ok=True)
    lock = f'{run_dir}/RUNNING'
    host = socket.gethostname()
    if os.path.exists(lock):
        # Lock holds "host:pid" (old locks: bare pid = this host). A PID is only checkable on its own host; a lock from
        # another host is treated as stale (on SLURM each run is one array task, so a foreign lock = preempted job).
        h, _, p = open(lock).read().strip().rpartition(':')
        if (h or host) == host:
            try:
                os.kill(int(p), 0); print('live run holds lock, skipping', run_dir); return
            except (ProcessLookupError, ValueError):
                pass  # stale lock
    open(lock, 'w').write(f'{host}:{os.getpid()}')
    va = make_dataset(a.task, 'val', n_va, a.dataset_seed, mode, seen)
    te = make_dataset(a.task, 'test', 10000, a.dataset_seed, mode, seen)
    ood = {k: (to_gpu(make_dataset(a.task, 'val', 2000, a.dataset_seed, mode, held_out(k, hk)), dev),
               to_gpu(make_dataset(a.task, 'test', 10000, a.dataset_seed, mode, held_out(k, hk)), dev)) for k in ood_kinds}
    (xtr, ytr), (xva, yva), (xte, yte) = to_gpu(tr, dev), to_gpu(va, dev), to_gpu(te, dev)

    cfg = build_cfg(a.task, a.arch, tr.num_classes, tr.image_size)
    if a.abs_pos: cfg['model']['abs_pos'] = True
    if a.model_json: cfg['model'].update(PRESETS[a.model_json] if a.model_json in PRESETS else json.loads(a.model_json))
    set_seed(a.seed)
    model = get_model(cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    pr_feats = {}
    if a.pr_reg != 'none' or a.aux != 'none':
        tgt = {'vit': 'norm', 'swin': 'norm', 'cnn': 'features'}[a.arch]
        getattr(model, tgt).register_forward_hook(lambda m, i, o: pr_feats.__setitem__('f', o))
    aux_heads, aux_tr, aux_va, aux_params, ytr_pack = {}, {}, {}, [], None
    def pooled(f):   # the representation each architecture's own classifier reads
        return f[:, 0] if a.arch == 'vit' else f.mean(1) if a.arch == 'swin' else f.flatten(1)
    if a.aux != 'none':
        assert a.task == 'compositional' and a.arch in ('vit', 'swin', 'cnn'), 'aux targets are defined for the compositional task'
        spec = {'relation': [('rel', 2, 4)], 'shuffled_relation': [('shuf', 2, 4)], 'shapes': [('shapeA', 0, 8), ('shapeB', 1, 8)],
                'position': [('posR', 5, 8), ('posC', 6, 8)]}[a.aux]   # reference row/column: informative, same head count and
        #                                                             size as shapes, independent of the task label by construction
        with torch.no_grad():
            model.eval(); model(xtr[:2].float().div(255.0)); feat_dim = pooled(pr_feats['f']).shape[1]
        with torch.random.fork_rng(devices=[]):      # head init must not advance the global RNG: the weight-0 arm stays bit-identical to the plain run
            for name, col, k in spec:
                aux_heads[name] = nn.Linear(feat_dim, k).to(dev)
        for name, col, k in spec:                    # factor_array columns are (shape A, shape B, relation)
            if a.aux == 'position':                  # columns index the latent (s, a, b, r, D, r1, c1); 8 train-quantile bins
                lt, lv = (np.array([l[col] for l in d.latents]) for d in (tr, va)); edges = np.quantile(lt, np.arange(1, 8) / 8)
                aux_tr[name] = torch.from_numpy(np.searchsorted(edges, lt, 'right')).long().to(dev)
                aux_va[name] = torch.from_numpy(np.searchsorted(edges, lv, 'right')).long().to(dev); continue
            ya = torch.from_numpy(tr.factor_array[:, col]).long()
            if name == 'shuf':
                ya = ya[torch.from_numpy(np.random.default_rng(1234 + a.seed).permutation(len(ya)))]
            aux_tr[name] = ya.to(dev); aux_va[name] = torch.from_numpy(va.factor_array[:, col]).long().to(dev)
        aux_params = [p for h in aux_heads.values() for p in h.parameters()]
        ytr_pack = torch.stack([ytr] + [aux_tr[n] for n in aux_heads], 1)
    ps = list(model.parameters()) + aux_params
    tc = cfg.get('architecture_training', {}).get(a.arch, {}); bs = cfg['training']['batch_size']
    wd = a.wd if a.wd is not None else tc.get('weight_decay', 0.05); lr = a.lr or tc.get('learning_rate', 1e-3)
    opt_name = a.opt or tc.get('optimizer', 'adamw')
    if opt_name == 'sgd':
        opt = torch.optim.SGD(ps, lr=lr, momentum=tc.get('momentum', 0.9), weight_decay=wd)
    else:
        opt = torch.optim.AdamW(ps, lr=lr, weight_decay=wd)
    wu = a.warmup if a.warmup is not None else tc.get('warmup_epochs', 0)
    if (a.sched or tc.get('lr_scheduler', 'cosine')) == 'step':
        base_s = torch.optim.lr_scheduler.StepLR(opt, step_size=tc.get('step_size', 30), gamma=tc.get('gamma', 0.1))
    else:
        base_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.epochs - wu))
    sched = base_s if wu == 0 else torch.optim.lr_scheduler.SequentialLR(
        opt, [torch.optim.lr_scheduler.LinearLR(opt, start_factor=1e-6, end_factor=1.0, total_iters=wu), base_s], [wu])
    scaler = torch.amp.GradScaler('cuda', enabled=amp and amp_dtype == torch.float16); crit = nn.CrossEntropyLoss()
    gen = torch.Generator(device=dev); gen.manual_seed(a.seed)

    hist, best, wait, t0, dead = [], -1.0, 0, time.time(), False
    chance = 100.0 / (256 if FACTORED else tr.num_classes)
    print(f'{a.task}/{mode} {a.arch} seed{a.seed} params={n_params:,} train={len(xtr)} bs={bs}', flush=True)
    save_eps = {int(e) for e in a.save_epochs.split(',') if e.strip()}
    def snap(e):
        if e in save_eps: torch.save({'epoch': e, 'model_state_dict': model.state_dict(), 'cfg': cfg}, f'{run_dir}/ckpt_ep{e}.pth')
    snap(0)
    for ep in range(a.epochs):
        model.train(); tl = tc_ = tn = 0; prs = []
        for xb, yb in batches(xtr, ytr_pack if aux_heads else ytr, bs, dev, True, gen):
            if aux_heads: ya, yb = yb[:, 1:], yb[:, 0]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=amp, dtype=amp_dtype):
                out = model(xb); loss = task_loss(out.float(), yb)
                if aux_heads:
                    zf = pooled(pr_feats['f']).float()
                    for i, h in enumerate(aux_heads.values()): loss = loss + a.aux_weight * crit(h(zf), ya[:, i])
                if a.pr_reg != 'none':
                    lpr = torch.log(batch_pr(pr_feats['f'].float()))
                    loss = loss - a.pr_lambda * lpr if a.pr_reg == 'up' else loss + a.pr_lambda * torch.relu(lpr - math.log(a.pr_cap))
                    prs.append(float(lpr.detach().exp()))
            scaler.scale(loss).backward()
            if a.clip > 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(ps, a.clip)
            scaler.step(opt); scaler.update()
            tl += loss.item() * len(yb); tc_ += task_hits(out, yb).sum().item(); tn += len(yb)
        sched.step(); snap(ep + 1)
        vl, vacc = evaluate(model, xva, yva, dev, amp)
        axv = aux_eval(model, aux_heads, pooled, pr_feats, xva, aux_va, dev, amp) if aux_heads else {}
        hist.append(dict(epoch=ep + 1, train_loss=tl / tn, train_acc=100.0 * tc_ / tn, val_loss=vl, val_acc=vacc, **({'pr_batch': sum(prs) / len(prs)} if prs else {}), **axv,
                         **{f'ood_val_{k}_{m}': v for k, (v_, _) in ood.items() for m, v in factor_eval(model, *v_, dev, amp).items()}))
        if vacc > best:
            best, wait = vacc, 0
            torch.save({'epoch': ep + 1, 'model_state_dict': model.state_dict(), 'val_acc': vacc, 'cfg': cfg}, f'{run_dir}/best_model.pth')
        else:
            wait += 1
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f'  ep{ep+1:3d} train {hist[-1]["train_acc"]:6.2f} val {vacc:6.2f} (best {best:6.2f}) {time.time()-t0:.0f}s', flush=True)
        if a.patience > 0 and wait >= a.patience: break
        if a.stop_at is not None and vacc >= a.stop_at: break
        if a.dead_epoch > 0 and ep + 1 == a.dead_epoch and best <= chance + a.dead_margin:
            dead = True; print(f'  DEAD RUN: best val {best:.2f} <= chance {chance:.2f} + {a.dead_margin} at epoch {ep+1}', flush=True); break

    # Final-epoch numbers (primary for held-out combinations: no checkpoint selection), then best-val checkpoint.
    extra = {}
    def ood_report(when):
        extra[f'{when}_seen_test'] = factor_eval(model, xte, yte, dev, amp)
        for k, (_, t_) in ood.items(): extra[f'{when}_held_{k}'] = factor_eval(model, *t_, dev, amp)
    if FACTORED: ood_report('final')
    ck = torch.load(f'{run_dir}/best_model.pth', map_location=dev); model.load_state_dict(ck['model_state_dict'])
    _, val_acc = evaluate(model, xva, yva, dev, amp); _, test_acc = evaluate(model, xte, yte, dev, amp)
    _, train_acc = evaluate(model, xtr[:10000], ytr[:10000], dev, amp)
    if FACTORED:
        ood_report('best'); extra.update(holdout=a.holdout, holdout_k=hk, holdout_ref=a.holdout_ref)
    res = dict(**extra, aux=a.aux, aux_weight=a.aux_weight, pr_reg=a.pr_reg, pr_lambda=a.pr_lambda, pr_cap=a.pr_cap, tag=a.tag, lr=lr, clip=a.clip, abs_pos=a.abs_pos, opt=opt_name, wd=wd, stop_at=a.stop_at, dead_epoch=a.dead_epoch, dead_margin=a.dead_margin, save_epochs=a.save_epochs, dead=dead, warmup=wu, model_json=a.model_json, sched=a.sched or tc.get('lr_scheduler'), epochs_budget=a.epochs, patience=a.patience, task=a.task, label_mode=mode, arch=a.arch, seed=a.seed, dataset_seed=a.dataset_seed, params=n_params,
               best_epoch=ck['epoch'], epochs_run=len(hist), val_acc=val_acc, test_acc=test_acc, train_acc_eval=train_acc,
               n_classes=tr.num_classes, chance=chance, seconds=round(time.time() - t0, 1))
    json.dump(hist, open(f'{run_dir}/history.json', 'w')); json.dump(res, open(f'{run_dir}/result.json', 'w'), indent=1)
    print('RESULT', json.dumps(res), flush=True)
    if os.path.exists(lock): os.remove(lock)


if __name__ == '__main__':
    main()

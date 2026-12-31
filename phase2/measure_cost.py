#!/usr/bin/env python
"""Part C of MECHANISM_PROTOCOL.md: seconds and joules per epoch on an idle GPU.  Usage: measure_cost.py OUT.json [--quick]   (--quick: few steps, any load; a code check, not a measurement)"""
import json, os, random, subprocess, sys, threading, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_mechanism_manifest as M, train_mechanism as W
T = W.T; Q = '--quick' in sys.argv; WARM, STEPS, VAL, REP = (3, 5, 512, 1) if Q else (100, 500, 10000, 3); BS, PER_EPOCH = 64, 625; dev = torch.device('cuda:0')
NETS = {'ResNet-18': ('resnet', None), 'CNN': ('cnn', None), 'ViT': ('vit', None), 'ViT, conv stem (GN)': ('vit', 'vit_convstem_gn'), 'ViT, patch 16': ('vit', 'vit_p16'), 'ViT, patch 4': ('vit', 'vit_p4'), 'ViT-S': ('vit', 'vit_s'),
        'ViT, built-in attention': ('vit', {'fused_attn': True}), 'ViT, conv stem (GN), built-in attention': ('vit', {'stem': 'conv_gn', 'fused_attn': True}),
        'Swin': ('swin', None), 'Swin-mini': ('swin', 'swin_mini'), 'ConvNeXt-T': ('convnext', None)} | {f'mod {s}/{m}': ('vit', f'mod_{s}_{m}') for s, m in M.TUNED + M.LOCAL}
smi = lambda q: subprocess.run(['nvidia-smi', f'--query-gpu={q}', '--format=csv,noheader,nounits', '-i', '0'], capture_output=True, text=True).stdout.strip()

class Power:                                                                     # board power, ten readings per second
    def __enter__(s):
        s.v = []; s.p = subprocess.Popen(['nvidia-smi', '--query-gpu=power.draw', '--format=csv,noheader,nounits', '-i', '0', '-lms', '100'], stdout=subprocess.PIPE, text=True); s.t = threading.Thread(target=lambda: [s.v.append((time.time(), float(l))) for l in s.p.stdout]); s.t.start(); return s
    def __exit__(s, *a): s.p.terminate(); s.t.join()
    def mean(s, a, b): v = [w for t, w in s.v if a <= t <= b]; return float(np.mean(v)) if v else float('nan')

def measure(name, x, y, P):
    arch, mj = NETS[name]; c = T.build_cfg('compositional', arch, 10, 128)
    if arch == 'swin': c['model']['abs_pos'] = True
    if mj: c['model'].update(mj if isinstance(mj, dict) else T.PRESETS[mj])
    T.set_seed(0); m = T.get_model(c).to(dev); bf = arch == 'convnext'; dt = torch.bfloat16 if bf else torch.float16; T.AMP_DTYPE = dt; ps = list(m.parameters())
    opt = torch.optim.AdamW(ps, lr=1e-5, weight_decay=.05); sc = torch.amp.GradScaler('cuda', enabled=not bf); g = torch.Generator(device=dev); g.manual_seed(0); m.train()
    def steps(k):
        done = 0
        while done < k:
            for xb, yb in T.batches(x, y, BS, dev, True, g):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', dtype=dt): loss = T.task_loss(m(xb).float(), yb)
                sc.scale(loss).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(ps, 1.0); sc.step(opt); sc.update(); loss.item(); done += 1   # the trainer also reads the loss at every step
                if done == k: break
    steps(WARM); torch.cuda.synchronize(); a = time.time(); steps(STEPS); torch.cuda.synchronize(); b = time.time(); T.evaluate(m, x[:VAL], y[:VAL], dev, True); torch.cuda.synchronize(); e = time.time()
    k = PER_EPOCH / STEPS; r = dict(train_s=(b - a) * k, val_s=e - b, train_W=P.mean(a, b), val_W=P.mean(b, e)); r['epoch_s'] = r['train_s'] + r['val_s']; r['epoch_J'] = r['train_s'] * r['train_W'] + r['val_s'] * (r['val_W'] if r['val_W'] == r['val_W'] else r['train_W']); return r

if __name__ == '__main__':
    out = sys.argv[1]; assert Q or out.endswith('.json')
    if not Q and (subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip() or float(smi('utilization.gpu')) > 5): raise SystemExit('The GPU is in use. Nothing measured.')
    d = T.make_dataset('compositional', 'val', 512 if Q else 10000, 97, 'hash10', None); x, y = T.to_gpu(d, dev); order = [n for n in NETS for _ in range(REP)]; random.Random(0).shuffle(order); R = {n: [] for n in NETS}
    with Power() as P:
        time.sleep(1 if Q else 60); t = time.time(); idle = P.mean(t - (1 if Q else 30), t)
        for n in order: R[n].append(measure(n, x, y, P)); torch.cuda.empty_cache(); print(n, {k: round(v, 2) for k, v in R[n][-1].items()}, flush=True)
    json.dump(dict(gpu=smi('name'), driver=smi('driver_version'), torch=torch.__version__, quick=Q, idle_W=idle, order=order, runs=R), open(out, 'w'), indent=1); print('idle W', idle)

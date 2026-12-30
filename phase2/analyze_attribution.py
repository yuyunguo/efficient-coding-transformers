#!/usr/bin/env python
"""Decisions fixed in ATTRIBUTION_PROTOCOL.md. Refuses an incomplete batch. Usage: analyze_attribution.py [outputs_h100]"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_attribution_manifest as M


def main(out):
    miss = []
    def acc(task, mode, n, tag):
        try: return [M.result(out, task, mode, n, tag, s)['test_acc'] for s in M.SEEDS]
        except FileNotFoundError as e: miss.append(str(e.filename)); return None
    A = {('A1', n): acc('compositional_v1', 'hash10', n, '_A1') for n in M.ARCH}
    A.update({('A2', n): acc('compositional_v1', 'hash10', n, f'_A2_lr{M.ARCH[n][1]}') for n in M.ARCH}); A.update({('A3', n): acc('compositional', 'hash10', n, '_A3') for n in M.ARCH})
    A.update({('A4', n): acc('compositional_v1', 'hash10', n, '_A4') for n in M.GRID}); St = {k: acc('compositional', 'lut10', 'cnn', f'_S_{k}') for k in M.STALL}
    if miss: raise SystemExit(f'Incomplete batch, e.g. {miss[:2]}. No decisions.')
    ok = {f'{a}/{n}': M.reaches(v, 100. if a == 'A3' else M.CEIL) for (a, n), v in A.items()}
    over = [f'{a}/{n}' for (a, n), v in A.items() if a != 'A3' and max(v) > M.CEIL + 1.6]              # about 4 SE for 10,000 test images
    res = dict(test_acc={f'{a}/{n}': v for (a, n), v in A.items()}, reaches_ceiling=ok, above_ceiling_check=over or 'none', retuned={})
    for n in M.failed(out):
        try: lr = M.rescue_rate(out, n)
        except FileNotFoundError: raise SystemExit(f'{n} failed A2: run the rescue list first. No decisions.')
        if lr != M.ARCH[n][1]:
            try: v = M.a2(out, n, lr)
            except FileNotFoundError: raise SystemExit(f'{n}: run the repeat list first. No decisions.')
            res['retuned'][n] = dict(lr=lr, test_acc=v, reaches=M.reaches(v))
    res['first_study_gap_reproduced'] = ok['A1/cnn'] and not ok['A1/vit'] and not ok['A1/swin']
    c = {}
    for n in M.GRID:
        tuned = ok[f'A2/{n}'] or res['retuned'].get(n, {}).get('reaches', False); fin = tuned or ok[f'A4/{n}']
        c[n] = dict(gap_closes_on_original_benchmark=fin, after_retuning=tuned and not ok[f'A2/{n}'], new_generator_alone_sufficient=ok[f'A3/{n}'],
                    cause='too little training was sufficient' if ok[f'A4/{n}'] else 'optimizer settings mattered' if fin else 'also needed the new generator')
    res['attribution'] = c; res['claim_holds'] = all(x['gap_closes_on_original_benchmark'] for x in c.values()) and res['first_study_gap_reproduced'] and not over
    s = {}
    for k in M.STALL:
        H = [M.history(out, 'compositional', 'lut10', 'cnn', f'_S_{k}', i) for i in M.SEEDS]; e = [M.M.m.epoch_to(h, 99) for h in H]
        s[k] = dict(ep99=e, best_val=[max(x['val_acc'] for x in h) for h in H], test_acc=St[k], removes_stall=sum(x is not None for x in e) >= 4)
    res['stall'] = s; res['stall_explained_by'] = [k for k in s if s[k]['removes_stall']] or 'none of the tested settings'
    os.makedirs(f'{out}/analysis', exist_ok=True); json.dump(res, open(f'{out}/analysis/attribution.json', 'w'), indent=1, default=float)
    for k, v in res['test_acc'].items(): print(f'{k:8s} {np.mean(v):5.1f}  {np.round(v, 1)}  reaches: {ok[k]}')
    print('attribution', c, '\nclaim holds', res['claim_holds'], '| above ceiling:', res['above_ceiling_check'], '\nstall explained by', res['stall_explained_by']); return res


if __name__ == '__main__': main(sys.argv[1] if len(sys.argv) > 1 else 'outputs_h100')

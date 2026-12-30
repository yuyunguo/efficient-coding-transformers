"""Synthetic test: CNN ahead at 90%, tied at 95%, behind at 99% on arbitrary labels; ahead everywhere on structured ones."""
import json, os, tempfile
import analyze_confirm_f2_sensitivity as S
def write(root, arch, mode, i, eps):
    md = 'hash10' if mode == 'hash10' else f'lut10s{i}'; d = f'{root}/compositional__{md}__ds{100 + i}/{arch}_K2_lr3e-4_seed{i}'; os.makedirs(d)
    h = [dict(epoch=e, val_acc=max([q for q, t in eps.items() if t and e >= t], default=10)) for e in range(1, 151)]
    json.dump(h, open(f'{d}/history.json', 'w')); json.dump({}, open(f'{d}/result.json', 'w'))
with tempfile.TemporaryDirectory() as t:
    for i in range(1, 11):
        j = i % 3
        write(t, 'cnn', 'hash10', i, {50: 5, 90: 7, 95: 8, 97: 9, 98: 10, 99: 13 + j}); write(t, 'vit', 'hash10', i, {50: 26, 90: 34, 95: 38, 97: 42, 98: 44, 99: 48 + 3 * j})
        write(t, 'cnn', 'lut10', i, {50: 4, 90: 6, 95: 12 + (-1) ** i, 97: 17, 98: 25, 99: None}); write(t, 'vit', 'lut10', i, {50: 8, 90: 12 + j, 95: 12, 97: 15, 98: 17, 99: 22 + j})
    r = S.summarize(t)
    assert all(r[f'hash10_ep{q}']['order'] == 'CNN first' for q in S.CRITERIA)
    assert [r[f'lut10_ep{q}']['order'] for q in (90, 95, 99)] == ['CNN first', 'unresolved', 'ViT first'] and r['lut10_ep99']['unsolved'] == dict(cnn=10, vit=0)
    os.remove(f'{t}/compositional__hash10__ds101/cnn_K2_lr3e-4_seed1/result.json')
    try: S.summarize(t); raise AssertionError('incomplete batch accepted')
    except SystemExit: pass
print('ok')

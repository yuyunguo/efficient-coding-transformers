"""Ceiling and split checks on every planned draw of the second generator (full-size splits). Usage: python3 audit/check_generator2_draws.py [workers]"""
import sys, json; sys.path.insert(0, '.')
from multiprocessing import Pool
import numpy as np
from scipy import ndimage
from datasets_v2.generator2 import Generator2, MASKS, SECTORS
SPLITS = (('train', 40000), ('val', 10000), ('test', 10000))


def decode(img, index):
    lab, n = ndimage.label(img > 95, np.ones((3, 3)))
    if n != 2: return None
    o = []
    for sl in ndimage.find_objects(lab):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if h != w or h % 5: return None
        c = h // 5; k = np.where((MASKS == (img[sl] > 95)[c // 2::c, c // 2::c]).all((1, 2)))[0]
        if len(k) != 1: return None
        o.append((h, index[int(k[0])], sl[0].start + h / 2, sl[1].start + w / 2))
    B, A = sorted(o)
    return A[1], B[1], SECTORS.index((int(np.sign(B[2] - A[2])), int(np.sign(B[3] - A[3]))))


def part(job):
    ds, split, n = job; d = Generator2(n, split, ds); index = {int(g): i for i, g in enumerate(d.perm)}
    bad = sum(decode(im, index) != tuple(f) for im, f in zip(d.images_u8, d.factor_array.tolist()))
    y = d.factor_array[:, 2]; L = np.array(d.latents); cell = (L[:, 5] - 47) // 7 * 5 + (L[:, 6] - 47) // 7
    pos = sum(np.bincount(y[cell == c], minlength=4).max() for c in np.unique(cell)) / n      # best guess of the relation from A's position (in-sample)
    return ds, split, bad, set(d.latents), len(np.unique(d.factor_array @ [32, 4, 1])), 100 * pos, d.perm.tolist()


if __name__ == '__main__':
    jobs = [(ds, s, n) for ds in range(200, 211) for s, n in SPLITS]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p: R = p.map(part, jobs, chunksize=1)
    out = {}
    for ds in range(200, 211):
        r = {x[1]: x for x in R if x[0] == ds}; a, b, c = (r[s][3] for s, _ in SPLITS)
        out[ds] = dict(decode_errors=sum(x[2] for x in r.values()), shared=len(a & b) + len(a & c) + len(b & c), scene_types={s: r[s][4] for s in r}, relation_from_position=round(r['train'][5], 1), glyph_order=r['train'][6]); print(ds, out[ds])
    assert all(v['decode_errors'] == 0 and v['shared'] == 0 and set(v['scene_types'].values()) == {256} for v in out.values()); assert len({tuple(v['glyph_order']) for v in out.values()}) == 11
    json.dump(out, open('audit/results/generator2_draw_checks.json', 'w'), indent=1); print('ALL DRAWS PASS')

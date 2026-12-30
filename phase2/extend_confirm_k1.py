"""Owner-approved 2026-12-23 K1 extension. Retain original selection rule."""
from pathlib import Path
import sys, json
import make_confirm_manifest as m

extra = dict(swin='3e-4', convnext='3e-3', convstem='3e-3', cnn='3e-3')
out = 'outputs_h100'
root = Path(out)/'manifests'
original = m.lr_check()
for name, rate in extra.items():
    m.A[name][3].append(rate)
added = [row for row in m.lr_check() if row not in original]
assert len(original)==18 and len(added)==4 and len(m.lr_check())==22
for suffix in ('','_bf16'):
    assert (root/f'K1_lr{suffix}.txt').read_text().splitlines()==[line for name,line in original if (name=='convnext')==bool(suffix)]
if sys.argv[1]=='lr':
    m.write(out,'K1_extra',added)
elif sys.argv[1]=='main':
    for name,line in m.lr_check():
        args=line.split()
        folder=Path(out)/'compositional__factored__ds100'/(args[args.index('--arch')+1]+args[args.index('--tag')+1]+'_seed42')
        assert (folder/'result.json').is_file() and len(json.loads((folder/'history.json').read_text()))==150,folder
    sel,notes=m.select(out)
    print(*notes,sep='\n')
    (root/'K1_selection.txt').write_text('\n'.join(notes)+'\n')
    if any('GRID EDGE' in note for note in notes):
        sys.exit('GRID EDGE: stop before K2')
    batch=m.main_batch(sel)
    assert len(batch)==330 and sum(n=='convnext' for n,_ in batch)==30
    m.write(out,'K2_main',batch)

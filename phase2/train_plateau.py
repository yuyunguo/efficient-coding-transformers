#!/usr/bin/env python
"""train_v2.py with the label tables of PLATEAU_PROTOCOL.md registered as label modes pl_{arm}_{replicate} (all with ten outputs). train_v2.py is not modified."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import train_v2 as T
from datasets_v2.tasks import CompositionalV2
TABLES = json.load(open(os.path.join(HERE, 'plateau_labels.json')))
for name, y in TABLES.items(): CompositionalV2.label_modes[name] = ((lambda f, _y=y: _y[f[0] * 32 + f[1] * 4 + f[2]]), 10)
if __name__ == '__main__': T.main()

#!/usr/bin/env python
"""train_v2.py with the second generator registered. All training code and options are those of train_v2.py, which is not modified."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_v2 as T
from datasets_v2.tasks import TASKS
from datasets_v2.generator2 import Generator2, Generator2NoNoise
for g in (Generator2, Generator2NoNoise):
    TASKS[g.task] = g; T.CFG[g.task] = 'synthetic_compositional'
T.PRESETS['cnn_do0'] = {'dropout': 0.0}
if __name__ == '__main__': T.main()

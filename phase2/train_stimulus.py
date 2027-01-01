#!/usr/bin/env python
"""train_v2.py with the seven arms of STIMULUS_PROTOCOL.md registered as tasks stim_{arm}. train_v2.py is not modified."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_v2 as T
from datasets_v2.tasks import TASKS
from datasets_v2.stimulus_arms import CLASSES
for n, c in CLASSES.items(): TASKS[n] = c; T.CFG[n] = 'synthetic_compositional'
if __name__ == '__main__': T.main()

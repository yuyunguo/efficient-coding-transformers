#!/usr/bin/env python
"""train_v2.py with the first study's generator registered (ATTRIBUTION_PROTOCOL.md). train_v2.py is not modified."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_v2 as T
from datasets_v2.tasks import TASKS
from datasets_v2.generator1_original import Generator1Original
TASKS['compositional_v1'] = Generator1Original; T.CFG['compositional_v1'] = 'synthetic_compositional'
T.PRESETS['cnn_do0'] = {'dropout': 0.0}
if __name__ == '__main__': T.main()

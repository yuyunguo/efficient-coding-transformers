# Learning time and held-out combinations on a synthetic compositional task: confirmatory protocol

Protocol, code and run lists for a confirmatory experiment, published before its main runs were submitted.
Start with [CONFIRMATORY_PROTOCOL.md](CONFIRMATORY_PROTOCOL.md).

| Path | Content |
|---|---|
| `datasets_v2/` | Stimulus generators, held-out splits, label tables |
| `phase2/train_v2.py` | Training of one run |
| `phase2/make_confirm_manifest.py` | Learning-rate check (K1), selection rule, main run list (K2) |
| `phase2/analyze_confirm.py` | The pre-specified analysis; refuses an incomplete batch |
| `phase2/test_confirm.py` | Checks the analysis on synthetic results with known answers |
| `manifests/` | Run lists |
| `models/`, `training/`, `configs/`, `cluster/` | Architectures, model construction, settings, SLURM scripts |
| `datasets/` | Earlier generators, present only because `training/` imports them. Some are ambiguous; do not use them. |

Tags: `confirmatory-protocol` (hypotheses, thresholds, analysis) and, later, `confirmatory-freeze` (adds the selected learning
rates and K2 run lists).

Install `cluster/requirements.txt` plus PyTorch, then run `python phase2/test_confirm.py`.

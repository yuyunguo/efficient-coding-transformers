# Attribution and stall tests

Status: FROZEN 2026-12-30 (tag attribution-protocol), before any of its runs. Separate from K2 and the second-generator protocol.

## Attribution test: which change closed the accuracy gap?
The first study found about 82% for the CNNs and 10-21% for ViT and Swin. We later changed the generator and the training together. The gap could therefore
have closed because the repaired task is easier for transformers (it adds a brightness cue and changes positions and distances), not
because training became adequate. CNN, ViT and Swin, seeds 1-5 (the first study used five other seeds):

| Arm | Generator | Training | Runs |
|---|---|---|---|
| A1 | original | original: at most 100 epochs, patience 20, the first study's optimizer and rate per architecture, no clipping, Swin without position | 15 |
| A2 | original | current: the main study's protocol and rates (CNN and ViT 3e-4, Swin 3e-5 with position) | 15 |
| A3 | repaired | original | 15 |
| A4 | original | original settings, but 300 epochs and no early stopping (ViT, Swin) | 10 |
| existing | repaired | current (main study) | 0 |

A1, A2 and A4 use the first study's own training and validation images and a new test set of 10,000. As in the first study, 1.04% of
validation images also occur in training (test: 0.88%). Outcome: test accuracy of the best-validation checkpoint. An arm reaches the ceiling if at least 4
of 5 seeds score at least 79.63% (the 81.63% ceiling minus 2 points; for A3, 98%).

| Result | Conclusion |
|---|---|
| A2 (or A4) reaches the ceiling for both ViT and Swin, and A1 reproduces the gap | the gap closes on the original benchmark once training is adequate: the claim holds |
| ViT or Swin fails A2, also after the rate check below, and fails A4 | closing that gap also needed the new generator: title and abstract are revised |
| A3 reaches it for ViT or Swin | the new generator alone also closes that gap: both changes are sufficient, and the paper must say so |
| A4 reaches it | too little training was sufficient to explain the failure |
| A4 fails, A2 reaches it | the optimizer settings mattered |

A1 reproduces the gap if the CNN reaches the ceiling and ViT and Swin do not. If it does not, that is reported and the claim is not made.

Rate check: only if ViT or Swin fails in A2. Its rates are tried once on the original generator (ViT 1e-4, 3e-4, 1e-3; Swin 1e-5, 3e-5,
1e-4; seed 42): fewest epochs to 79.63% validation, else highest validation, ties to the lower rate. A2 is repeated for that architecture
if the rate differs. Both results are reported.

A test accuracy more than 1.6 points above the ceiling in any seed of A1, A2 or A4 signals an error and stops the interpretation.

Expected: ViT reaches the ceiling in A2 and A4; Swin in A2 only; neither in A3. Basis: on the repaired task, one ViT seed solved with the original rate and
300 epochs, while Swin stayed at chance for over 100 epochs at rates 2e-4 and 5e-4 without clipping.

Limit: "current" training changes several settings at once. The test separates generator from training, and duration from the other
settings, but not the rate from clipping or position. A4 changes
the epoch limit, early stopping and the length of the schedule together.

## Stall test: why does the CNN stop at 98.4-98.9% on arbitrary labels?
Repaired task, lut10, CNN, seeds 1-5, one change each from the main setting (150 epochs, dropout 0.5, rate 3e-4): 450 epochs; no dropout;
rate 1e-4; rate 1e-3. 20 runs. A change removes the stall if at least 4 of 5 runs reach 99% validation accuracy within their budget. More than one
change may do so. Best validation and test accuracy are reported beside the count, because 98.9% and 99.0% differ little. If none does, the shortfall is robust to these settings and is described as a small generalization deficit.

## Common rules
75 runs, about 25 GPU-hours, plus at most 16 runs (about 7 GPU-hours) if the rate check is needed. Descriptive decisions by count; no p-values. A crashed run is resubmitted; a run that does
not learn counts as it is. No decision before the batch is complete. Any deviation becomes a dated public amendment.
Code: phase2/train_attribution.py (runs the unmodified train_v2.py), make_attribution_manifest.py, analyze_attribution.py, test_attribution.py.
Known when writing: all main-study results, and single-seed pilots (seed 42) on the repaired task. Under the A3 settings ResNet solved it, the CNN
stopped at epoch 29 at 20%, ViT reached 50% and Swin stayed at chance. Not known: any result of the original generator under current or extended training.

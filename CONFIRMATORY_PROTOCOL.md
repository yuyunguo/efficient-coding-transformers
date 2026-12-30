# Confirmatory protocol: held-out combinations, tokenizer, label structure, auxiliary specificity

Status: FROZEN 2026-12-23 (tag confirmatory-protocol), while the LR check (K1) was running and before any K2 run. The selected
learning rates and K2 run lists are added under a second tag, confirmatory-freeze, before K2 is submitted.
Later changes are recorded as dated amendments.

The hypotheses and thresholds were chosen knowing the results of the main study (manuscript in preparation). The test is confirmatory because its
stimuli, label tables, initializations and held-out cells are new.

## Design
- Replicate i = 1..10: training seed i, stimulus draw 100+i, label table lut10s{i}, held-out rotation k = i mod 4.
- 150 epochs, protocol of the main matrix, no early stopping. hash10/lut10 arms keep their published learning rates.
- Factored arms (new output format) get a 3-point LR check on seed 42, draw 100, selected on SEEN validation only.
  Held-out accuracy is logged there but must not be used or inspected for selection. Grid-edge choices stop the batch.
- Unit of analysis: the replicate. Arms are paired by replicate.

## Why a factored output
lut10 labels are arbitrary, so an unseen combination has no inferable label. hash10 = (2a+4b+r) mod 10 aliases shapes five
apart, so 94% of held-out scenes have a same-label twin in training. Neither can measure systematic generalization.
The factored head (8+8+4 logits) gives every unseen combination a defined answer. Accuracy = all three factors correct.

## Families (each at familywise error 0.05; Bonferroni-t one-sided bounds over the replicates)
ep50/ep99 = first epoch at 50/99% validation accuracy; unsolved = 151.

F1 Tokenizer (K=1). Claim: the conv stem cuts ViT's ep99 by at least one third.
   Rule: upper bound of mean log(ep99 convstem / ep99 ViT) < log(2/3).
F2 Label structure (K=2). Claim: the CNN-ViT order reverses.
   Rule: upper bound of mean (CNN - ViT) ep99 < 0 on hash10 AND lower bound > 0 on lut10. Both are required.
F3 Held-out combinations (K=6 architectures; pair and triple are separate families; pair is primary).
   gap = joint accuracy on seen-cell test minus held-out-cell test, final epoch (no checkpoint selection).
   Tolerance 5 points. Upper bound < 5: generalizes. Lower bound > 5: does not. Otherwise unresolved.
   Bounds are simultaneous over 6 architectures x 2 sides (K=12).
   Validity: seen-cell accuracy >= 95% in at least 8 of 10 replicates, and the all-combinations reference reaches >= 95%
   on the same held-out cells. An architecture failing either is reported as not testable.
F4 Auxiliary specificity (K=3: ViT, Swin, CNN). Claim: shapes shorten ep50 more than an informative non-shape target
   (reference row and column, 8 bins each: same head count and size, independent of the task label).
   Rule, per architecture: upper bound of mean log(ep50 shapes / ep50 position) < 0.
   Validity: median final auxiliary validation accuracy >= 90%.

Sensitivity, reported whatever the outcome: F3 tolerances 2 and 10; best-validation checkpoint; exact signed-rank tests;
percentile bootstrap over replicates; per-factor accuracy.
Exploratory (no claim): PR cap for ViT and Swin, PR up for CNN (original draw, 5 seeds). They complete the direction x
architecture design, but do not make the penalty specific to PR.

## What each F3 outcome would mean
All generalize: reaching criterion reflects factor-wise structure on this task. None does: "solving" is recognition of trained
combinations, and the paper must say so. A split by architecture: a real capability difference that final IID accuracy hid,
which would qualify the current title and is reported with the same prominence.

## Not covered
Second generator, PR-neutral penalty of matched strength, FLOPs-to-criterion, linear probes of saved checkpoints.

## Seen before freezing (disclosure)
Code smoke tests, 1 epoch, CNN, seed 42, stimulus draw 99 (outside the confirmatory block), after all thresholds above were written:
- pair held out: 88.8% joint on seen cells, 68.6% on held-out cells (shape A 99.1%, shape B 69.6%, relation 97.8%).
- all-combinations reference: 87.2% seen, 88.3% on the same kind of held-out cells.
One epoch says nothing about the 150-epoch outcome. No threshold, arm or setting was changed in response.

## Amendments
- 2026-12-23, before any K2 run: `models/convnext.py`, omitted by mistake from the `confirmatory-protocol` tag, was added. The runs already
  used this file. No hypothesis, threshold, arm or setting changed.
- 2026-12-23, first extension of the learning-rate check, before any K2 run: Swin (1e-4), ConvNeXt, conv-stem ViT and CNN (1e-3 each)
  selected the highest rate tested. One higher rate was added for each: Swin 3e-4; ConvNeXt, conv-stem ViT and CNN 3e-3. The selection
  rule did not change. ConvNeXt and CNN became interior. Swin (3e-4) and conv-stem ViT (3e-3) again selected the highest rate.
- 2026-12-30, second and final extension, fixed before its two runs started and before any K2 run: Swin 1e-3 and conv-stem ViT 1e-2.
  Two rules are added:
  (a) Ties. Rates that tie exactly on both criteria go to the lower rate. If every tested rate of an architecture ties, its published rate
      is kept. The original code broke exact ties by the text order of the rate, which the protocol did not state. This affected only
      ResNet, whose three rates all tie (epoch 2, 100%). Its rate stays 1e-3, but that choice carries no information.
  (b) Stopping. There is no further extension. If a selected rate is still the highest tested, it is used in K2 and reported as such.
      This replaces "Grid-edge choices stop the batch" for this last round.
  Reason: most selected runs reach 99% inside the 10-epoch linear warmup, where a higher peak rate also means a faster ramp. The
  criterion therefore favours high rates until training fails, and repeated extension would mostly search for that limit.
  Limitation: the selected rates are fast on seen combinations. They were not tuned for held-out combinations, and the paper must say so.
  All selections used seen-validation accuracy only. No hypothesis, threshold, arm, seed or stimulus draw changed.
- 2026-12-30, added sensitivity analysis for F2, before any K2 run was submitted. Its decision rule (99% criterion) does not change.
  Reason: a re-reading of the main study showed that the reversal on arbitrary labels depends on the criterion. Mean epochs, CNN vs ViT, on
  lut10 (5 seeds): 90% 6.4 vs 11.6; 95% 11.4 vs 13.2; 97% 17.0 vs 15.2; 98% 25.4 vs 17.4; 99% never vs 22.6. The CNN stops at 98.4-98.9%.
  Added: the CNN-ViT difference on both label types at 50, 90, 95, 97, 98 and 99% (phase2/analyze_confirm_f2_sensitivity.py), with the
  same bounds as F2 (K=2) at each criterion and no correction across criteria. It is descriptive and is reported whatever the outcome.
  Wording: if the F2 claim is met, it is stated as a reversal at the 99% criterion. It is called a crossover if the CNN is first at 90% on
  arbitrary labels (upper bound < 0), and a reversal without that qualification only if ViT is also first at 95% (lower bound > 0) and the
  CNN is not first at 90%. No hypothesis, threshold, arm, run or learning rate changes, and phase2/analyze_confirm.py is unchanged.

# Second-generator protocol

Status: FROZEN 2026-12-30 (tag generator2-protocol), before any run and before K2 was submitted. Later changes are dated amendments. Separate from CONFIRMATORY_PROTOCOL.md: it changes nothing in
K2, and it is run whatever K2 shows. It must be frozen publicly before anyone opens a K2 history, result or analysis file.

## Question
Do three findings survive a change of stimuli: the conv-stem effect, the CNN-ViT dependence on label structure, and the held-out result?
Several stimulus properties change at once. A replication therefore shows robustness; a failure shows that a finding depends on the
stimuli, but not on which property.

## Stimuli (datasets_v2/generator2.py)
| | Generator 1 | Generator 2 |
|---|---|---|
| Objects | 8 shapes, mostly filled | 8 stroke glyphs on a 5x5 grid (L T U S H F O Y), equal bounding box |
| Role cue | A brighter than B | A larger (20 or 25 px) than B (10 or 15 px); equal brightness, random per image |
| Relation | 4 axis-aligned offsets | 4 diagonal sectors, angle jittered by up to 20 degrees, distance about 32-42 px |
| Background | black | uniform noise 0-40; ink 150-255 |

Unchanged: 128x128 images, two objects, 8 x 8 x 4 = 256 scene types, 40,000 training images, splits by hashing the scene, the structured
label rule, and the way arbitrary tables are built. Which glyph carries which index is re-drawn for every stimulus draw, so the
structured rule is not tied to particular glyph pairs.

Checks passed on draw 199 (55,000 images; audit/check_generator2.py): a rule-based decoder recovers (A, B, relation) from the pixels of
every image, so the ceiling is 100%; no scene is shared between splits; A's position predicts the relation at 24.9% (chance 25%). Ink
area and brightness predict the structured label at 16.3% (chance about 10%), because glyphs differ in area. The best accuracy from the
relation alone is 20.3% on structured labels, as in Generator 1. The decoder and split checks were then repeated at full size on every
planned draw (200-210, 660,000 images; audit/check_generator2_draws.py): no decoding error, no shared scene, all 256 scene types in every
split, and 11 different glyph orders.

Known bias: the smallest strokes are 2 px wide, which may favour a convolutional stem over an 8x8 patch projection. A replicated tokenizer
effect must be reported with this caveat.

## Runs
Replicate i = 1..10: training seed i, stimulus draw 200+i, label table lut10g{i}, held-out rotation i mod 4. Arms are paired by replicate.
150 epochs, main protocol, no early stopping. Architectures: ViT, conv-stem ViT (GroupNorm), CNN.

| Arms | Runs |
|---|---|
| Learning-rate check (seed 42, draw 200, table lut10g0): 3 architectures x 3 output types x 3 rates | 27 |
| Structured labels (hash10), 3 architectures | 30 |
| Arbitrary labels (lut10g{i}), 3 architectures | 30 |
| Factored output, held-out pairs, 3 architectures | 30 |
| Factored output, all-combinations reference, 3 architectures | 30 |
| CNN without dropout, structured and arbitrary labels | 20 |
| **Total** | **167** (about 40 GPU-hours at Generator 1 speeds) |
| Conditional: up to 9 edge extensions; up to 60 fixed-rate runs (below) | at most 69 (about 17 GPU-hours) |

## Learning rates
Grid 1e-4, 3e-4, 1e-3, selected separately for each architecture and output type. Rule: fewest epochs to 99% seen validation; if no rate
reaches it, highest seen validation. Exact ties go to the lower rate; if all tie, 3e-4. An edge choice is extended once by one step (3e-5
or 3e-3); if the choice is still at the edge, it is used and disclosed. Held-out accuracy is never read. The CNN without dropout uses the
standard CNN's rates.

Fixed-rate sensitivity: Generator 1 used 3e-4 for all three architectures and both label types. If a structured- or arbitrary-label arm
selects another rate, that arm is also run at 3e-4 in all 10 replicates, and T1 and T2 are repeated at 3e-4. Without this, a difference
between generators could come from the rates. The tuned rates decide the claims; any disagreement is reported next to them.

Limits: selection uses one seed, and the criterion favours high rates because models can reach 99% inside the 10-epoch warmup.

## Tests
One-sided Bonferroni-t bounds over the 10 paired replicates. T1, T2 and T3 are separate families, each at error 0.05; no correction is
made across them. epX = first epoch at X% validation accuracy; unsolved = 151. In each claim "upper" and "lower" are the bounds.

**T1 Tokenizer (as F1 of K2).** d = log(ep99 conv-stem / ep99 ViT), K=1.
| Result | Conclusion |
|---|---|
| upper < log(2/3) | replicated: at least one third fewer epochs |
| lower > log(2/3) | effect smaller than claimed, or absent |
| lower > 0 | also: reversed |
| otherwise | unresolved |

**T2 Label structure.** d = CNN - ViT.
Step 1 (as F2 of K2), K=2: upper < 0 at ep99 on structured labels AND lower > 0 at ep99 on arbitrary labels.
Step 2, only if step 1 holds, on arbitrary labels, K=2: (a) upper < 0 at ep90; (b) lower > 0 at ep95.
| Result | What the paper may say |
|---|---|
| step 1 and (b), not (a) | arbitrary labels reverse the order of learning |
| step 1 and (a) | the CNN is faster early but slower to criterion: a crossover (with or without b) |
| step 1 only | the order at criterion reverses; the early order is unresolved |
| step 1 fails | no reversal is claimed for Generator 2 |

Secondary (dropout), K=1: the CNN's stall on arbitrary labels is attributed to dropout only if removing it lowers ep99 (upper bound of the
paired difference < 0) AND at least 8 of 10 runs without dropout reach 99%. If so, the paper describes the reversal as an effect of labels
and regularization, not of labels and architecture.

**T3 Held-out pairs (as F3 of K2, pair).** gap = seen minus held-out joint accuracy at the final epoch; K=6 (3 architectures x 2 sides).
upper < 5 points: generalizes; lower > 5: does not; otherwise unresolved. Testable only if seen accuracy is >= 95% in at least 8 of 10
replicates and the reference averages >= 95% on the same held-out cells.

Censoring: setting unsolved runs to 151 understates how slow they are. T1 is therefore not claimed if the conv-stem ViT has more unsolved
runs than ViT, and the structured half of T2 is not claimed if the CNN has more unsolved runs than ViT. The arbitrary half (T2) is not
claimed if ViT has more unsolved runs than the CNN.

Always reported: ep50, 90, 95, 97, 98, 99; final accuracy; solved counts; compute to criterion; T3 at tolerances 2 and 10; exact
signed-rank tests; bootstrap intervals. Exploratory: conv-stem on arbitrary labels.

## What the outcomes mean for the paper
Every outcome is reported in the abstract or main text, whichever way it falls. A finding that replicates is stated for two generators. A
finding that does not is limited to Generator 1, and the title and abstract are changed if it is one of their claims. The benchmark-validity
result (the 81.6% ceiling) and the ten-variant comparison are not tested here and stay limited to Generator 1.

## Why T2 has two steps (disclosure)
Written after re-reading the main study. On arbitrary labels (lut10, 5 seeds, mean epochs, CNN vs ViT): 90% 6.4 vs 11.6; 95% 11.4 vs 13.2;
97% 17.0 vs 15.2; 98% 25.4 vs 17.4; 99% never vs 22.6. The CNN ends at 98.4-98.9% validation accuracy. In Generator 1 the reversal exists
only near the top of the accuracy range, so a crossover is the expected result here.

## Power (from Generator 1 variances, assuming independent arms, n=10)
T1: 0.95 if the true ratio is 0.45, 0.78 at 0.50, 0.49 at 0.55 (Generator 1: 0.35). A true effect near one third would stay unresolved.
T2: above 0.99 for step 1 and (a). A difference at 95% as small as in Generator 1 (1.8 epochs) would be detected with power about 0.7.
T3: no estimate, because no held-out result has been read.

## If the task is badly calibrated
- Too hard (judged on structured labels in the learning-rate check, after any edge extension): if no architecture reaches 95%, the noise
  is removed (NOISE_MAX = 0), the check is repeated once, and that version is used whatever it shows. If only some architectures fail, the
  design stays: that is a result.
- Too easy: if ViT's mean ep99 on structured labels is <= 10 in the main runs (inside warmup), T1 is not testable.
No other change to the stimuli is allowed.

## Failures and deviations
A crashed run is resubmitted with the same arguments. A run that trains but never learns, or diverges, counts as unsolved. No replicate is
dropped. No test is decided until all runs of its family are complete. Any deviation becomes a dated public amendment.

## Order and blinding
Known when writing: all main-study results and K1 seen-validation results. Not read: K1 held-out accuracy. K2 has not been submitted.
1. Done: owner approved this design.
2. Done: code (phase2/train_g2.py, which runs the unmodified train_v2.py; make_g2_manifest.py; analyze_g2.py), decision rules tested on
   synthetic results (test_g2.py), generator checks, and 1-epoch smoke tests on draw 199 (six runs; only seen-validation accuracy
   was read, 10-21%). Nothing in the design was changed in response.
3. Public freeze (tag generator2-protocol). K2 does not wait for it, but K2 output stays unopened until it exists.
4. Learning-rate check; then rates and run lists are published (tag generator2-freeze); then the main runs. K2 has priority on the cluster.

For double-blind review, the paper says that the protocol was publicly time-stamped before the runs, gives no link, and includes an
anonymized copy in the supplement. The public tag is cited after acceptance.

## Not covered
Natural images, more than two objects, other architectures, participation-ratio and auxiliary-target findings.

# Plateau test: what holds ViT at 20% accuracy?

Status: **frozen before any run of this design and before any K2 result was opened** (tag plateau-protocol). It changes nothing in K1, K2, G2 or ATTR.
An earlier design was given up after two pilots of three runs each. They are described in section 8 and are called "the pilots" below.

## 1. Question
With the structured labels (hash10), ViT stays at 18-23% validation accuracy for 11-22 epochs and reaches 60% at epoch 18-34. Three explanations are possible, and more than one may hold:

| Explanation | Claim | Test |
|---|---|---|
| **Missing shape signal** | One shape alone says almost nothing about the label, so little rewards learning shapes | P1: give one shape more signal |
| **Relation trap** | The relation gives an easy early reward, and the network settles on it | P2: remove that reward |
| **Arithmetic form** | The rule combines the two shapes by a sum with wrap-around, which is hard to learn whatever the signals | P3: replace the sum by a table with the same signals |

The earlier design ignored the third. Its pilots showed why that matters: labels with almost as little shape signal as hash10 gave no lasting plateau.

## 2. Idea: hash10 is two problems added together
The original rule, (2a + 4b + relation) mod 10, can be written exactly as

    label = 2 x q + bit,    q = (g(a,b) + axis) mod 5,    g(a,b) = (a + 2b) mod 5

The relation has two parts: *axis* (vertical or horizontal) and *bit* (which of the two directions). The bit and q are statistically independent. On the plateau the network knows the
bit and guesses q, which gives 20%. This allows clean changes:

- **Remove the bit:** label = 2 x q. The relation alone then says almost nothing about the label (0.0005 bits, against 1.00), and every signal the shapes carry about q
  is unchanged. The earlier design could not do this: weakening the relation there always made the shapes more informative.
- **Change g only.** The bit stays as it is. g can keep the sum but make one shape informative, or lose the sum but keep the signals.

## 3. Label sets
Same images, same network with ten outputs, and the same starting weights within a replicate. Only the label table differs.

| Arm | Bit | How the shapes combine | Relation (bits) | One shape: given the bit | given the relation | Half-split signal |
|---|---|---|---|---|---|---|
| *hash10* | yes | sum: (a + 2b) mod 5 | 1.00 | 0.03 | 0.07 | 0.08 |
| structured | yes | same sum, shapes renumbered | 1.00 | 0.03 | 0.07 | 0.08 |
| structured-nobit | **no** | as structured | **0.00** | 0.03 | 0.07 | 0.08 |
| structured-signal | yes | sum, one shape informative | 1.00 | **0.14** and 0.03 | **0.31** and 0.06 | 0.13 |
| scrambled-low | yes | **table, no sum** | 1.00 | 0.02 | 0.07 | 0.08 |
| scrambled-high | yes | table, no sum | 1.00 | **0.17** | **0.50** | 0.17 |
| shift-free | yes | **two unrelated tables, one per axis** | 1.00 | 0.03 | 0.07 | 0.08 |

Means over 15 tables per arm; one value means both shapes are alike. For comparison, fully random ten-class tables give 0.42 and 0.84. "Half-split signal" is what is learned about q from knowing only
which half of the shapes each object belongs to, with the relation known, averaged over all 35 x 35 even splits. It guards against a coarse shortcut. Scrambled-low also
matches structured in the signal of one full shape plus half of the other (0.64 in both).

- **structured-signal** keeps the sum and the five groups of shapes that act alike. In hash10 both shapes have groups of 2, 2, 2, 1 and 1. Here one shape has groups of 4, 1, 1, 1 and 1, which makes the
  *other* shape informative: shape b in odd replicates, shape a in even ones.
- **scrambled** tables are no closer to a sum than random tables: the best-fitting sum explains 59% of the 64 pairs, against 55-61% for random tables.
- **The step q = g + axis is itself a small sum, and only shift-free lacks it.** "No sum" below means no sum *between the shapes*.
- **Each replicate has its own table.** In the structured arms the shape numbers are shuffled, so the result cannot depend on which shapes hash10 happens to pair. The unshuffled
  hash10 runs come from K2 (replicates 1-10) as a reference.
- **What partial knowledge is worth.** With the bit, in every arm: relation only 20.3% (21.9% in structured-signal), both shapes without the relation 25%, both shapes plus any two-way split of
  the relation 50%. One shape plus the relation: 25%, but up to 50% in structured-signal and up to 48% in scrambled-high. Without the bit: 20.3% for a constant guess, 50% for both shapes.

Tables are chosen by these signals only (audit/plateau_rule_labels.py; values in audit/results/plateau_rule_labels.json) and were rechecked with separately written code.

## 4. Runs
Replicate i: training seed i, stimulus draw 100+i (the K2 draws for i = 1..10). Main settings: 150-epoch schedule, AdamW, rate 3e-4, warmup 10, clipping 1.0. A run stops once it
reaches 99% validation accuracy, which cannot change any outcome below. Runs still at chance are not stopped.

| Runs | Number |
|---|---|
| ViT, six arms x 15 replicates | 90 |
| CNN, structured, structured-nobit, structured-signal, scrambled-low x 10 replicates | 40 |
| ViT at rates 1e-4 and 1e-3, the same four arms, replicates 1-3 | 24 |
| **Total** | **154** |

**Hardware.** All 154 runs use one workstation GPU (NVIDIA RTX A4500, mixed precision fp16), so every test compares runs from the same machine. Only the hash10 reference runs from K2 come from other GPUs (H100). The decisions
are computed once, after the last run; no run is added, stopped or changed because of interim results.

**No pilot.** The structured arm has every signal and the form of hash10, whose plateau was seen in every seed, and all three main tests start from it. If the scrambled tables show no plateau, that is
an answer, not a failure of the design.

## 5. Tests
**Outcome:** ep60, the first epoch with validation accuracy of at least 60% (never reached = 151). Sixty percent lies above every partial solution in section 3. ep60 is the *time to escape*, which
includes the first epochs before the plateau; the number of epochs at 18-23% is reported beside it for every arm.
**Analysis:** paired differences of log ep60 over 15 replicates, t bounds. **Main family:** three ViT tests, familywise error 0.05 (Bonferroni; each bound one-sided at 0.0167).

| Test | Ratio of ep60 | If supported | If ruled out |
|---|---|---|---|
| **P1 Shape signal** | structured-signal / structured | Making one shape informative shortens the escape, with the sum intact: missing shape signal contributes | More shape signal, at this level, does not explain the slow escape; the missing-signal explanation is withdrawn |
| **P2 Relation reward** | structured-nobit / structured | The easy relation reward delays the escape | The relation reward is not what holds the network; more than two thirds of the escape time remains when it is removed |
| **P3 Arithmetic form** | scrambled-low / structured | Low signal alone does not produce the full delay; combining the shapes by a sum adds to it | The slow escape does not need a sum between the shapes; low signal without it is enough, with the common axis step still present |

| Verdict | Rule |
|---|---|
| Supported | upper bound below 1, **and** mean ratio below 2/3 (escape is faster, and the best estimate is at least one third) |
| Ruled out | lower bound above 2/3 (a speed-up as large as one third is excluded) |
| Unresolved | anything else; the role of that factor is called open |

A supported verdict shows that escape is faster. It does not show that the speed-up is at least one third; the interval is always reported. The three verdicts are read separately. If all three are ruled out, the
paper says the cause is unknown.

**Condition for all three:** the structured arm has a plateau, meaning that the median number of epochs at 18-23% before reaching 60% is at least 8 (hash10: 11-22). If not, no main test is made, and the paper
says that the plateau depends on the particular shape pairs in hash10.

**Secondary tests, each at 0.05, uncorrected and labelled as secondary**
- *S1, shape signal without the sum:* scrambled-high / scrambled-low, same verdict rule. It checks P1 with tables in which no shapes act alike.
- *S2, the common axis step:* shift-free / scrambled-low, same verdict rule. It asks why the pilots, which also lacked this step, showed no lasting plateau.
- *S3, why ViT and not the CNN (for each supported main test):* does the same change reduce the CNN's lead? Change in log(ViT ep60 / CNN ep60) over replicates 1-10; supported if the
  upper one-sided 95% bound is below 0.

**Limits on a supported claim.** The claim names the learning rates at which it was seen: 3e-4, plus each other rate at which the mean ratio over three replicates is below 1. If the mean ratio is not below 1 at 50% or
at 90% accuracy, that exception is stated with the claim.

**Reported without a claim:** all learning curves, ep99, and structured against the K2 hash10 runs. No run is dropped because of its result. A run that fails for technical reasons is
repeated with the same settings.

## 6. Power (simulation, 40,000 draws, normal log ratios, n = 15)
| SD of the paired log ratio | P(supported) if true ratio 0.5 | 0.59 | 0.67 | 0.8 | P(ruled out) if true ratio 0.67 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|---|
| 0.28 | 1.00 | 0.95 | 0.47 | 0.01 | 0.02 | 0.57 | 1.00 |
| 0.36 | 1.00 | 0.91 | 0.48 | 0.02 | 0.02 | 0.37 | 0.97 |
| 0.45 | 0.99 | 0.85 | 0.48 | 0.06 | 0.02 | 0.25 | 0.86 |

The SD of log ep60 across hash10 seeds is 0.25, so two unrelated arms give about 0.35. The two pilots escaped in 0.57 and 0.59 of the hash10 time. A stricter rule, with the upper bound itself
below 2/3, was considered and rejected: at a true ratio of 0.59 it would succeed in only 18% of cases (SD 0.36). With ten replicates, the chance of ruling out an absent effect falls from 0.97 to 0.83. True ratios
between about 0.65 and 0.85 will often be unresolved.

## 7. Limits, stated in advance
1. **P1 tests one level of signal,** well below that of random labels (0.31 against 0.84 bits). A ruled-out P1 does not exclude an effect of much stronger signals.
2. **P1 changes more than one signal.** The half-split signal rises too (0.08 to 0.13), and four shapes of the less informative object act alike instead of two. S1 has no such groups; agreement between P1 and S1 would answer this.
3. **P3 changes more than the sum.** In hash10 three pairs of shapes act alike; in the scrambled tables all eight differ, so there is more to learn. If scrambled-low is slower, this may be why. If it is as slow, a benefit of losing
   the sum could be hidden. A supported P3 shows that the form matters, not which feature of it.
4. **P2 removes the bit, not the relation.** The axis is still needed. The labels also use five classes instead of ten. P2 cannot say whether another easy reward, unrelated to the relation, would act the same.
5. **Removing the bit also removes any time spent only on learning it** (hash10 passes 18% at epoch 4-5, during warmup). This alone could give a ratio near 0.8, which would rarely count as support (section 6).
6. **S3 has a floor.** The CNN reaches 60% in about 6 epochs and can hardly become faster. A smaller lead may reflect that floor, so epochs are reported next to the ratio and no claim is made that ViT is more sensitive.
7. One task family, one ViT size, and rates first tuned on hash10. Label effects do not show what happens inside the network.

## 8. Known when writing
All main-study and auxiliary-target results, and both pilots of the earlier design (ViT, labels matched for single-shape signal but built without the form 2q + bit, three runs each; epochs at 18-23%: 3, 2, 5 and 5, 2, 4; ep60: 17, 12, 17 and 22, 12, 15). The explanations, the
thresholds, the verdict rule and this design were chosen with them in view. The pilots will be reported in the supplement. The first pilot met its rule (a median of at least 8 epochs from 18% to 60%), but the
curves showed a slow climb, not a plateau. The rule was then changed to at least 8 epochs at 18-23%, a second set of labels was tried, and it failed. The pilots favour P3 or S2; their tables lacked both the sum and the common axis step.

## 9. Checks done before freezing
- **Decisions:** 32 synthetic checks cover every verdict, the limits on claims, the error rates in section 6, and the refusal of incomplete or altered batches (phase2/test_plateau.py).
- **Tables:** stored in phase2/plateau_labels.json; all signals recomputed with separate code (audit/plateau_rule_labels_recheck.py).
- **Images:** identical to the hash10 images of the same draw in every arm. **Training code:** with the hash10 table, the wrapper gave exactly the same losses and accuracies as the main training script.
- These training checks used draw 98 and one or two epochs. They are not results.

Analysis: `python phase2/analyze_plateau.py` runs once, when all 154 runs are complete.

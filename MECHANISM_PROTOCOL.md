# Parts, recipes and cost: three checks on the learning-time results

Status: **frozen before any of its runs and before any K2 result was opened** (tag mechanism-protocol). It runs on one workstation GPU (NVIDIA RTX A4500, fp16) and changes nothing in K1, K2, G2,
ATTR or the plateau test. Decisions are computed once, after the last run; no run is added, stopped or changed because of interim results.

## 1. What it is for
| Part | Weakness it addresses | Question |
|---|---|---|
| **A. Exchangeable parts** | Our models differ in many ways at once, so a difference cannot be credited to attention or convolution | In one fixed network, what does it change to replace attention by convolution, or one property of the tokenizer? |
| **B. Other recipes** | Learning times were measured under one optimizer, warmup and schedule | Does the order of the models survive other recipes? |
| **C. Real cost** | We count epochs only | How do the models compare in seconds and joules? |

All runs use the repaired task with the structured labels (hash10). ep99 is the first epoch with at least 99% validation accuracy.

## 2. Part A: one network, one part exchanged at a time
**The network** (models/modular_vit.py) has the size of the paper's ViT: 16 x 16 tokens, width 96, six blocks, learned positions, the same MLPs and normalization. Two parts can be exchanged; all else is identical. The label is read from the
mean of all tokens, not from a class token, because a convolution cannot pass information to a class token.

**Part 1, the mixer** (how tokens exchange information)
| Mixer | Tokens seen in one layer | Weights depend on the image | Parameters per block |
|---|---|---|---|
| attention | all 256 | yes | 36,960 |
| local attention | nearest 7 x 7 | yes | 36,960 |
| convolution | nearest 7 x 7 | no | 37,032 |

**Part 2, the tokenizer** (how the image becomes tokens)
| Tokenizer | Starting signal | Patches overlap | Three layers with ReLU | Normalized | Pixels seen by a token | Parameters |
|---|---|---|---|---|---|---|
| patch (as in ViT) | 0.03 | no | no | no | 8 x 8 | 6,240 |
| loud patch | **0.09** | no | no | no | 8 x 8 | 6,240 |
| overlap | **0.09** | **yes** | no | no | 15 x 15 | 21,696 |
| deep | **0.09** | no | **yes** | no | 8 x 8 | 33,088 |
| conv, no norm | **0.09** | **yes** | **yes** | no | 15 x 15 | 74,208 |
| conv (as in the paper) | **0.09** | **yes** | **yes** | **yes** | 15 x 15, plus image-wide statistics | 74,400 |

*Starting signal* is how much a token value varies between images before training. In the paper's conv stem it is 3.4 times that of patches, so the stem may help simply because the image is "louder" against the position codes. Left alone, the
tokenizers would differ up to 24-fold. All except the plain patch are therefore brought to the level of the paper's conv stem by one constant factor on their last layer. The convolution mixer is brought to the output level of attention in the same way (factor 2.47).
The factors come from 20 random starts and hold within 10% on 20 others (audit/modular_init_check.py). They fix the start only; training can change the levels.

Normalization is a separate step because GroupNorm averages over the whole image. With it, even a tokenizer without overlap would not be local.

**Arms and runs**
| Mixer | Tokenizers | Replicates | Runs |
|---|---|---|---|
| attention | all six | 15 | 90 |
| convolution | patch, conv | 15 | 30 |
| local attention | patch, conv | 10 (replicates 1-10) | 20 |
| Learning-rate check: the eight arms with attention or convolution, rates 1e-4, 3e-4, 1e-3, three seeds | | 3 | 72, plus at most 24 |
| **Total** | | | **212 to 236** |

Replicate i: training seed i, stimulus draw 100+i. Main settings: 150-epoch schedule, AdamW, weight decay 0.05, warmup 10, clipping 1.0, stop at 99%.

**Learning rates.** Unequal tuning is one of the errors this paper warns about, so every arm gets its own check: seeds 51-53, draw 97, lowest geometric mean ep99, ties to the lower rate. If the lowest or highest rate wins, one further rate (3e-5 or 3e-3) is
tested once; if it wins, it is used and disclosed. Tuning runs still within one point of chance at epoch 40 are stopped. Local attention uses the rate of full attention with the same tokenizer. Results at every tested rate are reported, including the same contrasts at equal rates.

**Tests.** Paired differences of log ep99, t bounds, never reached = 151. Two families, each at familywise error 0.05 (Bonferroni over tests and directions).

| Test | Ratio of ep99 | Question |
|---|---|---|
| **M1** | convolution / attention, both with patches | Does the mixer matter when nothing else changes? |
| **M2** | conv tokenizer / patches, both with the convolution mixer | Is the tokenizer effect independent of attention? |
| **S1** | loud patch / patch | Is a stronger starting signal alone enough? |
| **S2** | overlap / loud patch | Does overlap alone help? |
| **S3** | deep / loud patch | Do depth and nonlinearity alone help? |
| **S4** | conv / conv without norm | Does normalization add to the rest? |

M1 and M2 form one family, S1-S4 (all with attention) the other. Every bound is one-sided at 0.05 / (2 x number of tests): 0.0125 for M, 0.00625 for S.

| Verdict | Rule |
|---|---|
| Faster | upper bound below 1 and mean ratio below 2/3 |
| Slower | lower bound above 1 and mean ratio above 3/2 |
| Similar | both bounds between 2/3 and 3/2 |
| Too fast to tell | the rule for "similar" is met, but the median ep99 of the reference (the second arm in the ratio) is below 12 |
| Unresolved | anything else |

The fourth rule prevents a false "similar": if the reference already learns during or just after the 10-epoch warmup, nothing could be much faster. Twelve leaves room for a gain of one third (to 8 epochs), and
our convolutional models reach 99% in 3 to 13 epochs under this recipe.

**Condition for S1-S4:** with attention, the conv tokenizer must be faster than plain patches (same rule, bounds at 0.00625). Otherwise there is no tokenizer effect to take apart, and S1-S4 are reported without verdicts.

**What the paper may say**
| Result | Statement |
|---|---|
| M1 faster | In an otherwise identical network, replacing attention by local convolution shortens learning: part of the gap can come from attention |
| M1 similar | In this network, attention or convolution makes no large difference to learning time, so convolution alone need not make a model fast; for the other models this is suggestive, not shown |
| M1 slower | Attention is not a handicap here; the convolutional models are fast for other reasons |
| M2 faster | The tokenizer matters with or without attention |
| M2 similar | With convolution as the mixer, the tokenizer makes no large difference; its benefit is tied to attention |
| M2 slower | The conv tokenizer helps attention but hinders the convolution mixer |
| S1 faster | A stronger starting signal is enough to shorten learning; the paper no longer credits the tokenizer's *design* for that part |
| S1 similar | The stronger signal does not explain the effect |
| S2 or S3 faster | That property helps on its own, beyond signal strength |
| S2 or S3 similar | That property alone makes no large difference |
| S4 faster / similar | Normalization adds to the effect / is not needed for most of it |
| Any S slower | That change alone hinders learning |
| Any unresolved or too fast to tell | The question is called open |

If S1, S2 and S3 are all "similar", the effect needs overlap and depth together, normalization, or both, and S4 tells whether normalization is part of it. "Faster" means that the best estimate is at least one third fewer epochs; intervals are always given.

**Reported without a claim:** the two contrasts through local attention (local / full attention isolates reach; convolution / local attention compares fixed with image-dependent weights at equal reach, though the convolution also has a GELU), the interaction of mixer and tokenizer, conv without norm against plain and loud patches, ep50, ep90, and the comparison with the paper's
class-token ViT from K2.

**Power** (simulation, 40,000 draws, n = 15)
| SD of the paired log ratio | P(faster) at true ratio 0.5 | 0.6 | 0.8 | P(similar) at 0.8 | 1.0 |
|---|---|---|---|---|---|
| 0.28 | 1.00 | 0.93 | 0.01 | 0.40 | 0.99 |
| 0.37 | 1.00 | 0.86 | 0.03 | 0.21 | 0.79 |
| 0.45 | 0.99 | 0.81 | 0.06 | 0.13 | 0.47 |

These are for S1-S4; M1 and M2 are slightly better. The SD of log ep99 over seeds is 0.26 for our ViT and 0.19 for the conv-stem ViT, which gives about 0.3 to 0.4 for a ratio of two arms. At the larger SDs, a true absence of effect will often stay unresolved.

## 3. Part B: does the order survive other recipes?
CNN, ViT and conv-stem ViT as in the paper. Each of B1-B4 changes one thing in the main settings; B5 changes the optimizer and, with it, the weight decay and the rate.

| Recipe | Change | Runs |
|---|---|---|
| B1 | no warmup | 15 |
| B2 | schedule of 75 epochs | 15 |
| B3 | schedule of 300 epochs | 15 |
| B4 | no weight decay | 15 |
| B5 | SGD with momentum 0.9 and weight decay 5e-4 | 15 |
| Rate check for B5 only: 0.01, 0.03, 0.1, seeds 51-52, draw 97 | | 18, plus at most 6 |
| **Total** | | **93 to 99** |

Five replicates (seeds 1-5, draws 101-105). B1-B4 keep the published rates, so they show what happens when only that setting changes. SGD needs its own rate, chosen for each
model by the rule of Part A (one further rate, 0.003 or 0.3, if an end of the range wins). Runs stop at 99%; one that never gets there counts as one epoch more than its schedule. The main recipe on the same draws comes from K2.

**Decision by count.** Two orders are checked: CNN before ViT, and conv-stem ViT before ViT. An order *holds* in a recipe if the first model reaches 99% in fewer epochs in all five replicates. By chance alone this happens once in 32 times. If an order holds in all five recipes,
the paper says it does not depend on these choices; otherwise it names the exceptions. A replicate in which neither model reaches 99%, or both need the same number of epochs, does not count in favour.
Epoch ratios are reported for each recipe.

## 4. Part C: seconds and joules
All ten variants of the main table and the ten networks of Part A, on an idle GPU (NVIDIA RTX A4500), batch size 64, the precision used in the study, data already on the GPU. For each: 100 warm-up steps, then 500 timed training steps (scaled to the 625 of an epoch) and one validation pass, three times, in random
order. Power is read ten times per second; idle power is reported too. Reported: seconds and joules per epoch, and both multiplied by each seed's epochs to 99%. No hypothesis is tested. Tuning runs and image generation are not counted. The numbers hold for this GPU and this code only: the paper's ViT computes attention with
plain matrix products, while Part A, ViT-S and patch-4 ViT use PyTorch's faster built-in routine. ViT and conv-stem ViT are therefore timed with both.

## 5. Cost
| Part | Runs | Workstation time |
|---|---|---|
| A | 212-236 | about 40-45 h |
| B | 93-99 | about 15-20 h |
| C | timing only | 1-2 h |

About two and a half to three days after the plateau test.

## 6. Limits, stated in advance
1. **Part A concerns one small network.** It does not take apart ResNet, the CNN, Swin or ConvNeXt, which also differ in depth, resolution, normalization and readout.
2. **The convolution mixer differs from attention in more than one way:** reach, image-dependent weights, softmax averaging and an added GELU. Local attention separates reach from the rest.
3. **Tokenizers differ in parameters** (6,000 to 74,000 of about 700,000). Overlap and depth cannot be added without them.
4. Very fast arms reach 99% during the 10-epoch warmup, which compresses differences between them.
5. Rates are chosen from three seeds, so the choice is noisy, equally so for every arm. The rule favours rates that are fast, not rates that are stable.
6. **Signal strength is matched at the start only.** With Adam, a layer with larger weights also changes more slowly in relative terms, so matching has a side effect on the scaled layers.
7. Part B changes one setting at a time, not combinations. Data augmentation, batch size and other optimizers are not covered.
8. All parts use structured labels. The mixer effect could differ for arbitrary labels.

## 7. Known when writing
All main-study results: in the paper, the conv tokenizer cut ViT's ep99 to about a third. Its benefit on natural images is published (Xiao et al., 2021). The one-third margin and the tests were chosen with these in view. No network with exchanged parts has been trained;
only parameter counts, fields of view, output shapes and starting signals were checked, before any training.

## 8. Checks done before freezing
- **Decisions:** 31 synthetic checks cover every verdict, the choice of rates, the closed and "too fast" cases, the error rates above, and the refusal of incomplete or altered batches (phase2/test_mechanism.py).
- **Networks:** parameters, field of view and neighbourhood of every part are tested; starting signals are checked in audit/modular_init_check.py.
- **Training:** every arm of Part A, every recipe with the CNN, and the SGD recipe with ViT ran for one epoch on draw 98, seed 99. In the first epoch the rate is close to zero (except without warmup), so this says nothing about the results.
- **Cost script:** tried with five steps per network on a busy GPU. It refuses to measure when the GPU is in use. Those numbers are not used.
- **A change made while testing:** the limit for "too fast to tell" was first 20 epochs. The conv tokenizer needs about 17, so S4 could never have been called similar. The limit became 12.

Commands: `bash phase2/run_mechanism_local.sh outputs_mechanism 2`, then once `python phase2/analyze_mechanism.py outputs_mechanism` and `python phase2/measure_cost.py outputs_mechanism/analysis/cost.json`.

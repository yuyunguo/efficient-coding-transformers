# Stimulus test: what in the repaired images does ViT need?

Status: **frozen before any of its runs** (tag stimulus-protocol), 2027-01-01. It runs on one workstation GPU (NVIDIA RTX A4500, fp16) after the mechanism runs.
It changes nothing in K1, K2, G2, ATTR, the plateau test or the mechanism runs.

## 1. Question
On the initial images, ViT did not reach the ceiling reliably under any training protocol we tried (at most 1 of 5 seeds). On the repaired images, under the main protocol, it solves the task in every seed. The repair changed three things at once:

| Change | Initial images | Repaired images |
|---|---|---|
| **Clear labels** | 37% of scenes have two valid readings with different labels (ceiling 81.6%) | every scene has one label (ceiling 100%) |
| **Visible roles** | both objects equally bright; only their distance from the image edge shows which is A | A is bright, B is dim |
| **Layout** | objects exactly 64 pixels apart | 16 to 40 pixels apart, different positions |

Which of these does ViT need? Without an answer, a reviewer can say that we made the task easier and do not know how.

**What is at stake for the paper.** Its main claim is that an accuracy gap need not be a capability gap. For Swin this is shown on the initial images. For ViT it is not: its gap closed only after the images changed.
- If clear labels are enough, the faulty benchmark explains ViT's failure, and the main claim covers both transformers.
- If ViT still fails with clear labels while the CNN succeeds, part of the initial gap was a real difference in what the two learn under this training. The paper must then say so.

The test does not address unseen combinations (K2), the number of seeds in the main study (K2), or the single task family (G2).

## 2. Idea: a ladder, one change per step
In the initial images the role of an object is given by position alone. When A is above or left, the upper or left object lies farther from the edge than when B is. In 63% of scenes this settles the role with certainty (A leads if that distance is at least 22 pixels); in the rest
both readings are possible. Labels can therefore be made clear **without** brightness: keep only scenes with one valid reading. (Circles and crosses look the same at sizes 10 and 11, 12 and 13, and so on. A scene counts as clear only if it has one reading at every size that fits the picture.) Brightness comes as a separate step.

| Arm | Labels | Roles shown by | Layout | Ceiling |
|---|---|---|---|---|
| **1 initial** | 37% ambiguous | edge distance | initial | 81.6% |
| **2 clear** | **clear** | edge distance | initial | 100% |
| **3 clear and bright** | clear | **brightness** (and edge distance) | initial | 100% |
| **4 repaired** | clear | brightness | **repaired** | 100% |
| **5 repaired, no brightness** | clear | position only | repaired | 100% |
| **6 repaired, conflicting** | **18.37% swapped** | brightness | repaired | 81.6% |
| **7 clear, conflicting** | **18.37% swapped** | edge distance | initial | 81.6% |

- **Arms 2, 3 and 7 show the same scenes.** In arm 3 only the gray level of object B differs (153 instead of 255); in arm 7 only the labels differ. Each comparison with arm 2 therefore changes one thing.
- **Arm 2 keeps object size balanced.** Dropping ambiguous scenes directly would keep 35% of the smallest objects but all of the largest. Size, shapes and relation are therefore drawn first, and only the position is redrawn until the scene is clear (1.8 tries on average).
- **Arm 5 asks whether the new layout alone would have been enough.** Without brightness, 15% of the repaired scenes would have two readings; they are redrawn in the same way as in arm 2, so about one scene in six differs between arms 4 and 5.
- **Arms 6 and 7 add the conflict back** to the images of arms 4 and 2. In exactly 18.37% of scenes in each of the three sets, chosen at random, the label is that of the swapped reading. This is the rate at which the initial labels contradict the best guess. If conflicting labels alone hold ViT back, both arms should fail.
- All arms use the structured labels (hash10), with 40,000 training, 10,000 validation and 10,000 test images. Training, validation and test sets share no scene, unlike in the first study, where about 1% overlapped. (In arms 4 and 6, which keep the repaired generator unchanged, at most 2 of 60,000 pictures per draw occur in two sets, because circles and crosses look the same at neighbouring sizes.)

## 3. Runs
ViT as in the paper, main protocol (150 epochs, AdamW, rate 3e-4, warmup 10, clipping 1.0, no early stop for runs that do not learn). Replicate i: training seed i, stimulus draw 300+i, and the same starting weights in every arm.

| Runs | Number |
|---|---|
| ViT, seven arms x 15 replicates | 105 |
| CNN, arms 2, 3, 5, 6 and 7 x 5 replicates (can the arm be learned at all?) | 25 |
| ViT at rates 1e-4 and 1e-3, arms 2 and 3, replicates 1-3 | 12 |
| ViT, arm 2 with a schedule of 450 epochs, replicates 1-5 (unable, or only slow?) | 5 |
| **Total** | **147** |

A run stops once its validation accuracy comes within 2 points of its ceiling, which cannot change its outcome. About three days on the workstation (NVIDIA RTX A4500, fp16), at most a little over five, after the mechanism runs. Arm 4 is run again there, so that every comparison uses
one machine. Runs are ordered by replicate. Decisions are computed once, after the last run; none is added, stopped or changed because of interim results.

## 4. Tests
**Outcome:** a run *succeeds* if its validation accuracy comes within 2 points of the ceiling of its arm (79.63% in arms 1, 6 and 7; 98% in the others) within 150 epochs. Test accuracy at that point, on 10,000 new images, is reported beside it. (The attribution test used the test accuracy of the best validation epoch; the two can differ for runs close to the limit.)
An arm is **reliable** if at least 12 of 15 runs succeed (the 80% rule of the attribution test).

**Four comparisons,** familywise error 0.05 (Bonferroni; one-sided exact Fisher tests at 0.0125). The arms share seeds, which the test ignores; if seeds that fail in one arm tend to fail in the other, this makes it cautious.

| Test | Compared | Question |
|---|---|---|
| **S1 Clear scenes** | arm 2 against 1 | Does removing the ambiguous scenes help, without any other cue? |
| **S2 Visible roles** | arm 3 against 2 | Does brightness help beyond clear labels? |
| **S3 Layout** | arm 4 against 3 | Does the new layout help beyond both? |
| **S4 Conflict** | arm 4 against 6 | Do conflicting labels hurt when roles are easy to see? |

| Verdict | Rule |
|---|---|
| **Helps** (S4, S6: **hurts**) | p < 0.0125 in the stated direction |
| **Not needed** (S4, S6: **tolerated**) | the comparison arm is already reliable: arm 1 for S1, 2 for S2, 3 for S3, 6 for S4, 5 for S5, 7 for S6 |
| **Open** | anything else |

With 15 runs per arm, "helps" needs, for example, 1 success against at least 8. The two rules cannot both apply: no count of 12 or more differs significantly from 15.

**Two secondary tests,** at 0.05 each, uncorrected and labelled as secondary, same verdict rule.
*S6, conflict on the clear scenes:* arm 2 against 7. The images are identical, so it separates the labels from the cue (limit 1). It can only speak if ViT learns arm 2.
*S5, visible roles in the new layout:* arm 4 against 5. It repeats S2 in the other layout. If S2 helps but arm 5 is reliable, the new layout can replace brightness,
and the paper does not say that ViT needs brightness.

**What the paper will say**

| Result | Conclusion |
|---|---|
| S1 helps and arm 2 is reliable | The ambiguous scenes held ViT back; brightness was not needed. The main claim then covers ViT. If S6 hurts as well, this points to the conflicting labels; if the conflict in S6 is tolerated, to the less dependable cue |
| S2 helps and arm 3 is reliable | Clear labels were not enough; ViT also needed roles marked by brightness. The repaired task is easier for it in this specific way. If the CNN learns arm 2, part of the initial gap was a real difference between the two models under this training. Abstract and main claim say so |
| S3 helps | The new layout mattered, which neither of the two intended repairs explains |
| S4 hurts | Conflicting labels are harmful even when roles are easy to see |
| S4 tolerated | Conflicting labels alone do not explain the failure |
| S1 and S2 both help | Both contributed |
| A change helps, but its arm is not reliable | It contributes but is not enough by itself |
| All open | The cause stays unknown, and the limitation stays in the paper |

If S1 and S4 disagree (for example, clear labels do not help but conflict hurts), both are reported and the effect of conflict is said to depend on how visible the roles are.

**Unable or slow?** This paper argues that failing within a fixed budget does not show inability, and the same holds here. If arm 2 is not reliable within 150 epochs but at least 4 of the 5 runs of 450 epochs succeed, the paper says that ViT is slow on clear scenes without brightness, not
that it cannot learn them. If fewer succeed, it says that ViT did not learn them reliably under the training we tried, and nothing stronger.

**Check on the arms:** at least 4 of 5 CNN runs must succeed in arms 2, 3, 5, 6 and 7. If not, a failure of ViT in that arm may mean that the arm cannot be learned by these methods, and no conclusion about ViT is drawn from it: a comparison is reported as *not interpreted* if it includes an arm that neither ViT (12 of 15) nor the CNN (4 of 5) learned. Arms 1 and 4 need no check, because the CNN learned both in the attribution test and the main study.

**Reported without a claim:** epochs to 75% of the ceiling, which lies above the 50% (on clear labels) of a model that knows both shapes and their axis but not their roles; all learning curves; the 12 runs at other rates; arm 1 beside the attribution runs. If an arm is unreliable at 3e-4 but all three runs succeed at another rate, this is stated with the verdict.

## 5. Power (exact)
| True success rates | 0.05 and 0.8 | 0.1 and 0.8 | 0.1 and 0.6 | 0.4 and 1.0 | 0.4 and 0.9 |
|---|---|---|---|---|---|
| P(helps) | 0.99 | 0.95 | 0.66 | 0.97 | 0.66 |

An arm with a true success rate of 0.9 is called reliable with probability 0.94; one with 0.7, with probability 0.30; one with 0.5, with probability 0.02. Partial effects will often be open.

## 6. Limits, stated in advance
1. **Arm 2 changes more than the labels.** Clear scenes lie at other positions than ambiguous ones, and in them edge distance shows the role without exception. A success of arm 2 could come from this more dependable cue. Arm 7 keeps the cue and brings back the conflict, which separates the two if ViT learns arm 2.
2. **Brightness does two things.** It marks the roles and makes object B fainter. Another visible cue, such as size (used in the second generator), might act differently.
3. **Arms 6 and 7 imitate the conflict but not its source.** In the initial images ambiguity depends on position and size; here the conflicting scenes are chosen at random.
4. **Brightness is never tested without clear labels,** because it makes labels clear by itself. The effect of brightness is always the effect beyond clear labels.
5. **Success is counted, not explained.** The test does not show what happens inside the network. One ViT size, one task family.

## 7. Known when writing
All results of the attribution test. On the initial images under the main protocol, 0 of 5 ViT runs came within 2 points of the ceiling (two reached 73% and 77%); on the repaired images, 5 of 5 did. All main-study and plateau results. At the lower rate of 1e-4, a single run reached 78.7%. No run of arms 2, 3, 5, 6 or 7 exists.

**What the stuck runs already tell us.** With this label rule, the role (which object is first) decides whether the label is odd or even. A model that reads only the role, as well as the initial images allow, scores about 16.6%. The stuck ViT runs under the main protocol ended at 16.3-18.2%. They
therefore seem to read the role already, and what they lack is the shapes.

**Expected:** no firm prediction. Clear labels could be enough, because they make both the role and the later shape signal dependable. Brightness could still be needed, because it ties each shape to its role within one patch. The tests do not depend on either view.

## 8. Code and checks before freezing
| File | Content |
|---|---|
| datasets_v2/stimulus_arms.py | the seven arms (names in order: initial, clear, bright, repaired, nobright, repaired_conflict, clear_conflict) |
| phase2/train_stimulus.py | registers them in the unchanged training script |
| phase2/make_stimulus_manifest.py, phase2/STIM_main.txt | the 147 runs |
| phase2/analyze_stimulus.py | all decisions; refuses missing, altered or cut-short runs |
| phase2/test_stimulus.py | synthetic tests of every verdict |
| audit/check_stimulus_arms.py | decodes every picture from its pixels, without the generator's positions, readings or labels |
| phase2/run_stimulus_local.sh | runs the list by replicate, two at a time |

**Results of the checks (2027-01-01)**
1. *Pictures, all 15 draws of the test (301-315) at full size, 6.3 million pictures:* every stored label agrees with the picture, or in arms 6 and 7 with the exchanged roles in exactly 18.37% of scenes. No scene outside arm 1 has two readings. The ceiling of arm 1 is 81.5% on average in
training; in the 15 validation sets it lies between 81.2% and 82.0%, so the limit of 79.63% stays below it in every set. Size, shapes and relation are balanced.
2. *Identity:* arm 4 equals the repaired generator in every picture and label. Arms 2, 3 and 7 share their scenes, arms 4 and 6 their pictures. Arm 1 matches the first study's drawing code (1,000 pictures per set).
3. *Decisions:* 30 synthetic tests pass, among them all 256 pairs of success counts for S1 and the refusal of incomplete or altered batches.
4. *Training:* seven one-epoch runs on draw 299, which the test does not use, ran through the real runner with the intended settings. Their accuracies after one epoch (10-21%) were seen and say nothing about the questions.

**Order of work:** public tag, end of the mechanism runs and of the cost measurement, restart of the workstation, then the 147 runs.


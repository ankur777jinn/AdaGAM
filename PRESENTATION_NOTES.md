# AdaGAM: Presentation Notes

DAC-301 Deep Learning course project · Ankur, Gaurav, Diptanshu · 5 minutes, 12 slides

| Speaker | Slides | Time |
|---|---|---|
| Diptanshu | 1–5: title, problem, why it matters, data and metrics, baseline | 0:00–1:50 |
| Ankur | 6–9: novelty, positive results, full results, ablations | 1:50–3:20 |
| Gaurav | 10–12: live demo, conclusion, thank you | 3:20–5:00 |

Live demo: https://ankur777jinn.github.io/AdaGAM/ (open it before the talk so the models are cached)
Code: https://github.com/ankur777jinn/AdaGAM

---

## 1. The problem in one paragraph

A **point cloud** is a set of 3D points from a LiDAR or depth camera; the task is to say which object it is. Real scans are messy: sensor noise (jitter), missing patches, stray points from reflections or dust (outliers), slight rotations. A strong classifier, **PointMLP**, is 93% accurate on clean data but drops to 34% with heavy stray points and 9% with heavy noise. In deployment (cars, robots, AR) you see one object at a time and can't retrain for every sensor.

## 2. Dataset and metrics

- **ModelNet40:** 40 object classes. We train on it.
- **ModelNet-C:** its corrupted test version. 7 corruptions × 5 severities = 35 test sets, 2,468 objects each.
  - Corruptions: Scale, Jitter, Rotate, Drop-Global, Drop-Local, Add-Global, Add-Local.
- **Rule (official protocol):** train on clean data only.
- **Accuracy:** % of objects classified correctly.
- **mCE (lower is better):** corruption error relative to a reference model (DGCNN), averaged over all corruptions.
- **RmCE (lower is better):** how much accuracy you *lose* going from clean to corrupted, relative to DGCNN. It measures robustness itself.

---

## 3. Our main contribution: AdaGAM

### What PointMLP does

PointMLP works in 4 stages. At each stage it:
1. picks anchor points,
2. groups the 24 nearest neighbours around each one (a **neighbourhood**),
3. normalises the neighbourhood,
4. rescales it with a learned **scale α** and **shift β**.

The weakness is that α and β are **frozen after training**. Every neighbourhood of every object gets the same correction, whether the input is clean, noisy or full of outliers.

### What AdaGAM changes

Each neighbourhood chooses its **own** correction:

```
neighbourhood (24 points, normalised: x)
   → summarise: g = [mean ; max]
   → tiny 2-layer MLP (bottleneck r = 8)
   → Δα, Δβ   (start at zero)
   → output = α·(1+Δα)·x + β+Δβ
```

- **Zero start:** Δα and Δβ start at zero, so at the start of training AdaGAM *is* PointMLP. Any difference comes from what it learns.
- **Self-conditioned:** it reads only the neighbourhood itself. No labels, no test batches, no extra model.
- **Cost:** +0.11% FLOPs (31.21 → 31.25 GFLOPs), +1.35% parameters, no measurable slowdown.

### Why it's new

| Approach | Adapts per object | No test-time data | Single pass | Inside the local normalisation | Extra cost |
|---|---|---|---|---|---|
| Data augmentation (PointWOLF, WOLFMix) | ✕ | ✓ | ✓ | ✕ | training only |
| Test-time adaptation (BN re-estimation, TENT) | ✕ | ✕ | ✕ | ✓ | a test batch |
| Diffusion repair (CloudFixer) | ✓ | ✓ | ✕ | ✕ | a diffusion model |
| Feature scaling (FiLM, SE blocks) | ✓ | ✓ | ✓ | ✕ | small |
| **AdaGAM (ours)** | ✓ | ✓ | ✓ | ✓ | +0.11% FLOPs |

If asked "isn't this FiLM?": the scale-and-shift operation is FiLM-like. What's new is **where it sits** (inside PointMLP's local normalisation) and **what conditions it** (the neighbourhood itself).

---

## 4. Main results (official protocol, clean-only training)

| Model | Clean | mCE ↓ | RmCE ↓ | Scale | Jitter | Rotate | Drop-G | Drop-L | Add-G | Add-L |
|---|---|---|---|---|---|---|---|---|---|---|
| PointMLP | 92.8 | **1.131** | **1.110** | 92.5 | **53.3** | 78.1 | **74.0** | **77.4** | 64.0 | **65.5** |
| AdaGAM | **93.0** | 1.147 | 1.147 | 92.5 | 46.7 | **78.9** | 73.3 | 77.3 | **66.6** | 65.2 |

Accuracy %, averaged over the 5 severities. One run per model.

### Where AdaGAM wins

- **+8.0 points on severe outliers:** Add-Global severity 5, 34.2% → 42.3% (24% relative). The gap grows with severity:

  | Add-Global severity | 1 | 2 | 3 | 4 | 5 |
  |---|---|---|---|---|---|
  | PointMLP | 87.6 | 79.6 | 68.2 | 50.3 | 34.2 |
  | AdaGAM | 87.0 | 78.4 | 69.1 | 56.4 | 42.3 |
  | Gap | −0.6 | −1.2 | +0.9 | +6.2 | **+8.0** |

- **197 : 40:** under severe outliers, the adaptation fixes 197 objects and breaks 40.
- **No trade-off:** clean accuracy 93.0% (+0.2), and better on rotation (78.9 vs 78.1).
- **Almost free:** 0.11% extra compute.

### Where it loses

- **Jitter (noise): 46.7 vs 53.3.** This is the one clear loss. Leave jitter out and AdaGAM's mCE is better (1.058 vs 1.073).
- **Overall mCE is a tie** (1.147 vs 1.131).

The ablations explain why it loses on jitter and show how to fix it.

---

## 5. Ablation 1: switch the adaptation off

### What we changed

**Nothing in training.** We took the already trained AdaGAM and, at test time only, forced **Δα = Δβ = 0**. The tiny network's corrections are switched off, so every neighbourhood gets only the fixed α and β.

### Why

AdaGAM and PointMLP are separate trainings, so their difference could partly be luck. Switching off in the *same* model, with the same weights and inputs, isolates exactly what the adaptation contributes.

Analogy: to test power steering, you don't buy a different car. You switch it off in the same car and drive the same road.

### Results (1,000 test objects, accuracy %, averaged over 5 severities)

| Clean-trained AdaGAM | On | Off | Change when off |
|---|---|---|---|
| **Add-Global (outliers)** | 65.6 | 49.5 | **−16.1** |
| Other 5 corruptions (average) | 77.3 | 73.3 | −4.0 |
| **Jitter (noise)** | 46.6 | 56.4 | **+9.8** |
| mCE ↓ | 1.160 | 1.357 | |

Full per-corruption breakdown:

| Corruption | Clean-trained on / off / Δ | Corruption-trained on / off / Δ |
|---|---|---|
| Scale | 92.5 / 88.3 / −4.2 | 92.2 / 78.7 / −13.5 |
| Jitter | 46.6 / 56.4 / **+9.8** | 91.4 / 78.5 / −12.9 |
| Rotate | 78.4 / 74.4 / −4.0 | 78.2 / 59.7 / −18.5 |
| Drop-Global | 73.1 / 69.4 / −3.7 | 80.4 / 65.7 / −14.7 |
| Drop-Local | 76.7 / 70.7 / −6.1 | 84.6 / 68.7 / −15.9 |
| Add-Global | 65.6 / 49.5 / **−16.1** | 92.6 / 65.8 / −26.8 |
| Add-Local | 65.6 / 63.7 / −1.9 | 83.5 / 65.3 / −18.2 |
| mCE ↓ | 1.160 / 1.357 | 0.643 / 1.448 |

### What it shows

1. **The adaptation causes the outlier gain.** Switching it off costs 16 points on outliers but only about 4 elsewhere, so it does specific work on stray points.
2. **The adaptation causes the jitter loss.** Switching it off *helps* on jitter. Trained only on clean data, it has never seen noise. It reads the neighbourhood's mean and max, noise makes those look like a real shape change, and it "corrects" for shape that isn't there.
3. **The switched-off model is not PointMLP.** It has AdaGAM's weights, trained with the adaptation present, which is why it loses a little everywhere.

---

## 6. Ablation 2: add a training signal

### What we did

**We changed the training.** Ablation 1 showed that the adaptation fails on noise because it never saw any. So we **retrained both PointMLP and AdaGAM** on:
- **clean shapes plus corrupted copies** of them, and
- a **consistency loss**: a penalty when the model gives different answers for the clean and the corrupted version of the same object.

We **held out 3 corruptions** (Drop-Local, Add-Local, Rotate) from training, to test whether the model generalises to corruption types it has never seen. These runs trained for 100 epochs and break the clean-only rule, so they are not leaderboard-comparable. They answer "can the failure be fixed?".

### Results

| Model | Training data | Clean | mCE ↓ | RmCE ↓ | Jitter | Unseen* |
|---|---|---|---|---|---|---|
| PointMLP | clean only | 92.8 | 1.131 | 1.110 | 53.3 | 73.7 |
| AdaGAM | clean only | 93.0 | 1.147 | 1.147 | 46.7 | 73.8 |
| PointMLP | clean + corrupted | **92.9** | **0.621** | 0.428 | **91.5** | 82.0 |
| AdaGAM | clean + corrupted | 92.3 | 0.628 | **0.371** | 91.4 | **82.5** |

\* Unseen = average over Drop-Local, Add-Local, Rotate (never seen in training).

### What it shows

1. **The jitter failure is fixed:** 46.7 → 91.4%. Given examples of noise, the adaptation learns to tell noise from shape.
2. **More robust than PointMLP trained the same way:** RmCE 0.371 vs 0.428, so AdaGAM loses **13% less** accuracy under corruption.
3. **Better on corruptions it never saw:** 82.5 vs 82.0 on average.
   - Drop-Local 85.5 vs 84.5; at the worst level 74.5 vs 72.2 (**+2.3**).
   - Add-Local 83.4 vs 82.9; Rotate 78.6 vs 78.4.
4. **The network now relies on the adaptation:** switching it off costs 13 to 27 points on every corruption (Ablation 1, right column). Its corrections grow about 12× (|Δα| at stage 4: 0.04 → 0.49).
5. **Honest notes:**
   - mCE is a tie (0.628 vs 0.621).
   - AdaGAM is weaker on Drop-Global at severity 4 (52.3 vs 62.8).
   - The gaps on unseen corruptions are within single-run noise.

### Also checked

- **BatchNorm re-estimation:** PointMLP with normalisation statistics recomputed on the corrupted test set reaches mCE 0.707 (vs 1.143). This is the ceiling, but it needs a whole batch of one corruption at test time. AdaGAM works on one object with no test data.
- **Bottleneck size r:**
  - r = 4: +2.65% parameters, +0.20% FLOPs
  - r = 8 (used): +1.35% parameters, +0.11% FLOPs

---

## 7. Analysis: what happens inside (for questions)

- **Feature drift (CKA):** CKA measures how similar the network's internal features are for a clean object and its corrupted version. Under outliers, AdaGAM's stage-4 features stay closer to clean: 0.522 → 0.567 (+0.045), growing with severity. On jitter they drift further, consistent with Ablation 1.
- **Saliency is faithful:** removing the 500 points the saliency map marks as most important drops accuracy to 47%, vs 57% when removing 500 random points (Add-Local severity 2). The maps point at what matters.
- **It doesn't just ignore outliers:** attention on the fake points is 6.4% vs 6.7%. The gain comes from steadier features, not from ignoring outliers.

---

## 8. Conclusion

- **What works:** a self-adjusting affine inside PointMLP, with the same clean accuracy, +8 points on severe outliers, for 0.11% compute.
- **Why it fails:** trained on clean data, it mistakes noise for shape. Ablation 1 shows exactly where.
- **How to fix it:** a training signal (Ablation 2) removes the failure and helps on unseen corruptions.
- **Limitations:**
  - one run per model
  - overall mCE is a tie
  - BatchNorm re-estimation beats both but needs test batches
  - weak at extreme sparsity (256 points)
- **Next:**
  - a noise-aware summary (local variance) to tell noise from outliers without corruption training
  - bounded corrections
  - more seeds
  - real scans (ScanObjectNN)

---

## 9. Live demo (what the panels mean)

The site runs three models in the browser on official ModelNet-C objects:

| Panel | What it is |
|---|---|
| **PointMLP** | The baseline: fixed α and β. |
| **PointMLP + AdaGAM** | Our model, adaptation on. This is "normal AdaGAM". |
| **AdaGAM, adaptation off (Δα = Δβ = 0)** | The same AdaGAM weights with the corrections forced to zero: Ablation 1, live. |

- **Stray points (Add-Global):** AdaGAM is often right where PointMLP is wrong (bookshelf: PointMLP says plant, AdaGAM says bookshelf).
- **Jitter:** often the reverse. The "off" panel can be right where AdaGAM is wrong.
- **Low confidence (e.g. 9–18%):** all models are unsure on heavy corruption. The top-5 bars show the competing guesses.

---

## 10. Speaker scripts

### Diptanshu (0:00–1:50)

- **01 Title (10 s):** "We're presenting AdaGAM: a way for a 3D point-cloud classifier to adjust itself to messy, real-world scans."
- **02 Problem (25 s):** "A point cloud is a set of 3D points from a LiDAR or depth camera, and the task is to say what object it is. Real scans are never clean: sensor noise, missing patches, stray points from reflections or dust, slight rotations."
- **03 Why it matters (25 s):** "These models run in self-driving cars, robots and AR. PointMLP is 93% accurate on clean data, but drops to 34% with stray points and 9% with heavy noise. And in deployment you see one object at a time."
- **04 Data and metrics (30 s):** "ModelNet40 for training, ModelNet-C for testing: 7 corruptions at 5 severities. We report accuracy and mCE, error relative to DGCNN, lower is better. The rule: train on clean data only."
- **05 Baseline (20 s):** "PointMLP normalises each local neighbourhood and rescales it with a learned α and β, which are frozen after training: the same correction for every input." → *Hand over to Ankur.*

### Ankur (1:50–3:20)

- **06 Novelty (25 s):** "PointMLP's α and β are fixed. AdaGAM lets each neighbourhood choose its own: a tiny network reads the neighbourhood's mean and max and predicts Δα, Δβ, starting at zero, for 0.11% extra compute. Unlike augmentation, test-time adaptation or diffusion repair, it's the only approach that adapts per object, in one pass, with no test data, inside the normalisation."
- **07 Positive results (25 s):** "Top row, official protocol: +8 points on severe stray points, 197 objects fixed versus 40 broken, no loss on clean data, for 0.11% cost. Bottom row, from our ablations: switch it off and outlier accuracy drops 16 points, features stay closer to clean, and with a training signal jitter reaches 91% and it wins on unseen missing patches."
- **08 Full results (12 s):** "Across all 35 test sets it's overall a tie: ahead on outliers as severity grows, behind on jitter. The ablations explain why."
- **09 Ablations (28 s):** "Two ablations. First, we keep the trained weights and switch the adaptation off. Outliers drop 16 points, everything else only about 4, so the adaptation causes the gain; on jitter, switching off helps, because it mistakes noise for shape. Second, we retrain on clean plus corrupted copies with a consistency loss. Jitter goes from 47 to 91 percent, it loses 13% less accuracy than PointMLP, and it's ahead on corruptions it never saw." → *Hand over to Gaurav.*

### Gaurav (3:20–5:00)

- **10 Live demo (70 s):** "Both models run live in your browser, on GitHub Pages. Same bookshelf: with stray points PointMLP says plant, AdaGAM says bookshelf. With jitter the adaptation fails, and switching it off fixes it." Try one or two objects live.
- **11 Conclusion (20 s):** "What works: robustness to outliers for almost no cost. Why it fails: trained on clean data, it mistakes noise for shape. How to fix it: a training signal. Next: noise-aware context, more seeds, real scans."
- **12 Thank you (10 s):** "Thank you, we're happy to take questions."

---

## 11. Likely questions

- **Isn't this just FiLM?** The scale-and-shift primitive is FiLM-like. The novelty is placing it inside PointMLP's local normalisation, conditioned on the neighbourhood itself, zero-initialised.
- **Why does it fail on jitter?** It only sees the neighbourhood's mean and max. Noise shifts those just like a real shape change does, so it corrects for shape that isn't there. Ablation 1 proves it (+9.8 when switched off); Ablation 2 fixes it.
- **Why not compare AdaGAM to PointMLP directly instead of Ablation 1?** Separate trainings differ by chance. Switching off in the same model isolates the adaptation's effect.
- **Is overall mCE better?** No, it's a tie (1.147 vs 1.131). Without jitter, AdaGAM is better (1.058 vs 1.073). The win is targeted: severe outliers.
- **Why not just use BatchNorm re-estimation?** It's better (mCE 0.707), but it needs a batch of test data from one corruption. AdaGAM works on a single object with no test data.
- **How reliable are the numbers?** One run per model, so small gaps (under about 1 point) are within noise. The +8 outlier gain, the 197:40 flips and the Ablation 1 effects are large and consistent.
- **What's the cost?** +0.11% FLOPs and +1.35% parameters at r = 8.

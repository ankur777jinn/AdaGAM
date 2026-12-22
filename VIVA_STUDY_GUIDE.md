# AdaGAM: Viva and Presentation Study Guide

*DAC-301 Deep Learning course project. Covers everything built and run up to 26 Nov 2026.*

Read it in order the first time. Before the viva, re-read **§0, §6, §12 and §13**.

---

## 0. The 60-second pitch (memorise this)

> PointMLP is a strong point-cloud classifier. Inside every local neighbourhood it normalizes the features and then applies a learned scale and shift (α, β). After training these are constants: every neighbourhood of every object gets the same α and β, even when the object is corrupted. **AdaGAM** (Adaptive Geometric Affine Modulation) makes them input-dependent. A tiny MLP reads each neighbourhood's own pooled statistics and predicts a correction Δα, Δβ, starting from exactly zero, so at initialisation the model *is* PointMLP. It costs +1.35% parameters and +0.11% FLOPs.
>
> We trained PointMLP and AdaGAM identically on clean ModelNet40 (200 epochs) and tested on ModelNet-C, the standard corruption benchmark.
> - **Clean accuracy:** equal (93.0% vs 92.8%).
> - **Severe outlier noise:** AdaGAM is clearly better (+8.1 points at the worst Add-Global level).
> - **Jitter:** AdaGAM is worse (−6.6). Overall mCE is a tie (1.147 vs 1.131).
>
> Two explainability analyses explain why:
> 1. **Point saliency:** where each model looks.
> 2. **Per-stage feature drift (CKA):** we switch the adaptation off on the same trained weights. On outliers, adaptation is worth about 16 points; on jitter it *costs* about 10. The controller, never trained on corruption, can't tell random noise from real geometry.
>
> A test-time BatchNorm baseline shows how much statistics-level correction could achieve. That points to our next step: corruption-aware training of the controller.

---

## 1. Background you must be able to explain

### 1.1 Point clouds
- A point cloud is an unordered set of N points (x, y, z). ModelNet40 objects are sampled at 1,024 points.
- **Permutation invariance:** the output must not change if the points are shuffled. Networks achieve this with symmetric functions (max, mean, sum) over points.
- PointNet (2017) used a shared MLP per point plus a global max-pool. It's simple but has no local structure.
- PointNet++ added hierarchical local grouping. DGCNN builds dynamic k-NN graphs (EdgeConv).

### 1.2 PointMLP (Ma et al., ICLR 2022)
**Claim of the paper:** you don't need complex local operators. A pure residual MLP, plus a light **Geometric Affine Module**, is enough.

Architecture, 4 stages. Each stage:
1. **Farthest Point Sampling (FPS)** picks S anchor points spread over the shape: 1024 → 512 → 256 → 128 → 64. It repeatedly picks the point farthest from all already-chosen points. The first point is random, which is why our demo seeds it.
2. **k-NN grouping:** for each anchor, take its K = 24 nearest neighbours. This gives a tensor `[B, S, K, C]`.
3. **Geometric Affine (the part we change):**
   - `x̃ = (f_neighbour − f_anchor) / (σ + ε)`, where σ is **one scalar per sample**: the std over all groups, neighbours and channels.
   - `x̂ = α ⊙ x̃ + β`, where α, β ∈ ℝ^C have shape `[1,1,1,C]`. They are learned, then fixed at test time.
   - Purpose: neighbourhoods differ wildly in scale and spread. Normalizing makes them comparable, and α, β let the network re-scale them usefully.
4. **Residual MLP blocks** before and after aggregation, with max-pooling over the K neighbours.

At the end: global pooling, a classifier, 40 classes. Model size: **13.24M parameters, 31.21 GFLOPs** (we measured these; FLOPs = 2 × multiply-adds).

**Key insight for the viva:** α, β are *static*. A neighbourhood full of outlier points gets exactly the same α, β as a clean one. That's the gap AdaGAM targets.

### 1.3 FiLM and conditional normalisation (the family AdaGAM belongs to)
- **FiLM** (Perez et al., 2018): `γ(c) ⊙ x + β(c)`, where γ and β are predicted from a conditioning input c. FiLM often uses `γ = 1 + Δγ` so it starts at identity.
- Relatives: Conditional BatchNorm, AdaIN (style transfer), SE blocks (channel gates in [0, 1], scale only), Self-Modulation in GANs.
- **AdaGAM is FiLM-style self-conditioning.** The condition is the neighbourhood's own statistics, with no external input.

---

## 2. The problem: robustness to corruption

Real scanners produce noise, missing parts, stray points and arbitrary orientations. Models trained on clean CAD data degrade badly on such data.

### 2.1 ModelNet-C (Ren, Pan, Liu, ICML 2022)
- Built from the ModelNet40 test set: **2,468 objects**.
- **7 corruptions × 5 severities** = 35 test files, plus `clean.h5`. Our files are named `{corruption}_{0..4}.h5`, so file 0 = "severity 1".

| Corruption | What it does | Point count |
|---|---|---|
| Scale | random anisotropic rescaling | 1024 |
| Jitter | Gaussian noise added to every point | 1024 |
| Rotate | random rotation | 1024 |
| Drop-Global | random points removed | 768 → 256 |
| Drop-Local | contiguous patches removed | 924 → 524 |
| Add-Global | random outliers anywhere in the bounding box | 1034 → 1074 |
| Add-Local | clusters of extra points around parts of the object | 1124 → 1524 |

**Variable N:** dropping and adding change the point count. Our grouper uses `S = N // reduce` anchors, so it works with any N. Original PointMLP assumes a fixed 1,024.

### 2.2 Metrics (know the formulas)
- **OA:** overall accuracy.
- **CE (Corruption Error)** for corruption c:
  `CE_c = Σ_l (1 − OA_{c,l}) / Σ_l (1 − OA^{DGCNN}_{c,l})`, summed over the 5 severities l.
  We use the per-corruption mean, which gives the same ratio. CE < 1 means more robust than DGCNN.
- **mCE:** mean of CE over the 7 corruptions. **DGCNN = 1.000 by definition. Lower is better.**
- **RmCE (relative mCE):** `mean_c (OA_clean − OA_c) / (OA^D_clean − OA^D_c)`. It measures the *drop* from clean, so a model isn't rewarded just for being accurate on clean data.
- **DGCNN reference OAs** we use, verified against the paper's Appendix Table 9:

  | Clean | Scale | Jitter | Drop-G | Drop-L | Add-G | Add-L | Rotate |
  |---|---|---|---|---|---|---|---|
  | 0.926 | 0.906 | 0.684 | 0.752 | 0.793 | 0.705 | 0.725 | 0.785 |

### 2.3 The protocol rule (important viva point)
ModelNet-C **forbids training on corruptions similar to the test ones**. So our headline comparison is **both models trained on clean data only**. We also wrote corruption-aware training with a consistency loss (`--aug corrupt --consistency λ`, the `base_aug` and `adagam_aug` runs). It wasn't run for lack of time, and if run it must be reported separately as "not leaderboard-comparable".

---

## 3. AdaGAM: the method

### 3.1 Equations (code: `classification_ModelNet40/models/adagam.py`)
For anchor j, with neighbours k = 1..K after PointMLP's normalization `x̃_{j,k}`:

```
g_j            = [ AvgPool_k(x̃_j) ; MaxPool_k(x̃_j) ]          context, dimension 2C
h_j            = LeakyReLU_0.2( W1 g_j + b1 )                    bottleneck width max(16, C/r), r = 8
[Δα_j, Δβ_j]   = W2 h_j + b2                                     W2, b2 initialised to 0
x̂_{j,k}        = α ⊙ (1 + Δα_j) ⊙ x̃_{j,k} + (β + Δβ_j)
```

### 3.2 Design choices and why

| Choice | Reason |
|---|---|
| Residual form `(1 + Δα)`, `β + Δβ` | Keeps PointMLP's learned α, β as the base and learns only a correction |
| **Zero-init W2, b2** | At initialisation Δα = Δβ = 0, so the model is exactly PointMLP (checked in `smoke_test.py`). Any difference after training comes from the adaptive part, and training starts from a known-good point |
| Avg + Max pooling over K | Symmetric, so **permutation invariant**. Mean captures typical shape; max is sensitive to extremes (useful for outliers, but also noise-sensitive, see Jitter) |
| One (Δα, Δβ) per neighbourhood, shared by its K points | Cheap; acts on the whole local patch |
| Bottleneck r = 8 | r = 4 costs +2.65% params; r = 8 costs **+1.35%** |
| Unbounded scale | Unlike SE's sigmoid gate in [0, 1], it can amplify or flip as well as shrink, and it also shifts |
| Optional std pooling, per-patch norm | Ablation flags (`--use_std`, `--gam_norm patch`), not run |

### 3.3 Cost (measured)

| Model | Params | GFLOPs |
|---|---|---|
| PointMLP | 13.24M | 31.21 |
| + AdaGAM, r = 8 | 13.42M (**+1.35%**) | 31.25 (**+0.11%**) |
| + AdaGAM, r = 4 | 13.59M (+2.65%) | 31.27 (+0.20%) |

### 3.4 The "adaptation off" counterfactual
Setting `disable_adaptation = True` forces Δα = Δβ = 0 at test time on the **same trained weights**. This lets us measure how much the adaptive part contributes.

**Caveat:** the network was trained with adaptation on, so switching it off also disturbs clean behaviour a little. We therefore compare the drop on corrupted data against the drop on near-clean data.

### 3.5 Honest novelty statement
- **Not new:** the FiLM primitive.
- **Ours:**
  - *Where* it sits: inside PointMLP's geometric affine in the local grouper.
  - *What* conditions it: the neighbourhood's own statistics, i.e. self-conditioning.
  - The robustness evaluation on ModelNet-C.
  - The two explainability analyses with the on/off counterfactual.
- If asked "isn't this just FiLM?", answer: "The primitive is FiLM-like. The contribution is self-conditioning the geometric affine and showing, with evidence, when it helps and when it hurts."

---

## 4. Experimental setup (what we actually ran)

| Item | Value |
|---|---|
| Hardware | Lab server vitallab3, NVIDIA RTX PRO 6000 Blackwell, one run per GPU (GPUs 1 and 2) |
| Software | PyTorch with CUDA 12.8 (Blackwell needs ≥ cu128); pure-PyTorch FPS fallback (`pointnet2_ops` didn't build) |
| Runs | `base` (PointMLP, static affine) and `adagam` (r = 8), both trained on clean data only |
| Epochs | **200** (paper uses 300; cut for time). Cosine LR schedule scaled to 200 |
| Optimiser | SGD, momentum 0.9, LR 0.1 → 0.005 (cosine), weight decay 2e-4, batch size 32, 1024 points, seed 42 |
| Epoch time | ~54 s training; test every 5 epochs (`--eval_every 5`), ~2 h 10 min per run |
| Checkpoint used | **Last epoch**, not "best". Picking the best epoch by test accuracy is selection on the test set; upstream PointMLP does this and it flatters results |
| Seeds | One per model. Differences under ~1 point are within run-to-run noise |

During training, AdaGAM's ModelNet40 test accuracy peaked at 93.2% around epoch 130. We quote the last-epoch number.

---

## 5. Main results (ModelNet-C, full 2,468 objects)

### 5.1 Summary table

| Model | Clean OA | Mean corrupted OA | mCE ↓ | RmCE ↓ | mCE vs PointMLP |
|---|---|---|---|---|---|
| PointMLP | 92.8% | **72.1%** | **1.131** | **1.110** | 1.000 |
| AdaGAM | **93.0%** | 71.5% | 1.147 | 1.147 | 1.009 |

### 5.2 Per-corruption mean OA (%), and CE

| | Scale | Jitter | Rotate | Drop-G | Drop-L | Add-G | Add-L |
|---|---|---|---|---|---|---|---|
| PointMLP OA | 92.5 | **53.3** | 78.1 | **74.0** | 77.4 | 64.0 | 65.5 |
| AdaGAM OA | 92.5 | 46.7 | **78.9** | 73.3 | 77.3 | **66.6** | 65.2 |
| PointMLP CE | 0.802 | 1.476 | 1.018 | 1.049 | 1.093 | 1.221 | 1.255 |
| AdaGAM CE | 0.794 | 1.687 | 0.983 | 1.076 | 1.096 | 1.132 | 1.264 |

### 5.3 The headline row: Add-Global by severity (OA %)

| File / severity | 0 / 1 | 1 / 2 | 2 / 3 | 3 / 4 | 4 / 5 |
|---|---|---|---|---|---|
| PointMLP | 87.6 | 79.6 | 68.2 | 50.3 | 34.2 |
| AdaGAM | 87.0 | 78.4 | 69.1 | **56.4** | **42.3** |
| Gain | −0.6 | −1.2 | +0.9 | **+6.2** | **+8.1** |

The gain grows steadily with severity. At the worst level it is a 24% relative improvement. A steady trend is much harder to get by chance than a single number.

### 5.4 How to read the results
- **Both models are less robust than DGCNN** (mCE > 1). This is typical of accurate MLP-style models. The ModelNet-C paper finds clean accuracy and robustness don't go together.
- **The overall tie hides two opposite effects.**
  - AdaGAM wins on Add-Global (+2.6 average, +8.1 worst) and Rotate (+0.8).
  - It loses on Jitter (−6.6).
  - Without Jitter, its mCE over the other 6 corruptions is **1.058 vs 1.073**, slightly better.
- **Jitter is everyone's worst corruption** (CE 1.48 and 1.69). Noise moves every point, so every neighbourhood statistic shifts.
- **|Δα| logged during evaluation** (mean per stage, about `[0.021, 0.055, 0.037, 0.045]`):
  - small, a 2–6% change to α;
  - **nearly constant across corruptions and severities** (Add-Local stage 2: 0.0553 → 0.0566 from severity 0 to 4).
  - So the *size* of the adaptation barely responds to corruption. Its *direction* still matters a lot, as §7 shows.

---

## 6. Novel analysis 1: point saliency (where each model looks)

Script: `xai_saliency.py`. Run on 400 objects, the same objects and the same FPS seed for both models.

### 6.1 Method
- **PcSN saliency** (Zheng et al., ICCV 2019, "point-cloud saliency maps"):
  `s_i = −(∂L/∂r_i) · r_i²`, where r_i is point i's distance from the cloud's (median) centre and L is the cross-entropy loss.
  Idea: moving a point toward the centre is like deleting it. The gradient says whether that would raise the loss. A high s_i means the point matters for the decision.
- **Focus score** = `1 − H(p)/ln N`, where p is saliency normalized to sum to 1 and H is entropy.
  0 = attention spread uniformly; higher = concentrated on few points.
- **Outlier attention:** share of total saliency on the injected points, for Add-G and Add-L. We know which points were injected by matching each corrupted cloud to its clean version. We compare it with the share uniform attention would give.
- **Faithfulness (deletion) check:** remove the k most salient points vs k random points, and measure accuracy. A faithful saliency map must hurt much more when its top points are removed. **Always check this before trusting a saliency picture.**

### 6.2 Results
- **The maps are faithful.** At 500 of 1024 points removed:

  | | Remove most salient | Remove random |
  |---|---|---|
  | Clean, PointMLP | 82.3% | 85.0% |
  | Clean, AdaGAM | 81.0% | 83.3% |
  | Add-Local file 2, PointMLP | 47.2% | 56.8% |
  | Add-Local file 2, AdaGAM | 47.5% | 57.0% |

  The gap is about 10 points under corruption. On clean data it is smaller, because 1024 points carry a lot of redundancy.
- **Focus is the same for both models** (~0.22). It rises under Drop-G and Drop-L (fewer points, so attention concentrates) and falls slightly under Jitter.
- **Both models pay attention to fake points**, about 2× what uniform attention would give. At Add-G file 4: PointMLP 6.7%, AdaGAM 6.4% (uniform ≈ 3.4%).
- **Honest negative:** AdaGAM does *not* learn to ignore outliers. Its gain on Add-G must come from somewhere else: steadier features (§7).

---

## 7. Novel analysis 2: per-stage feature drift with CKA

Script: `cka_drift.py`. Run on 1,000 objects.

### 7.1 Method
- For each of the 4 stages, take the stage output and max-pool it over anchors into one vector per object. Do this for clean and corrupted versions of the **same** objects.
- **Linear CKA** (Centered Kernel Alignment, Kornblith et al., ICML 2019), with features centred:
  `CKA(X, Y) = ‖YᵀX‖²_F / (‖XᵀX‖_F · ‖YᵀY‖_F)`
  It ranges from 0 to 1, where 1 means the representations are identical up to rotation and scaling. It is invariant to orthogonal transforms and isotropic scaling, so it compares *representations*, not raw numbers.
  Here: **CKA(clean, corrupted) = how little the corruption moved the features.** 1 = no drift.
- **Four variants:**
  1. **PointMLP**
  2. **AdaGAM**
  3. **AdaGAM, adaptation off.** Same weights, Δα = Δβ = 0. Its reference is AdaGAM-on's clean features, so it shows the damage from removing adaptation.
  4. **PointMLP + BN-adapt** (Schneider et al., NeurIPS 2020). Reset the BatchNorm running statistics and re-estimate them on the corrupted test batch, then classify. A **test-time adaptation** baseline: it needs many test objects with the same corruption.

### 7.2 Results

Accuracy on the same 1,000 objects, averaged over severities (%):

| | Scale | **Jitter** | Rotate | Drop-G | Drop-L | **Add-G** | Add-L | mCE |
|---|---|---|---|---|---|---|---|---|
| PointMLP | 92.5 | 52.7 | 78.4 | 73.3 | 76.7 | 63.5 | 64.8 | 1.143 |
| AdaGAM | 92.5 | 46.7 | 78.4 | 73.0 | 76.7 | **65.6** | 65.6 | 1.160 |
| AdaGAM, adaptation off | 88.3 | **56.4** | 74.4 | 69.4 | 70.6 | 49.6 | 63.7 | 1.357 |
| PointMLP + BN-adapt | 92.6 | 80.8 | 85.8 | 83.5 | 81.6 | 81.5 | 79.7 | **0.707** |

**Finding A: the adaptation helps on outliers.**
- Switching it off costs about **3.6 points** on near-clean data (Scale file 0: 92.6 → 89.0).
- It costs about **16 points** on Add-Global (65.6 → 49.6).
- By severity on Add-G: AdaGAM 68.1 / 54.5 / 41.2 vs off 47.7 / 34.4 / 26.1 (files 2, 3, 4).
- So adaptation does specific work against outliers, roughly 4× its general contribution.

**Finding B: the adaptation hurts on jitter.** Switching it off *improves* accuracy, even past PointMLP:

| Jitter file | PointMLP | AdaGAM | Adaptation off | BN-adapt |
|---|---|---|---|---|
| 2 | 59.2 | 46.3 | 61.6 | 80.7 |
| 3 | 24.2 | 15.5 | **36.8** | 74.8 |
| 4 | 8.4 | 6.3 | **20.2** | 71.6 |

Explanation: the controller was trained only on clean data, so it learned "statistics look like X → geometry is Y". Jitter changes every neighbourhood's avg/max statistics. Max-pooling is especially noise-sensitive. The controller reads noise as geometry and pushes α, β in the wrong direction.

**Finding C: AdaGAM's features hold together under outliers, only in the last stage.**
The CKA gain heatmap (AdaGAM − PointMLP) shows one blue strip: Add-G at stage 4.

| Add-G file | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| CKA4 PointMLP | .793 | .692 | .613 | .563 | .522 |
| CKA4 AdaGAM | .809 | .714 | .644 | .598 | .567 |

The gap widens with severity (+0.016 → +0.045), matching the accuracy gain. Elsewhere:
- Jitter is red (about −0.05 at stage 4).
- Add-L is red at stage 1 (about −0.08) but recovers by stage 4.
- Clean-ish corruptions show about 0.

**Finding D: BN-adapt is the ceiling.** mCE 0.707, e.g. 74.5% vs 34.4% on Add-G file 4.
- It shows most of the damage is a **shift in feature statistics inside normalization layers**, exactly where AdaGAM operates. That supports our premise.
- But it needs a whole batch of same-corruption test data, gathered in advance. AdaGAM works per object, with nothing extra at test time.
- Future work: train AdaGAM's controller to learn that correction, for example with corruption training, or by distilling from BN-adapt statistics.

**Caveat:** CKA is descriptive (representation similarity). It doesn't prove a change in function. That's why we pair it with the accuracy counterfactual.

---

## 8. The synthesis (the story slide)

1. Static α, β can't respond to corrupted neighbourhoods. AdaGAM lets each neighbourhood choose its own.
2. It is free (+0.1% FLOPs) and doesn't hurt clean accuracy.
3. Trained on clean data only, it **helps** where corruption changes neighbourhood statistics in a way that resembles clean geometric variation (outliers: +8 points, steadier stage-4 features, −16 when switched off).
4. It **hurts** where corruption produces statistics it never saw (jitter: switching it off gains +10).
5. Net effect: a tie on mCE. The explanation is evidence-backed, and the fix is clear: give the controller a training signal (corruption-aware training with consistency loss, already implemented). BN-adapt shows how much is achievable.

---

## 9. Live inference demo (`demo_app.py`)

- **Built with:** Gradio web app, Plotly 3D.
- **Inputs:** test object number, corruption, severity (0–4), and the source: official ModelNet-C file, or a corruption generated on the fly by `corruptions.py`.
- **Shows:**
  - clean and corrupted point clouds, coloured by per-point |Δα| (stage-1 adaptation projected back onto points through k-NN membership);
  - top-5 confidences for **PointMLP**, **AdaGAM** and **AdaGAM, adaptation off**, with ✅/❌ against ground truth;
  - per-stage mean |Δα|.
- **Deterministic:** FPS is seeded, so an object always gives the same answer.
- **`find_showcase.py`** lists objects where adaptation *rescues* a prediction (PointMLP ❌, AdaGAM ✅, off ❌, e.g. Add-G file 4) or *hurts* it (AdaGAM ❌, off ✅, e.g. Jitter files 3–4).
- **Recording story:**
  1. Clean object.
  2. Add-G file 4: PointMLP fails, AdaGAM succeeds, switch off → fails.
  3. Jitter file 3: AdaGAM fails, switch off → succeeds.
  4. Point at the |Δα| panel and the "needs a training signal" message.
- **Run:** on the server,
  ```
  python demo_app.py --adagam_ckpt checkpoints/pointMLP-adagam-42 --base_ckpt checkpoints/pointMLP-base-42 --data data/modelnet_c
  ```
  then on the laptop `ssh -L 7860:localhost:7860 arti_r@<server>` and open `http://localhost:7860`.
- **Before recording:** confirm with the main session that the latest demo changes (official files, seeding, `find_showcase.py`) were tested and pushed; `git pull` on the server.

---

## 10. Limitations (say these before the examiner does)

1. One seed per model, so small differences (< ~1 point) are noise. Strong claims rest only on the severity trend and the large on/off effects.
2. 200 epochs, not 300, for both models. Fair, but absolute numbers sit slightly below the paper's.
3. Clean-only training. The controller never sees corruption; the corruption-aware runs weren't completed.
4. |Δα| is a magnitude summary. It hides the direction of the change, which is what matters for Jitter.
5. The "adaptation off" counterfactual removes something the network was trained with, so we compare against the near-clean drop.
6. Saliency is gradient-based (one method), so we verified it with deletion curves. CKA measures similarity, not function.
7. BN-adapt is not a fair competitor (transductive, needs a test batch). It is an upper-bound reference.
8. No ablations run (std pooling, per-patch norm, r = 4); the code exists.

---

## 11. Future work
- Corruption-aware training with clean/corrupt consistency loss (`L = CE(clean) + CE(corrupt) + λ(1 − cos(f_corrupt, sg(f_clean)))`). Implemented; report seen vs unseen corruptions separately.
- A bounded controller (tanh on Δα) to prevent harmful over-reaction (Jitter).
- More robust context pooling (e.g. median or trimmed mean instead of max) against noise.
- Distil BN-adapt's statistics into AdaGAM so it gets the batch-level gain per object.
- Multiple seeds; full 300 epochs; ScanObjectNN fine-tuning.

---

## 12. Likely viva questions, with answers

**Q: What exactly is the geometric affine module in PointMLP?**
After k-NN grouping it subtracts the anchor's feature and divides by one std per sample, then applies learned α, β (per channel). It makes neighbourhoods of different scales comparable.

**Q: What does AdaGAM change?**
α, β become `α(1 + Δα(g))` and `β + Δβ(g)`, where g is avg + max pooling of the normalized neighbourhood, passed through a 2-layer bottleneck MLP with zero-initialised output.

**Q: Why zero initialisation?**
So the untrained model equals PointMLP exactly. Training starts from a known-good architecture, and any difference is attributable to the adaptive part.

**Q: Is it permutation invariant?**
Yes. Mean and max over neighbours are symmetric, and the correction is shared by all K points of the neighbourhood.

**Q: Isn't this just FiLM / SE?**
The primitive is FiLM-like. SE only gates channels in [0, 1]; AdaGAM scales without bounds and also shifts. Our contribution is self-conditioning inside the geometric affine, plus the evidence of when it helps and hurts.

**Q: Why didn't you train on corruptions?**
The ModelNet-C protocol forbids training on similar corruptions for leaderboard results. Our headline comparison must be clean-trained. Corruption training is implemented as a separately labelled experiment.

**Q: What is mCE and why normalize by DGCNN?**
Mean over corruptions of (error / DGCNN's error). Normalizing makes corruptions of different difficulty comparable and gives a fixed reference: DGCNN = 1.

**Q: Your mCE is worse than DGCNN. Is the model bad?**
Accurate MLP-style models are typically less robust. The ModelNet-C paper reports this. Our question is AdaGAM vs PointMLP under identical training.

**Q: So does AdaGAM work?**
It is a tie overall (mCE ratio 1.009). It helps on severe outliers (+8.1), hurts on jitter (−6.6), and is slightly better on the other six corruptions (1.058 vs 1.073). The analyses show why.

**Q: Why does it hurt on jitter?**
Switching adaptation off on jitter *raises* accuracy (36.8% vs 15.5% at file 3). The controller, never trained on noise, misreads the noisy statistics, especially max-pooling, and applies a wrong correction.

**Q: How do you know the adaptation, not just training differences, causes the outlier gain?**
The on/off counterfactual on the same weights: −16 points on Add-G vs −3.6 on near-clean data. Plus CKA: AdaGAM's stage-4 features stay closer to clean, and the gap grows with severity.

**Q: Why is BN-adapt so good, and why not just use it?**
It re-estimates normalization statistics on a batch of corrupted test data, which fixes the distribution shift. It needs many test samples with the same corruption at once (transductive). AdaGAM adapts each object individually with no test data. BN-adapt is our ceiling, and it confirms normalization statistics are the right place to intervene.

**Q: Explain CKA.**
Linear CKA = ‖YᵀX‖²_F / (‖XᵀX‖_F‖YᵀY‖_F) on centred features. It is a similarity in [0, 1], invariant to rotation and scaling. We use CKA(clean, corrupted features) per stage to measure drift.

**Q: Explain the saliency method and why trust it.**
PcSN: `s = −∂L/∂r · r²`, from the effect of moving a point toward the centre. We verified faithfulness: deleting top-salient points drops accuracy much more than deleting random ones (47% vs 57% on Add-L).

**Q: Did AdaGAM learn to ignore outliers?**
No. Outlier attention is almost the same (6.4% vs 6.7%). Its gain comes from more stable deep features, not from looking elsewhere.

**Q: Why the last checkpoint and not the best?**
Choosing the best epoch by test accuracy uses the test set for model selection, which inflates numbers.

**Q: How significant are the differences with one seed?**
Under about 1 point: noise. The Add-G severity trend (monotonic, up to +8) and the on/off effects (10–20 points) are far larger than seed variance.

**Q: Why r = 8?**
The parameter overhead halves (+1.35% vs +2.65%) for a negligible capacity loss in a bottleneck.

**Q: What does |Δα| tell you?**
The adaptation is small (2–6% of α) and its size barely changes with corruption. But the on/off test shows its direction has large effects, so a small magnitude does not mean irrelevant.

**Q: How do you handle variable point counts?**
The number of anchors scales with N (`N // reduce`), so 256–1524-point clouds work.

**Q: What would you do next?**
Corruption-aware training with consistency loss, a bounded or robust controller for noise, and distilling BN-adapt statistics into the controller.

---

## 13. Number cheat sheet

| What | Number |
|---|---|
| ModelNet-C | 7 corruptions × 5 severities, 2,468 objects |
| PointMLP size | 13.24M params, 31.21 GFLOPs |
| AdaGAM overhead (r = 8) | +1.35% params, +0.11% FLOPs |
| Training | 200 epochs, SGD 0.1 → 0.005 cosine, batch 32, seed 42, last checkpoint |
| Clean OA | PointMLP 92.8, AdaGAM 93.0 |
| mCE | PointMLP 1.131, AdaGAM 1.147 (ratio 1.009) |
| mCE without Jitter | 1.073 vs 1.058 (AdaGAM better) |
| Add-G worst severity | 34.2 → 42.3 (+8.1) |
| Add-G mean | 64.0 → 66.6 (+2.6) |
| Jitter mean | 53.3 → 46.7 (−6.6) |
| Adaptation off: Add-G | −16 points (65.6 → 49.6) |
| Adaptation off: near-clean | −3.6 points |
| Adaptation off: Jitter file 3 | 15.5 → 36.8 (+21) |
| CKA stage 4, Add-G worst | 0.522 → 0.567 |
| BN-adapt mCE | 0.707 |
| Outlier attention, Add-G worst | 6.7% vs 6.4% (uniform 3.4%) |
| Saliency faithfulness, Add-L | salient 47% vs random 57% |
| DGCNN clean OA | 0.926 |

---

## 14. Glossary
- **FPS:** farthest point sampling (anchor selection).
- **k-NN:** k nearest neighbours (K = 24).
- **Anchor:** centre point of a local group.
- **OA:** overall accuracy. **mAcc / acc_avg:** class-averaged accuracy.
- **CE / mCE / RmCE:** corruption error, its mean, and relative mCE (§2.2).
- **FiLM:** feature-wise linear modulation.
- **CKA:** centered kernel alignment.
- **BN-adapt:** test-time re-estimation of BatchNorm statistics.
- **Transductive:** uses the test batch itself to adapt.
- **Counterfactual (here):** same weights, adaptation switched off.
- **Saliency / focus / faithfulness:** §6.1.
- **Severity naming:** files `_0.._4` = severities 1–5 in the paper and figures.

---

## 15. Important side topics (examiners like to wander here)

### 15.1 Ways to represent and process 3D data
| Approach | Idea | Pros / cons |
|---|---|---|
| **Voxels** (VoxNet, 3D CNN) | Grid the space, then run 3D convolutions | Regular, but memory grows as n³ and fine detail is lost |
| **Multi-view** (MVCNN) | Render 2D images, then run a 2D CNN | Uses pretrained CNNs, but loses 3D structure and needs views |
| **Meshes / graphs** | Convolution on surfaces | Needs connectivity |
| **Raw point sets** | PointNet family | No conversion loss; must handle unordered, irregular data |

### 15.2 The point-network lineage
- **PointNet (2017):**
  - shared MLP per point, then a global **max-pool** (symmetric, so permutation invariant);
  - T-Net predicts an alignment matrix for input and feature transforms;
  - a universal-approximation argument: any continuous set function can be approximated by `γ(max_i h(x_i))`;
  - weakness: no local context.
- **PointNet++ (2017):** hierarchical *set abstraction* (FPS, then grouping with a **ball query** of radius r, then a mini-PointNet), plus multi-scale grouping for non-uniform density.
- **DGCNN (2019):** **EdgeConv**, i.e. `max_j h(x_i, x_j − x_i)` over a k-NN graph that is **recomputed in feature space at every layer** (dynamic graph). This is ModelNet-C's reference model.
- **RSCNN, PAConv:** learn data-dependent kernels or relations. ModelNet-C found these *more* corruption-sensitive, which is a known counter-argument to "adaptive = robust". Answer it with our per-corruption evidence: adaptivity helps on outliers and hurts on jitter.
- **Point Transformer / PCT:** self-attention over local neighbourhoods.
- **PointMLP (2022):** shows a residual MLP plus a geometric affine reaches about 94% on ModelNet40, and is fast. **PointMLP-Elite** is a 0.72M-parameter light version.
- **RPC (Ren et al., ModelNet-C paper):** their robust design, combining good choices found in their study (e.g. DGCNN-style local ops, frequency grouping, WOLFMix augmentation).

### 15.3 k-NN vs ball query
- **k-NN:** fixed count K, so the radius adapts to density. Outliers far away can still be pulled into a sparse region's neighbourhood.
- **Ball query:** fixed radius, so the number of points varies (padded or sampled). It is more robust to far outliers but sensitive to scale.
- PointMLP uses **k-NN with K = 24**.

### 15.4 Farthest Point Sampling
- Greedy: start at a random point, then repeatedly add the point with the largest distance to the chosen set. Cost O(S·N).
- Gives good coverage of the shape, unlike random sampling.
- The random start makes predictions slightly stochastic, which is why the demo seeds it.

### 15.5 Datasets
- **ModelNet40:** 12,311 CAD models in 40 classes. Official split 9,843 train / 2,468 test. 1,024 points sampled from the mesh, normalized to the unit sphere. Clean, synthetic and aligned.
- **ScanObjectNN:** about 15k real scanned objects in 15 classes, with background and occlusion. A harder real-world benchmark.
- **ModelNet-C** (ours) vs **ModelNet40-C** (Sun et al., 15 corruptions, a different benchmark). Don't mix them up.
- Why not test a ModelNet40 model zero-shot on ScanObjectNN? The class sets differ.

### 15.6 Normalisation layers
- **BatchNorm:** normalizes each channel with batch statistics during training; uses running mean and variance at test time; then a learned γ, β.
  - At test time it assumes the test distribution matches training. **Corruption breaks this**, which is why BN-adapt (recomputing the statistics) helps so much.
- **LayerNorm / InstanceNorm / GroupNorm:** per-sample statistics, so they don't depend on the batch.
- **Covariate shift:** a change in input distribution between training and test. Corruptions are a form of it.
- The γ, β in BatchNorm play the same role as α, β in PointMLP's affine. AdaGAM is "input-conditioned γ, β", i.e. conditional normalization.

### 15.7 Robustness concepts
- **Corruption robustness** (natural noise; ModelNet-C, ImageNet-C) vs **adversarial robustness** (worst-case, deliberately crafted perturbations). We study the first.
- **Distribution shift / domain generalisation:** perform well on unseen test distributions without seeing them.
- **Augmentation methods for point clouds:**
  - PointWOLF (local smooth deformations);
  - RSMix and PointCutMix (mix parts of two clouds);
  - WOLFMix (PointWOLF + RSMix, used in ModelNet-C);
  - PointMLP's own: random scaling and translation.
  - Under ModelNet-C rules, augmentation must not mimic the test corruptions.
- **Consistency training:** make features for clean and corrupted views agree.
  - AugMix uses Jensen–Shannon divergence on predictions; PointCAT is the point-cloud relative.
  - Our implemented loss: `1 − cos(f_corrupt, stopgrad(f_clean))`.
  - The **stop-gradient** keeps the clean branch from being dragged toward the corrupted one.
- **Test-time adaptation (TTA):**
  - **BN-adapt** (re-estimate statistics);
  - **TENT** (minimise prediction entropy by updating BatchNorm γ, β at test time);
  - CloudFixer and MATE for point clouds.
  - All need test data or optimisation at test time. AdaGAM is amortised: it learns the adaptation and applies it in a single forward pass.

### 15.8 Training details worth knowing
- **SGD with momentum 0.9:** momentum accumulates past gradients, smoothing noisy updates.
- **Weight decay 2e-4:** L2 penalty that limits weight growth and reduces overfitting.
- **Cosine annealing:** `lr_t = lr_min + ½(lr_max − lr_min)(1 + cos(πt/T))`. A high LR early explores; a low LR late fine-tunes. That's why accuracy jumped in the last third of our training.
- **Label smoothing** (PointMLP's `cal_loss`): the target becomes (1 − ε) on the true class and ε/(C − 1) elsewhere. It prevents over-confident predictions and helps generalization.
- **Train acc 98.5% vs test 92.8%:** a normal generalization gap.
- **Determinism:** seeds plus cuDNN deterministic mode. GPU floating-point can still differ slightly across runs, so we report one seed with that caveat.

### 15.9 Measuring cost
- **Params:** number of learned weights (memory, storage).
- **FLOPs vs MACs:** one multiply-accumulate = 2 FLOPs. Papers mix the two, which is why 15.6 G (MACs) and 31.2 GFLOPs describe the same PointMLP.
- **Latency** depends on hardware and on non-FLOP operations (FPS, k-NN), so measure it; don't infer it from FLOPs.
- Where AdaGAM's parameters come from: per stage `2C·h + h·2C` weights with `h = max(16, C/r)`. Bigger C means bigger cost, so the Elite model's overhead percentage is larger (+6.72%).

### 15.10 Explainability toolbox (context for our two analyses)
- **Gradient saliency** (vanilla gradients), **Integrated Gradients** (averages gradients along a path from a baseline, more stable), **Grad-CAM** (gradient-weighted activations, mostly for CNNs).
- **Point-cloud specific:**
  - PcSN (ours; moving points to the centre ≈ deletion);
  - critical points in PointNet (points that survive the max-pool).
- **Evaluating explanations:** deletion and insertion curves (ours), sanity checks (randomising the weights should destroy the map). Plausible-looking pictures can be unfaithful, so always test faithfulness.
- **Representation analysis:**
  - CKA; SVCCA/PWCCA (an older CCA-based alternative, less reliable across widths);
  - **linear probes** (train a linear classifier on frozen features to test what information they contain; `probe_corruption.py` tests whether AdaGAM's context g encodes the corruption type);
  - **t-SNE** (2D visualization of feature clusters; distances between clusters aren't meaningful, so it is qualitative only).
- **Entropy** `H(p) = −Σ p log p`. It is maximal (ln N) for uniform attention, which is why the focus score is `1 − H/ln N`.

### 15.11 Statistics and honest reporting
- With one seed, typical run-to-run spread on ModelNet40 is around ±0.3–0.5 OA. Treat sub-1-point differences as ties.
- Trends across severities and large controlled effects (on/off) are more convincing than single numbers.
- Reporting the last epoch, not the best, avoids test-set selection bias.
- Report negative results (outlier attention, Jitter). It shows scientific maturity.

### 15.12 Tools used
- **PyTorch** (training), **h5py** (ModelNet-C `.h5` files), **matplotlib** (static figures), **Plotly** (interactive 3D), **Gradio** (web demo), **tmux/nohup** (keep jobs alive over SSH), **CUDA arch note** (Blackwell GPUs need a PyTorch build with CUDA ≥ 12.8).

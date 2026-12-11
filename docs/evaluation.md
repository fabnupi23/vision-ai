# Evaluation

Every number below was measured on **EuroSAT RGB** (27,000 images, 10 classes) with the
committed code. Training and measurement ran on a laptop CPU — Intel Core i7-13700HX, Windows 11,
Python 3.12, PyTorch 2.15.0 (CPU build), ONNX Runtime 1.32 — with 8 threads. Re-running on
other hardware or library versions can shift the networks' results slightly. The raw results are
in [`results/leaderboard.json`](results/leaderboard.json).

## Protocol

| Step | Choice |
|---|---|
| Split | Stratified by class, 70 / 15 / 15 (18,900 / 4,050 / 4,050 images), seed 42, **by near-duplicate group** |
| Model selection | Validation split only: logistic-regression strength, early stopping on macro F1, temperature, confidence threshold |
| Test split | Used once per model, for the numbers below |
| Metrics | Computed with the **served** classifier (ONNX Runtime or the NumPy baseline), not the PyTorch object |
| Input | 64×64 RGB, ImageNet mean/std normalisation; train-time augmentation: random flips and 90° rotations |

## Results (test split, 4,050 images)

| Model | Params | Accuracy | Macro F1 | ECE raw → calibrated | Coverage @ threshold | Acc. on accepted | Latency p50 / p95 (ms) | Train time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| eurosat-cnn | 288,746 | 0.9753 | 0.9747 | 0.0064 → 0.0035 | 0.960 @ 0.80 | 0.9902 | 0.52 / 0.58 | 1613 |
| eurosat-mobilenet | 1,528,106 | 0.9751 | 0.9736 | 0.0093 → 0.0047 | 0.951 @ 0.84 | 0.9930 | 0.61 / 0.63 | 405 |
| eurosat-baseline | 1,510 | 0.8119 | 0.8035 | 0.0240 → 0.0324 | 0.153 @ 0.99 \* | 0.9839 | 0.23 / 0.28 | 9 |

\* No threshold reached the 99 % precision target on validation (best: 98.3 %); 0.99 is the
fallback.

Latency is one image through the full `Predictor` (resize, normalise, inference, softmax)
in-process; it excludes HTTP. Model files: CNN 1.2 MB, MobileNetV3 6.4 MB (ONNX), baseline 8 KB.

### What the numbers say

**The small CNN and MobileNetV3 are tied.** Accuracy 0.9753 vs 0.9751. A paired exact McNemar
test on the 4,050 test images (`scripts/compare_models.py`) finds 66 images only the CNN gets
right and 65 only MobileNetV3 gets right: *p* = 1. There is no evidence that either is better.
The difference is cost: transfer learning reached the same accuracy in **405 s (15 epochs)**
against **1,613 s (20 epochs)** for the CNN from scratch — 4× less compute — while the CNN's
validation F1 was still rising at its last epoch, so its budget, not its capacity, capped it.

**Learned features matter.** The OpenCV-feature baseline reaches 0.81 accuracy; the CNN is right
on 700 images the baseline gets wrong and wrong on only 38 it gets right (McNemar *p* ≈ 10⁻¹⁵⁸).
Its weakest classes are Highway (F1 0.55), River (0.70) and PermanentCrop (0.71) — classes
defined by thin structures and layout, which colour histograms and gradient statistics cannot
capture.

**Hardest classes for the networks.** AnnualCrop, PermanentCrop and Pasture (CNN F1 0.959 /
0.960 / 0.966): agricultural classes that differ in field pattern more than in colour. The
largest confusions are PermanentCrop → HerbaceousVegetation (8) and Pasture → AnnualCrop (9).

**Calibration.** Temperature scaling halved the networks' expected calibration error
(0.0064 → 0.0035 and 0.0093 → 0.0047). For the baseline it made test ECE *worse*
(0.0240 → 0.0324): the temperature minimises validation negative log-likelihood, not ECE, and
the baseline was already reasonably calibrated. It is reported as measured.

**Abstention.** With the threshold chosen on validation for 99 % precision, the CNN answers
96.0 % of test images with 99.0 % accuracy and flags the other 4.0 %, on which it is right only
61 % of the time. The baseline can only be trusted on the 15 % of images it is surest about.

## ONNX parity

Every network is exported with the dynamo-based `torch.onnx.export` (dynamic batch axis) and
compared with PyTorch on 256 test images before it is bundled:

| Model | Max abs. logit difference | Same predictions |
|---|---:|---|
| eurosat-cnn | 7.2 × 10⁻⁶ | yes |
| eurosat-mobilenet | 1.8 × 10⁻⁴ | yes |

## Leakage check

The manifest step hashes all 27,000 images:

| Finding | Count |
|---|---:|
| Byte-identical duplicates | 0 |
| Flat images (thumbnail σ < 3 grey levels; matched by bytes only) | 4,344 — mostly SeaLake and Forest |
| Near-duplicate pairs among textured images (dHash ≤ 6 bits, thumbnail diff ≤ 3) | 14 |
| … across different labels | 0 |
| Groups kept together in one split | 5 groups, 18 images (largest: 7) |

Two of the pairs are **River** scenes that are visibly the same place in two acquisitions
(`River_1680`/`River_111`, `River_492`/`River_597`); with an image-level split they could land in
train and test. The other twelve are SeaLake patches that are almost entirely water with a small
strip of shore — grouping them is conservative and costs nothing.

Why the texture gate: without it, 27,253 pairs of images had *identical* dHashes — all
SeaLake, because a uniform water patch hashes to (nearly) all zeros. Those
are different places that only *look* alike at 64 px; chaining them would have merged thousands
of images into one group and broken the stratified split.

## Out-of-domain behaviour

The models only know these ten classes at this scale. Probing the API with two screenshots of a
web dashboard (not satellite images):

| Image | CNN | MobileNetV3 |
|---|---|---|
| Dashboard overview (1360×1387) | Residential 0.43 — flagged | Industrial 0.57 — flagged |
| Printable report (1360×2186) | **Highway 0.95 — not flagged** | AnnualCrop 0.46 — flagged |

Three of four are flagged as low confidence, but the CNN calls a document a highway at 95 %.
The flag measures uncertainty *among the known classes*; it is not an out-of-distribution
detector, and the API description and the interface say so.

An earlier version chose the threshold for 95 % precision. Both networks already exceed 95 %
overall, so their thresholds fell to 0 and none of these images was flagged; the target was
raised to 99 % and all three models retrained.

## Reproducing

```bash
visionai download && visionai prepare
visionai train baseline && visionai train mobilenet && visionai train cnn
visionai report
python scripts/compare_models.py eurosat-cnn eurosat-mobilenet
```

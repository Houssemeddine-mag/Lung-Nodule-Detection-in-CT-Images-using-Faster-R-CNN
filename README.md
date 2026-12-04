# Lung Nodule Detection in CT Images

**Mini Project Report — Group 1, SDSI, DeepLearning**
*Magra Houssem Eddine · Boulakroune Nada*

> We teach a computer to spot pulmonary nodules on CT slices. It is a research prototype, not a medical device — please don't let it diagnose your uncle. 🩻

**Deliverables:** [full PDF report](Lung_Nodule_Detection_Mini_Project_Report.pdf) · [presentation](Lung_Nodule_Detection_Presentation_v2.pptx) · two interactive Streamlit demos (instructions [below](#8-running-the-demos)).

---

## 1. Subject of the study 🎯

**The task:** given a 2D CT slice, draw an axis-aligned bounding box around every pulmonary nodule. Two source annotation classes are merged into one class — `nodule` — because this is a localization problem, not a subtype quiz.

**The study:** four detector families, one protocol, one leaderboard. Two are intentionally simple CNNs trained from scratch (the "how does a convolution even work?" baselines). Two use pretrained two-stage / transformer detectors. The final deliverable fuses the best of both worlds.

**Ground rules (kept deliberately boring so the results are not):**
- 102 images for training/validation, 18 strictly held-out test images.
- 5-fold stratified cross-validation, fixed seed `42`, same folds for every method.
- The test set is a one-take final exam: evaluated once, after configuration selection.
- Thresholds tuned on out-of-fold predictions only — never on the test set.
- Metrics: mAP50, mAP, precision, recall, F1, and false positives per image (FP/img).

---

## 2. Dataset and preprocessing 🩻

| Item | Value |
|---|---|
| Images | 120 CT slices (84 train, 18 validation, 18 test) |
| Boxes | 124 total (87 train, 18 validation, 19 test) |
| Labels | YOLO format: `class x_center y_center width height`, normalized to [0,1] |
| Classes | `0` and `1` → single `nodule` class |

**The preprocessing pipeline:**

1. Inventory and pair every image with its label file — no orphan detections allowed.
2. Audit for duplicates and inconsistent annotations; build a clean manifest.
3. Convert normalized YOLO boxes into absolute pixel coordinates.
4. Resize to each detector's input size: 416 px (plain CNNs), 800 px (original Faster R-CNN), 832 px / 576 px (App 2 branches).
5. Normalize pixels (to `[-1, 1]` for the CNNs) and convert to tensors.
6. Augment: flips, box-safe crop-zoom, brightness/contrast jitter where appropriate.
7. Build the same five stratified folds once and reuse them everywhere — a fair fight.

Notebooks: [original FRCNN + YOLO study](lung-nodule-detection-in-ct-images.ipynb) · [baseline v1](Baseline/baseline_cnn_models%2001/baseline-cnn-lung-nodule-detection-structured.ipynb) · [baseline v2](Baseline/baseline_cnn_models%2002/baseline-cnn-lung-nodule%202.0.ipynb) · [dataset exploration](preprocessing/lungdataexploration.ipynb).

---

## 3. Methods and tools ⚙️

| Method | Approach | Main tools | Training |
|---|---|---|---|
| **1. Baseline CNN v1** | Plain conv grid detector from scratch, 26×26 cells | PyTorch `nn`, `torchvision.ops`, `torchmetrics`, `ensemble-boxes` | 60 epochs, batch 8, AdamW 1e-3 |
| **2. Baseline CNN v2** | Same family, denser 52×52 grid, refined losses | Same stack + conv block without pooling | 120 epochs, batch 4, AdamW 5e-4 |
| **3. Faster R-CNN v2** | Two-stage detector, ResNet-50 FPN, custom anchors | `torchvision.models.detection`, EMA, WBF, Streamlit | 25 epochs, SGD 0.004, AMP, EMA 0.98 |
| **4. Tiny FRCNN + RF-DETR** | Cross-architecture consensus of two detector families | `rfdetr` (DINOv2 ViT), `transformers`, `torchvision`, WBF, Streamlit | 5 folds per branch, 4-way TTA |

**Shared inference tricks:**
- **TTA (test-time augmentation):** show the same image in several flipped orientations, then map the boxes back. Free accuracy, paid in extra compute.
- **WBF (Weighted Boxes Fusion):** instead of throwing away overlapping boxes, cluster them and average them into one better box. Think democratic voting for boxes.
- **5-fold ensembles:** one model per fold, fused at inference time.

---

## 4. The four models 🧠

### 4.1 Baseline CNN v1 — the humble starter

- Four convolution blocks (3→16→32→64→128 channels) + one extra conv + a 1×1 head → 26×26 grid (stride 16), ~0.25 M parameters.
- Each cell predicts objectness and `(x, y, w, h)`; box scale 62.4 px, NMS at IoU 0.5, top 30 boxes.
- Loss: weighted BCE (positive weight 20) + L1 × 5. No pretrained weights, no shortcuts.
- **Weights:** `Baseline/baseline_cnn_models 01/models/baseline_cnn_f0..f4.pt` — 5 files, 4.99 MB total.
- **Test:** mAP50 `0.174` · mAP `0.073` · P `0.242` · R `0.200` · F1 `0.200`. Useful as the lower bound; finds some nodules, also finds some ghosts.

### 4.2 Baseline CNN v2 — same idea, better habits

- Fourth conv block no longer pools → 52×52 grid (stride 8), 0.246 M parameters, output `[1, 5, 52, 52]`.
- Fixes literally marked in the notebook with `#new update`: epochs 60→120, batch 8→4, lr 1e-3→5e-4, stride 16→8, box scale 0.15→0.10, pos_weight 20→150, box loss 5→10, NMS 0.5→0.3, weight decay 1e-3→5e-3.
- **Weights:** `Baseline/baseline_cnn_models 02/models/baseline_cnn_f0..f4.pt` — 5 files, 4.99 MB total.
- **Test:** mAP50 `0.357` · mAP `0.178` · P `0.330` · R `0.484` · F1 `0.386`. Roughly double v1. ⚠️ The exported detector still decodes a 26×26 grid, so the demo needs the corrected decoder to reproduce these numbers.

### 4.3 App 1 — Faster R-CNN v2, the precision specialist

- `fasterrcnn_resnet50_fpn_v2` with COCO-pretrained backbone and a single-class box head; input 800 px.
- Custom anchors: sizes 16/32/64/128/256, ratios 0.5/1.0/2.0; 50 detections per image.
- 25 epochs, SGD + momentum + weight decay, warmup → cosine, mixed precision, EMA 0.98.
- 5 folds fused with WBF (IoU 0.5), optional horizontal-flip TTA.
- **Weights:** `app/first/models/frcnn_f0..f4.pt` — 5 files, 867 MB total.
- **Test:** ensemble mAP50 `0.679` · P `0.875` · R `0.368` · F1 `0.519`; single-model mean F1 `0.610`. Very precise, a little shy about recall.

### 4.4 App 2 — Tiny FRCNN + RF-DETR, the dream team

- Two branches: 5× Faster R-CNN Tiny (832 px, fine anchors, RPN `conv_depth=2`) + 5× RF-DETR Medium (DINOv2 ViT backbone, resolution 576).
- Four-way TTA (none / h / v / hv) and weighted WBF: RF-DETR `1.5`, Faster R-CNN `1.0`, IoU `0.45`.
- Config: `app 2/deliver_reliable/models/results/ensemble_config.json`.
- **Weights:** `models/frcnn/frcnn_tiny_f0..f4.pt` (867 MB) + `models/rfdetr/rfdetr_f0..f4.pth` (669 MB) = **1.54 GB** across ten files.
- **Test:** consensus + TTA mAP50 `0.726` · mAP `0.366` · P `0.750` · R `0.789` · F1 `0.769` at threshold 0.15; RF-DETR alone reaches mAP50 `0.719` with TTA.

---

## 5. Effect of the confidence threshold 🎚️

A detector outputs many scored boxes; the threshold decides which ones get a seat in the final answer. Same weights, different mood:

- **Lower threshold** → more nodules found (recall ↑), more false alarms (precision ↓).
- **Higher threshold** → fewer alarms (precision ↑), more misses (recall ↓).
- **mAP50 / mAP are threshold-free** — they judge the whole ranked list. Precision, recall, F1 and FP/img describe one chosen operating point.

| Method | Threshold(s) | Note |
|---|---|---|
| Baseline CNN v1 | 0.30 (app default) | tuned value was not recorded |
| Baseline CNN v2 | 0.92 tuned / 0.30 app | demo default differs from tuned |
| App 1 | 0.65 tuned / 0.15 app | 0.65 from out-of-fold tuning |
| App 2 consensus | 0.15 F1-opt / 0.25 low-FP | both stored in the config |

The same App 2 weights give two legitimate answers: at **0.15** → P 0.750, R 0.789, F1 0.769, 0.278 FP/img; at **0.25** → P 0.812, R 0.684, F1 0.743, 0.167 FP/img. Neither is "the best" in isolation — pick the operating point that matches the use case. The Streamlit sliders let you play with exactly this trade-off.

---

## 6. Comparative study 📊

**Held-out test set, best reported variant per method:**

| Method | mAP50 | mAP | Precision | Recall | F1 | FP/img | Weights |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline CNN v1 | 0.174 | 0.073 | 0.242 | 0.200 | 0.200 | — | 4.99 MB |
| Baseline CNN v2 | 0.357 | 0.178 | 0.330 | 0.484 | 0.386 | — | 4.99 MB |
| App 1 FRCNN ensemble | 0.679 | 0.322 | **0.875** | 0.368 | 0.519 | — | 867 MB |
| App 1 FRCNN single (mean) | 0.577 | 0.269 | 0.682 | 0.558 | 0.610 | — | 867 MB |
| App 2 RF-DETR + TTA | 0.719 | **0.382** | 0.765 | 0.684 | 0.722 | 0.222 | 669 MB |
| App 2 consensus + TTA (0.15) | **0.726** | 0.366 | 0.750 | **0.789** | **0.769** | 0.278 | 1.54 GB |
| App 2 consensus + TTA (0.25) | **0.726** | 0.366 | **0.812** | 0.684 | 0.743 | **0.167** | 1.54 GB |

**Why mAP50 matters here:** it does not move when you slide the threshold, so it is the fair way to compare *detector quality*. F1 and recall describe a *chosen operating point*. Reporting both tells the whole story instead of half of it.

- **Recall & F1:** CNNs find 20–48% of nodules; App 1's ensemble is precise but misses many (0.368 recall); RF-DETR lifts recall to 0.684; the consensus reaches 0.789 / 0.769.
- **Precision:** App 1's ensemble is the precision champion (0.875); the consensus has a dedicated low-FP mode (0.812 precision, 0.167 FP/img).
- **Progression:** 0.174 → 0.726 mAP50 from first baseline to final ensemble (+0.552). Baseline v2 alone doubles v1.
- **Cost:** the strong methods are heavy — 867 MB and 1.54 GB of weights versus ~5 MB per CNN.

Full tables, figures and discussion live in the [PDF report](Lung_Nodule_Detection_Mini_Project_Report.pdf).

---

## 7. Conclusion 🏁

Four detectors, one protocol, one clear message: simple CNNs give a reproducible lower bound, pretrained two-stage detectors bring precision, transformer detection brings recall, and cross-architecture fusion wins on balance. The threshold is part of the result — tune it on validation data, then report it next to every metric. The final app ships both an F1-optimal and a low-false-positive operating point for the same ten models.

---

## 8. Running the demos 🚀

```powershell
# Original Faster R-CNN v2 ensemble
cd "app/first"
pip install -r requirements.txt
streamlit run app.py

# Final Tiny-Nodule FRCNN + RF-DETR consensus
cd "app 2/deliver_reliable"
pip install -r requirements.txt
streamlit run app.py
```

Upload a CT slice and watch the boxes appear. Optional YOLO-format label files overlay ground truth in green. The final app adds three inference modes and two operating points.

> Heads up: `app 2/deliver_reliable/requirements.txt` pins `huggingface-hub<2.0` because `transformers`, `tokenizers` and `datasets` all require it. A hub 2.x upgrade breaks the import with a rather dramatic error.

---

## 9. Repository map 🗂️

```text
Baseline/                            Two from-scratch CNN baselines (code, notebooks, weights, results)
  baseline_cnn_models 01/             First CNN: 26x26 grid, 60 epochs
  baseline_cnn_models 02/             Refined CNN: 52x52 grid, 120 epochs
app/first/                            Original Faster R-CNN v2 app and fold weights
app/results/                          Original study test metrics
app/yolo_baseline/                    Selected YOLOv8 s640 fold weights
app 2/deliver_reliable/               Final deliverable: Tiny-Nodule FRCNN + RF-DETR consensus app
  models/frcnn/                       5 Faster R-CNN v2 Tiny-Nodule weights
  models/rfdetr/                      5 RF-DETR Medium weights
  models/results/                     OOF comparison, test metrics, operating points
Full data/                            Source dataset archive
preprocessing/                        Dataset exploration notebook and archive
CT images/                            Sample CT slices used in the demos
lung-nodule-detection-in-ct-images.ipynb   Original FRCNN + YOLO study
Lung_Nodule_Detection_Mini_Project_Report.pdf
Lung_Nodule_Detection_Presentation_v2.pptx
```

All `.pt` / `.pth` weights are tracked with **Git LFS** — install Git LFS before cloning or the models will be tiny text pointers instead of actual brains.

## Scope and limitations ⚠️

- 2D slices only; no cross-slice consistency, no full-volume reasoning.
- Small dataset (120 images) → noticeable fold-to-fold variance.
- Single class; nodule subtypes are not distinguished.
- Baseline v2's exported detector uses the v1 grid resolution (see §4.2).
- Research prototype. Not a medical device. No clinical decisions, please. 🙂

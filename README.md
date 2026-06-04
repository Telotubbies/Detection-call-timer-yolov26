# 📷 Detection-call-timer-yolov26

> **Production-grade phone-call detection & event timer from overhead CCTV footage**  
> Built on [YOLO v26x](https://github.com/ultralytics/ultralytics) · 3-class detection · 2-phase transfer learning · BoTSORT tracking

---

## 🎯 Overview

This system detects whether a person is on a phone call by analysing overhead CCTV footage in real time.  
It detects three object classes per frame, then applies a spatial proximity rule to infer call activity:

```
Head ──proximity──► Phone   →  CALLING  🔴
Head              ✗ Phone   →  not calling 🟢
```

**Outputs per video**
- Annotated MP4 with coloured bounding boxes
- Per-person phone-call event log (start time, end time, duration)
- JSON summary (`tracking_results.json`)

---

## 🏗️ System Architecture

```
CCTV Video
    │
    ▼
┌─────────────────────────────┐
│  YOLO v26x  (3-class det.)  │  Head / People / Phone
└────────────┬────────────────┘
             │ detections per frame
             ▼
┌─────────────────────────────┐
│  BoTSORT Tracker            │  assigns persistent track_id
└────────────┬────────────────┘
             │ tracked detections
             ▼
┌─────────────────────────────┐
│  Phone-Call Logic           │
│  1. Match head → person     │
│  2. Nearest phone to head   │
│  3. dist < 0.5 × head_diag  │
└────────────┬────────────────┘
             │ phone_call events
             ▼
┌─────────────────────────────┐
│  Event Timer                │  start/end/duration per person
└─────────────────────────────┘
```

---

## 📁 Project Structure

```
LoadingRoomv3 -P.H.P-.yolo26/
│
├── phone_call_detection.ipynb     # Main notebook (EDA → Train → Eval → Track)
├── run_tracking_test.py           # Standalone inference script (3 videos)
├── data.yaml                      # Dataset config (3 classes)
├── requirements.txt               # Python dependencies
│
├── train/images & labels/         # Training split  (405 images)
├── valid/images & labels/         # Validation split ( 90 images)
├── test/images  & labels/         # Test split       ( 84 images)
│
├── runs/detect/runs/
│   ├── train/yolo26x_phase1/      # Phase 1 checkpoints & curves
│   ├── train/yolo26x_phase2/      # Phase 2 checkpoints & curves  ← best.pt
│   └── eval/yolo26x_test/         # Test-set evaluation artefacts
│
├── output_videos/                 # Annotated output videos
├── tracking_results.json          # Phone-call events (all 3 videos)
│
└── section*.png                   # Notebook visualisation exports
```

---

## 🗃️ Dataset

| Split | Images | Head | People | Phone |
|-------|-------:|-----:|-------:|------:|
| Train |    405 |  284 |    223 |    26 |
| Valid |     90 |   63 |     49 |     5 |
| Test  |     84 |  100 |    100 |    87 |
| **Total** | **579** | **447** | **372** | **118** |

- Source: [Roboflow — LoadingRoomv3 (P.H.P)](https://roboflow.com)  
- Format: YOLOv8 bounding-box labels  
- Camera: Overhead CCTV, resolution 640 × 360

### Dataset Statistics
![Dataset Stats](section1_dataset_stats.png)
![Dataset Samples](section1_samples.png)

---

## 🔬 Augmentation Pipeline

Custom Albumentations pipeline applied only to training data:

| Transform | Parameters |
|-----------|-----------|
| HorizontalFlip | p = 0.5 |
| RandomBrightnessContrast | ±20% |
| HueSaturationValue | hue ±10, sat ±20, val ±20 |
| GaussNoise | var limit 10–50 |
| Blur | kernel 3–5 |
| SafeRandomCrop | min area 0.8 |
| CLAHE | clip limit 2, p = 0.3 |

![Augmentation Examples](section3_augmentation.png)

---

## 🚀 Training Pipeline — 2-Phase Strategy

Training on a small dataset (405 images) with a large model (YOLO v26x) requires careful regularisation.  
A **freeze-then-fine-tune** approach is used to avoid catastrophic forgetting of COCO pre-training.

### Phase 1 — Train Head Only (backbone frozen)

| Parameter | Value |
|-----------|-------|
| Base weights | `yolo26x.pt` (COCO pretrained) |
| Frozen layers | 0 – 9 (backbone) |
| Epochs | 80 |
| Image size | 640 px |
| Batch | 2 |
| Optimizer | AdamW |
| LR₀ | 0.001 |
| Cosine LR decay | ✓ |
| Dropout | 0.0 |
| Multi-scale | False |

**Why:** The COCO backbone already encodes strong low-level features. Freezing it prevents early over-fitting while the detection head adapts to 3 CCTV classes.

![Phase 1 Results](runs/detect/runs/train/yolo26x_phase1/results.png)

| Phase 1 Curves | |
|---|---|
| ![P1 F1](runs/detect/runs/train/yolo26x_phase1/BoxF1_curve.png) | ![P1 PR](runs/detect/runs/train/yolo26x_phase1/BoxPR_curve.png) |
| ![P1 Confusion](runs/detect/runs/train/yolo26x_phase1/confusion_matrix_normalized.png) | |

---

### Phase 2 — Full Fine-Tune (all layers unfrozen)

| Parameter | Value |
|-----------|-------|
| Base weights | Phase 1 `best.pt` |
| Frozen layers | 0 (none) |
| Epochs | 100 (patience 30) |
| Image size | 640 px |
| Batch | 4 |
| Optimizer | AdamW |
| LR₀ | 0.0001 (10× lower) |
| Cosine LR decay | ✓ |
| Save period | every 10 epochs |

**Why:** A 10× lower LR prevents the backbone from drifting too fast while still allowing domain adaptation to overhead CCTV imagery.

![Phase 2 Results](runs/detect/runs/train/yolo26x_phase2/results.png)

| Phase 2 Curves | |
|---|---|
| ![P2 F1](runs/detect/runs/train/yolo26x_phase2/BoxF1_curve.png) | ![P2 PR](runs/detect/runs/train/yolo26x_phase2/BoxPR_curve.png) |
| ![P2 Confusion](runs/detect/runs/train/yolo26x_phase2/confusion_matrix_normalized.png) | |

#### Phase 2 — Final Validation Metrics (epoch 100)

| Metric | Value |
|--------|-------|
| Precision | **0.882** |
| Recall | **0.824** |
| mAP@50 | **0.869** |
| mAP@50-95 | **0.711** |

---

## 📊 Evaluation — Test Set

Evaluated on the held-out test split (84 images, 287 instances) after training completes.

### Per-Class Results

| Class | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
|-------|-------:|----------:|----------:|-------:|-------:|----------:|
| **Head** | 78 | 100 | 0.752 | 0.440 | 0.404 | 0.300 |
| **People** | 78 | 100 | 0.818 | 0.360 | 0.335 | 0.250 |
| **Phone** | 65 | 87 | 0.907 | **0.782** | **0.752** | **0.563** |
| **All** | 84 | 287 | 0.826 | 0.527 | 0.497 | 0.371 |

### Analysis

| Observation | Cause | Mitigation |
|-------------|-------|-----------|
| Phone P/R both high | Small class but distinctive appearance | ✅ Good |
| Head/People Recall low | Small overhead silhouettes at `imgsz=640` | Retrain @ 1280 |
| Head Recall < People Recall | Heads more occluded / partially visible | Add background negatives |

### Evaluation Curves

| Curve | |
|---|---|
| ![F1](runs/detect/runs/eval/yolo26x_test/BoxF1_curve.png) | ![PR](runs/detect/runs/eval/yolo26x_test/BoxPR_curve.png) |
| ![Precision](runs/detect/runs/eval/yolo26x_test/BoxP_curve.png) | ![Recall](runs/detect/runs/eval/yolo26x_test/BoxR_curve.png) |

### Confusion Matrix

![Confusion Matrix](runs/detect/runs/eval/yolo26x_test/confusion_matrix_normalized.png)

### Prediction Samples

| Labels | Predictions |
|--------|-------------|
| ![lbl0](runs/detect/runs/eval/yolo26x_test/val_batch0_labels.jpg) | ![pred0](runs/detect/runs/eval/yolo26x_test/val_batch0_pred.jpg) |
| ![lbl1](runs/detect/runs/eval/yolo26x_test/val_batch1_labels.jpg) | ![pred1](runs/detect/runs/eval/yolo26x_test/val_batch1_pred.jpg) |

---

## 🖥️ Hardware

| Component | Spec |
|-----------|------|
| GPU | NVIDIA GeForce RTX 3080 Ti (12 GB VRAM) |
| CUDA | 12.1 |
| PyTorch | 2.5.1+cu121 |
| Ultralytics | latest |
| OS | Ubuntu 22.04 |

---

## ⚙️ Installation

```bash
# 1. Clone
git clone https://github.com/Telotubbies/Detection-call-timer-yolov26.git
cd Detection-call-timer-yolov26

# 2. Create venv
python3 -m venv .venv && source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🎬 Run Tracking on Videos

```bash
python3 run_tracking_test.py
```

**Config** (top of `run_tracking_test.py`):

```python
VIDEOS    = [Path("your_video.mp4"), ...]
CONF      = 0.15          # global conf threshold
CONF_HEAD = 0.10          # lower → catch small/distant heads
CONF_PHONE = 0.20
HEAD_MAX_FRAC = 0.25      # max head box size (fraction of frame)
TRACKER   = "botsort.yaml"
SHOW_REALTIME = True      # requires opencv-python (not headless)
```

**Output**:
```
output_videos/
  output_<video_name>.mp4   ← annotated video

tracking_results.json       ← event log
```

**Legend** (bounding box colours):

| Colour | Meaning |
|--------|---------|
| 🟥 Red | Person — **on phone call** |
| 🟩 Green | Person — not calling |
| 🟪 Magenta | Head |
| 🟨 Yellow | Phone |

---

## 📓 Notebook Sections

| Section | Description |
|---------|-------------|
| 1 | Dataset inspection & statistics |
| 2 | Data cleaning (duplicate / corrupt check) |
| 3 | Augmentation pipeline & visualisation |
| 4 | 2-phase YOLO v26x training |
| 5 | Small-object (SAHI) analysis |
| 6 | Evaluation on test set |
| 7 | Phone-call detection logic (post-processing) |
| 8 | BoTSORT tracking + event timer |
| 9 | Phone-call event timeline visualisation |

---

## 📦 Phone-Call Event Logic

```python
# Per-frame spatial rule
for person in detected_persons:
    head  = best_matching_head(person)          # head centre inside person bbox
    phone = nearest_phone_to_head(head)         # minimum distance
    norm_dist = dist(head, phone) / head_diagonal
    phone_call = norm_dist < PHONE_DIST_THRESHOLD  # default 0.5
```

Timeline output (`tracking_results.json`):

```json
{
  "events": [
    {
      "person_id": 3,
      "phone_call_start": 4.0,
      "phone_call_end": 29.0,
      "phone_call_duration": 25.0
    }
  ]
}
```

---

## 📈 Phone-Call Timeline

![Timeline](section9_timeline.png)

---

## 🔧 Recommended Improvements

| Priority | Action |
|----------|--------|
| High | Retrain at `imgsz=1280` (batch=2) → +Recall for Head/People |
| High | Add 100–200 CCTV background frames (empty labels) → −FP |
| Medium | Hard-negative mining on COCO (no person/phone images) |
| Medium | Tune `PHONE_DIST_THRESHOLD` per camera FOV |
| Low | Export to TensorRT for edge deployment |

---

## 📄 License

MIT © 2026 Telotubbies

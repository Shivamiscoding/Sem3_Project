# 🩺 MedVision AI — Complete Model, Test & Development Report

---

## 1. Executive Summary

**MedVision AI** is a dark-themed, native desktop medical imaging diagnostic assistant built with **PyQt6**, **PyTorch**, **TorchXRayVision (DenseNet121)**, **Grad-CAM Explainable AI**, and **Google Gemini Vision API**.  
It accepts medical radiographs (Chest X-rays and Bone X-rays), detects anomalies such as **Pneumonia, Cardiomegaly, Pleural Effusion, Pneumothorax, Atelectasis, and Bone Fractures**, highlights the exact affected anatomical region via a **Grad-CAM heatmap**, and generates a **6th-grade-level, plain-language patient report** with urgency guidance and doctor discussion questions.

---

## 2. How It Was Developed (Development Lifecycle)

MedVision AI was developed in four structured engineering phases:

### Phase 1: Environment & Dependency Setup
- Created an isolated **Python 3.11** virtual environment (`.venv`) using `uv` for deterministic dependency management on macOS ARM64.
- Installed core ML, computer vision, AI API, and desktop GUI packages:
  - `torch==2.15.0`, `torchvision==0.29.2`, `torchxrayvision==1.5.7`
  - `opencv-python-headless==5.1.0.95`, `pillow==13.0.0`, `scikit-image==0.26.0`
  - `google-genai==3.6.1`, `python-dotenv==1.2.4`
  - `PyQt6==6.12.1`, `PyQt6-Qt6==6.12.1`, `qtawesome==1.4.2`

### Phase 2: Medical Vision Model & Explainable AI (`vision/detector.py`)
- **Initial Prototype**: Started with a ResNet50 backbone + heuristic radiological priors. Testing on real downloaded pneumonia radiographs revealed that hardcoded pixel thresholds misclassified real pneumonia X-rays as cardiomegaly.
- **Production Upgrade**: Replaced the prototype with **TorchXRayVision `densenet121-res224-all`** — a 121-layer Dense Convolutional Network pretrained on large-scale clinical datasets:
  - **NIH ChestX-ray14**
  - **CheXpert (Stanford)**
  - **PadChest**
  - **MIMIC-CXR**
  - **RSNA / Kaggle Pneumonia**
- **Namespace Conflict Resolution**: Renamed our local package from `model/` to `vision/` so it would not shadow `torchxrayvision`'s internal `jfhealthcare/model` imports, and cached weights locally inside `vision/weights/`.
- **Image Normalization**: Implemented `cv2.normalize(gray, None, -1024.0, 1024.0, cv2.NORM_MINMAX)` so any uploaded JPEG/PNG radiograph is mapped cleanly into the `[-1024, 1024]` dynamic range expected by DenseNet121.
- **Grad-CAM Localization**: Hooked forward and backward passes on `xrv_model.features.denseblock4` to compute gradient-weighted class activation maps, rendered with `cv2.COLORMAP_JET` and alpha-blended onto the original scan.

### Phase 3: Dual-Brain Plain-Language Report Engine (`report/generator.py`)
- Built a **dual-mode clinical report generator**:
  1. **Google Gemini Vision API (Free Tier)**: Sends the radiograph + local DenseNet121 findings with a 12-second timeout (`http_options={"timeout": 12000}`) and structured JSON output, enforcing 6th-grade everyday language without medical jargon.
  2. **Offline Clinical Knowledge Engine**: Automatically activates if the Gemini API key is missing, offline, or temporarily overloaded (`503 UNAVAILABLE`), ensuring zero downtime or UI hangs.

### Phase 4: Native Dark-Themed Desktop UI (`ui/`, `main.py`)
- Migrated from an initial web prototype to a native **PyQt6 desktop application** (`main.py`) suitable for college/clinical submission.
- **4-Page Architecture**:
  - **Analyze Image (`ui/pages/analyze_page.py`)**: Compact drag-and-drop uploader, 3-panel visualization (Original, AI Focus Map, Highlighted View), live **Heatmap Overlay Blend slider**, **Clear** button, inline **💡 In Simple Words** summary card, Primary Finding badge, and Condition Confidence progress bars.
  - **Report Viewer (`ui/pages/report_page.py`)**: 6-card metadata grid, 4-tab layout (Summary, Symptoms & Action, Doctor Questions checklist, Full Report), `.txt` export, and clipboard copy.
  - **Sample Library (`ui/pages/samples_page.py`)**: Balanced 2×2 grid of real clinical and reference test cases with 1-click **Load & Analyze**.
  - **Settings (`ui/pages/settings_page.py`)**: Gemini API key management (`.env` persistence), language selector (English, Hindi, Spanish, French, Arabic), default Grad-CAM blend slider, and model metadata.
- **QSS Styling Fix (`ui/dark_theme.qss`)**: Removed universal `QWidget` background inheritance that caused dark rectangular boxes around `QLabel` and `QCheckBox` text, replacing it with transparent text widgets over `#0B0F17` / `#131926` dark surfaces.
- **Background Threading (`ui/workers.py`)**: Offloaded model inference and Gemini API calls to `AnalysisWorker(QThread)` so the UI stays responsive.

---

## 3. Model Architecture & Training Pipeline

### Architecture Overview
```
Input Radiograph (JPEG/PNG/BMP)
  │
  ▼  Grayscale → Min-Max Normalize [-1024, 1024] → Resize 224×224
TorchXRayVision DenseNet121 (densenet121-res224-all)
  ├──► 18 Clinical Pathology Logits ──► Mapped to 7 MedVision Categories
  └──► denseblock4 Hooks (Grad-CAM) ──► Spatial Heatmap + Anatomical Region
```

### Target Conditions & Severity Mapping
| Category | Mapped XRV Pathologies | Severity Level |
| :--- | :--- | :--- |
| **Normal** | Inverse of `max(anomaly_probs)` | Normal |
| **Pneumonia / Infiltration** | `Pneumonia`, `Consolidation`, `Infiltration`, `Lung Opacity` | Moderate to High |
| **Cardiomegaly (Enlarged Heart)** | `Cardiomegaly`, `Enlarged Cardiomediastinum` | Moderate |
| **Pleural Effusion (Fluid in Lungs)** | `Effusion` | Moderate to High |
| **Pneumothorax (Collapsed Lung)** | `Pneumothorax` | Urgent / High |
| **Atelectasis (Partial Lung Collapse)** | `Atelectasis` | Mild to Moderate |
| **Bone Fracture / Dislocation** | `Fracture` | Urgent / High |

### Fine-Tuning Pipeline (`train.py` & `data/dataset_loader.py`)
- Supports custom folder datasets (`Normal/`, `Pneumonia/`, `Cardiomegaly/`, `Bone_Fracture/`, etc.) with medical augmentations (`RandomCrop`, `RandomHorizontalFlip`, `RandomRotation(10°)`, `ColorJitter`).
- Freezes early DenseNet blocks and fine-tunes `denseblock4`, `norm5`, and a 7-class `custom_head` (`Dropout(0.25) → Linear(1024, 7)`) using `AdamW` + `CosineAnnealingLR`.
- **Verified Training Run** (`train.py --epochs 3 --batch_size 4 --lr 5e-4` on 20 samples: 16 train / 4 val):
  - Epoch 1: Train Loss `1.9712`, Train Acc `6.2%`, Val Acc `25.0%`
  - Epoch 2: Train Loss `1.9085`, Train Acc `31.2%`, Val Acc `25.0%`
  - Epoch 3: Train Loss `1.8558`, Train Acc `25.0%`, Val Acc `50.0%` → Saved checkpoint to `vision/weights/medical_anomaly_model.pt` in `2.3s`.

---

## 4. Multi-Disease & Fracture Test Report

All tests were executed directly against `MedVisionDetector` and `generate_patient_report` on CPU:
- **Model Load Time**: `166.2 ms`

| Test Case | Image Size | Inference Time | Primary AI Finding | Confidence | Grad-CAM Region | Top-3 Condition Scores | Plain-Language Report Title |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Pneumonia (Real Chest X-Ray)** | `1036×885` | `203.8 ms` | **Pneumonia / Infiltration** | `64.4%` | Middle Right Lung Area | Pneumonia (`64.4%`), Fracture (`60.3%`), Atelectasis (`58.7%`) | *Possible Lung Infection (Pneumonia)* |
| **Cardiomegaly (NIH ChestX-ray8)** | `512×512` | `117.5 ms` | **Cardiomegaly (Enlarged Heart)** | `62.7%` | Heart & Central Chest | Cardiomegaly (`62.7%`), Atelectasis (`50.6%`), Pneumonia (`45.9%`) | *Heart Appears Slightly Larger Than Usual* |
| **Normal Chest Radiograph** | `512×512` | `113.8 ms` | **Normal** | `79.3%` | Lower Right Lung Area | Normal (`79.3%`), Fracture (`20.7%`), Cardiomegaly (`1.3%`) | *Everything Looks Clear (Normal Scan)* |
| **Forearm Bone Fracture** | `512×512` | `113.0 ms` | **Bone Fracture / Dislocation** | `52.8%` | Upper Left Bone Area | Fracture (`52.8%`), Pneumothorax (`50.0%`), Normal (`28.3%`) | *Possible Broken Bone (Fracture)* |

### UI & Controls Verification
- Verified `MedVisionMainWindow` initialization, sample loading, `_on_complete` rendering, live `_on_alpha_live_change(70)` overlay blending, and `_clear_scan()` reset — all passed with exit code `0`.

---

## 5. Project File Map

| File | Role |
| :--- | :--- |
| `main.py` | Desktop application entry point |
| `run.sh` | One-click launcher script |
| `vision/detector.py` | DenseNet121 anomaly classifier + Grad-CAM engine |
| `report/generator.py` | Gemini Vision API + offline plain-language report generator |
| `train.py` | PyTorch fine-tuning script for custom datasets |
| `data/dataset_loader.py` | Dataset loader & medical image augmentations |
| `download_dataset.py` | Sample & mini training dataset generator |
| `ui/dark_theme.qss` | Dark theme stylesheet |
| `ui/main_window.py` | Main window, sidebar navigation & header |
| `ui/workers.py` | `QThread` background inference worker |
| `ui/pages/analyze_page.py` | Upload, 3-panel Grad-CAM viewer, live slider & summary |
| `ui/pages/report_page.py` | 4-tab plain-language report viewer & TXT export |
| `ui/pages/samples_page.py` | 2×2 sample library with 1-click load & analyze |
| `ui/pages/settings_page.py` | API key, language, and overlay settings |

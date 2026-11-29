# 🩺 MedVision AI: Medical Radiograph Anomaly Detector & Patient-Friendly Reporting

**MedVision AI** is an end-to-end intelligent medical imaging system that detects abnormalities (such as pneumonia, fractures, cardiomegaly, pleural effusion, and pneumothorax) in medical radiographs (Chest X-rays and bone scans), visualizes them with **Grad-CAM heatmaps**, and translates the findings into an empathetic, **easy-to-understand plain-language report** for patients.

---

## 🌟 Key Features

1. **🔬 Explainable Anomaly Detection (Grad-CAM)**:
   - Deep neural network classifier (ResNet50 backbone) analyzing chest and musculoskeletal radiographs.
   - Computes **Gradient-weighted Class Activation Mapping (Grad-CAM)** to highlight the exact anatomical region of the anomaly on the image.
   - Real-time adjustable heatmap transparency slider.

2. **📋 Simple-Language Patient Report**:
   - Eliminates intimidating medical jargon or explains it clearly with analogies.
   - **Urgency Indicator**: Color-coded severity tags (Normal, Moderate, Urgent).
   - **Actionable Next Steps**: Recommended doctor consultation timelines.
   - **Doctor Questions Checklist**: Specific questions patients can take to their next appointment.
   - Multilingual support (English, Spanish, Hindi, French).
   - Downloadable patient report (.txt).

3. **🧠 Dual Cognitive Brain (Free API & Offline Engine)**:
   - **Free Google Gemini API (AI Studio)**: Integrates Google's multimodal Gemini Vision model for comprehensive medical reasoning.
   - **Built-in Offline Clinical Explainer**: Works 100% out-of-the-box even without an API key or internet access.

4. **🏋️ Downloadable Dataset & Training Pipeline**:
   - `train.py`: Full PyTorch training and fine-tuning pipeline with data augmentation and checkpoint saving.
   - `download_dataset.py`: Generates and configures sample radiographs and training directories.
   - Compatible with NIH ChestX-ray8, Kaggle Pneumonia, and Stanford MURA datasets.

5. **🎨 Modern, Intuitive Web UI**:
   - Responsive Streamlit interface with drag-and-drop image upload and 1-click preset sample radiographs.

---

## 📁 Project Structure

```
MedVision/
├── app.py                      # Main Streamlit Web Application
├── run.sh                      # One-click launch script
├── requirements.txt            # Python dependencies
├── model/
│   ├── __init__.py
│   ├── detector.py             # ResNet50 Classifier & Grad-CAM Visualizer
│   └── weights/                # Saved model checkpoints (.pt)
├── report/
│   ├── __init__.py
│   └── generator.py            # Free Gemini Vision API & Offline Clinical Engine
├── data/
│   ├── __init__.py
│   ├── dataset_loader.py       # PyTorch Dataset loader & augmentations
│   ├── samples/                # Ready-to-test preset medical scans
│   └── train_dataset/          # Medical image categories for training
├── download_dataset.py         # Sample generator and dataset preparation tool
└── train.py                    # PyTorch fine-tuning and training pipeline
```

---

## 🚀 Quick Start Guide

### 1. Launch the Application
Run the one-click launch script:
```bash
./run.sh
```
Or run directly with Streamlit:
```bash
.venv/bin/streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### 2. Testing with Preset Medical Scans
You do not need an image file to start! In the left sidebar under **"Quick-Load Medical Samples"**, click any of the preset buttons:
- 🫁 **Normal Chest X-ray**
- 🦠 **Pneumonia (Infiltration)**
- 🫀 **Cardiomegaly (Enlarged Heart)**
- 🦴 **Bone Fracture (Forearm)**

The AI will immediately analyze the scan, render the Grad-CAM heatmap overlay, and output the plain-language report.

---

## 🔑 Configuring the Free Gemini Vision API (Optional)

MedVision works completely offline with its built-in clinical rule engine. To activate the Google Gemini Vision multimodal cognitive brain:
1. Get a free API key at [Google AI Studio](https://aistudio.google.com/app/apikey).
2. Enter the key in the left sidebar of the MedVision web UI, or set it as an environment variable:
   ```bash
   export GEMINI_API_KEY="your_api_key_here"
   ```

---

## 🏋️ Training / Fine-Tuning on Custom Datasets

You can train the model on any downloadable medical dataset (such as Kaggle Chest X-Ray Pneumonia, NIH ChestX-ray8, or MURA):

1. Organize your dataset directory:
   ```
   dataset/
     Normal/
       img1.jpg, img2.jpg...
     Pneumonia/
       img1.jpg, img2.jpg...
     Cardiomegaly/
       img1.jpg, img2.jpg...
     Bone_Fracture/
       img1.jpg, img2.jpg...
   ```
2. Run the training pipeline:
   ```bash
   .venv/bin/python train.py --data_dir data/train_dataset --epochs 5 --batch_size 4
   ```
The trained weights will be saved automatically to `model/weights/medical_anomaly_model.pt` and loaded by the UI.

---

## ⚖️ Medical Disclaimer
*MedVision AI is built for educational, research, and assistive screening purposes. It is not a substitute for formal radiological evaluation or physician diagnosis. In medical emergencies, always contact local emergency services immediately.*

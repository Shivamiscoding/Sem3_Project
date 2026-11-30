"""
MedVision AI — PyQt6 Workers for Background Threading.
Keeps the UI responsive during model inference and report generation.
Uses Gemini Vision API for primary detection (all conditions including fractures),
with TorchXRayVision DenseNet121 as a local fallback for Grad-CAM heatmaps.
"""

import io
import json
import os
import re
import urllib.error
import urllib.request
import base64
from PyQt6.QtCore import QThread, pyqtSignal
from PIL import Image
import traceback


def _call_gemini_detect(image: Image.Image, api_key: str, language: str) -> dict | None:
    """
    Call Gemini Vision API directly for detection — returns full structured result
    including primary_finding, confidence, severity, focus_point, conditions, report.
    Returns None if API is unavailable.
    """
    if not api_key:
        return None

    try:
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=88)
        b64_data = base64.b64encode(buf.getvalue()).decode("utf-8")

        prompt = f"""You are an expert radiologist AI. Analyze this medical X-ray image very carefully.

STEP 1 — IDENTIFY THE BODY PART:
Determine what this X-ray shows: Chest (lungs + heart visible) OR Bone/Limb (arm, leg, hand, foot, hip, knee, spine, etc.)

STEP 2 — BODY-PART RULES (strictly follow):

If BONE/LIMB X-ray (NOT a chest X-ray):
  → Set Pneumonia, Cardiomegaly, Pleural Effusion, Pneumothorax, Atelectasis ALL to probability 0
  → ONLY report Normal bone or Bone Fracture / Dislocation
  → If you see ANY crack, break, or misalignment in the bone → primary_finding = "Bone Fracture / Dislocation"

If CHEST X-ray:
  → Look for lung cloudiness (pneumonia), heart size (cardiomegaly), fluid, air pockets
  → Only report fracture if you clearly see a broken rib or clavicle
  → Do NOT report pneumonia unless you clearly see white cloudy patches in lung fields

STEP 3 — PROBABILITIES:
- Base ALL probabilities on what you actually see. Primary finding MUST have the highest probability.
- Impossible conditions for the body part shown MUST be 0.

The local model detected: {detection_result.primary_finding} in {detection_result.anatomical_region}.
Look at the image yourself — if you clearly see something different, report what you actually see.

Write the report in {language} using simple everyday words (6th-grade level).
Return ONLY valid JSON (no markdown):
{{
  "xray_type": "<Chest X-ray | Bone/Limb X-ray | Spine X-ray | Skull X-ray | Other>",
  "primary_finding": "<Normal | Pneumonia / Infiltration | Cardiomegaly (Enlarged Heart) | Pleural Effusion (Fluid in Lungs) | Pneumothorax (Collapsed Lung) | Atelectasis (Partial Lung Collapse) | Bone Fracture / Dislocation>",
  "confidence": <60-97>,
  "severity": "<Normal | Mild to Moderate | Moderate | Moderate to High | Urgent / High>",
  "anatomical_region": "<specific region e.g. Right Femur Mid-Shaft, Lower Left Lung, Cardiac Shadow, Left Wrist>",
  "focus_point": {{"x": <0.0-1.0>, "y": <0.0-1.0>, "r": <0.1-0.4>}},
  "conditions": [
    {{"name": "Normal", "probability": <0-100>}},
    {{"name": "Pneumonia / Infiltration", "probability": <0 if bone X-ray, else 0-100>}},
    {{"name": "Cardiomegaly (Enlarged Heart)", "probability": <0 if bone X-ray, else 0-100>}},
    {{"name": "Pleural Effusion (Fluid in Lungs)", "probability": <0 if bone X-ray, else 0-100>}},
    {{"name": "Pneumothorax (Collapsed Lung)", "probability": <0 if bone X-ray, else 0-100>}},
    {{"name": "Atelectasis (Partial Lung Collapse)", "probability": <0 if bone X-ray, else 0-100>}},
    {{"name": "Bone Fracture / Dislocation", "probability": <0-100 based on actual bone>}}
  ],
  "report": {{
    "title": "<Plain-English title e.g. Broken Bone Detected in Forearm | Healthy Chest | Signs of Lung Infection>",
    "summary": "<2 simple sentences describing exactly what was spotted in this image>",
    "explanation": "<2-3 sentences explaining what this means using a simple everyday comparison>",
    "urgency": "<1 clear sentence about when to see a doctor>",
    "symptoms": ["<symptom specific to THIS finding>", "<symptom>", "<symptom>"],
    "questions": ["<question for doctor about THIS finding>", "<question>", "<question>"]
  }}
}}"""

        payload = {
            "contents": [{"parts": [
                {"inline_data": {"mime_type": "image/jpeg", "data": b64_data}},
                {"text": prompt}
            ]}],
            "generationConfig": {"temperature": 0.1, "topP": 0.8, "maxOutputTokens": 1024}
        }
        body = json.dumps(payload).encode("utf-8")

        for model_name in ["gemini-2.5-flash", "gemini-1.5-flash", "gemini-1.5-pro"]:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
            req = urllib.request.Request(url, data=body,
                                          headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                text = raw["candidates"][0]["content"]["parts"][0]["text"]
                text = re.sub(r"```(?:json)?", "", text).strip()
                match = re.search(r"\{.*\}", text, re.DOTALL)
                return json.loads(match.group(0) if match else text)
            except urllib.error.HTTPError as e:
                if e.code in (400, 404, 429, 503):
                    continue
                break
            except Exception:
                continue
    except Exception:
        pass
    return None


class AnalysisWorker(QThread):
    """
    Background thread that runs Gemini Vision detection + local Grad-CAM heatmap.
    Emits signals to update the UI from the main thread.
    """
    progress_update = pyqtSignal(str)
    analysis_complete = pyqtSignal(object, object)
    analysis_error = pyqtSignal(str)

    def __init__(self, detector, image: Image.Image, api_key: str, language: str, alpha: float):
        super().__init__()
        self.detector = detector
        self.image = image
        self.api_key = api_key
        self.language = language
        self.alpha = alpha

    def run(self):
        try:
            # Step 1: Try Gemini Vision for detection (accurate for ALL conditions)
            self.progress_update.emit("🤖  Sending image to Gemini Vision AI for analysis...")
            gemini_result = _call_gemini_detect(self.image, self.api_key, self.language)

            # Step 2: Run local TorchXRayVision for Grad-CAM heatmap only
            self.progress_update.emit("🔬  Generating anomaly heatmap...")
            local_result = self.detector.predict(self.image, alpha=self.alpha)

            if gemini_result:
                # Merge: use Gemini's finding + local heatmap images
                from vision.detector import DetectionResult, ConditionFinding, CONDITION_SEVERITY_MAP
                from dataclasses import replace

                conditions = [
                    ConditionFinding(
                        name=c["name"],
                        probability=float(c.get("probability", 0)),
                        severity=CONDITION_SEVERITY_MAP.get(c["name"], "Moderate"),
                        description=""
                    )
                    for c in gemini_result.get("conditions", [])
                ]
                conditions.sort(key=lambda x: x.probability, reverse=True)

                merged = DetectionResult(
                    primary_finding=gemini_result.get("primary_finding", local_result.primary_finding),
                    confidence=float(gemini_result.get("confidence", local_result.confidence)),
                    severity=gemini_result.get("severity", local_result.severity),
                    is_anomaly=gemini_result.get("primary_finding", "Normal") != "Normal",
                    detected_conditions=conditions if conditions else local_result.detected_conditions,
                    anatomical_region=gemini_result.get("anatomical_region", local_result.anatomical_region),
                    original_image=local_result.original_image,
                    heatmap_image=local_result.heatmap_image,
                    overlay_image=local_result.overlay_image,
                )
            else:
                # Fallback to pure local model
                merged = local_result

            # Step 3: Generate patient-friendly report
            self.progress_update.emit("📋  Generating patient report...")
            from report.generator import generate_patient_report, ClinicalReport, SIMPLE_CLINICAL_GUIDE, STANDARD_DISCLAIMER, _format_markdown

            if gemini_result and gemini_result.get("report"):
                r = gemini_result["report"]
                symptoms = r.get("symptoms", [])[:4]
                questions = r.get("questions", [])[:4]
                title = r.get("title", merged.primary_finding)
                summary = r.get("summary", "")
                explanation = r.get("explanation", "")
                urgency = r.get("urgency", "Please consult your doctor.")

                md = _format_markdown(
                    title=title, summary=summary, explanation=explanation,
                    urgency=urgency, severity=merged.severity,
                    symptoms=symptoms, questions=questions,
                    confidence=merged.confidence, region=merged.anatomical_region
                )
                report = ClinicalReport(
                    title=title, patient_summary=summary,
                    finding_explanation=explanation, severity_level=merged.severity,
                    urgency_recommendation=urgency, common_symptoms=symptoms,
                    questions_for_doctor=questions, disclaimer=STANDARD_DISCLAIMER,
                    provider="Gemini Vision AI", full_markdown=md
                )
            else:
                report = generate_patient_report(merged, api_key=self.api_key, language=self.language)

            self.analysis_complete.emit(merged, report)

        except Exception as e:
            self.analysis_error.emit(f"{type(e).__name__}: {str(e)}\n\n{traceback.format_exc()}")

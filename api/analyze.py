"""
MedVision AI — Vercel Serverless Function (/api/analyze)
Zero heavy dependencies: uses Python standard library to call Gemini Vision API.
"""

import json
import os
import re
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler


CONDITIONS = [
    "Normal",
    "Pneumonia / Infiltration",
    "Cardiomegaly (Enlarged Heart)",
    "Pleural Effusion (Fluid in Lungs)",
    "Pneumothorax (Collapsed Lung)",
    "Atelectasis (Partial Lung Collapse)",
    "Bone Fracture / Dislocation",
]


def _call_gemini(image_b64: str, mime_type: str, api_key: str, language: str) -> dict:
    prompt = f"""You are an expert radiologist AI. Analyze this medical X-ray image very carefully.

STEP 1 — IDENTIFY THE BODY PART:
First, determine what part of the body this X-ray shows:
- Is it a CHEST X-ray? (you can see both lungs, ribs, and the heart shadow)
- Is it a BONE/LIMB X-ray? (shows arm, leg, hand, foot, spine, hip, knee, shoulder, wrist, ankle, etc.)
- Is it a SKULL X-ray?

STEP 2 — APPLY BODY-PART RULES (strictly follow these):

If it is a BONE/LIMB X-ray (NOT a chest X-ray):
  → "Pneumonia / Infiltration" probability MUST be 0 (lungs are not in this image)
  → "Cardiomegaly (Enlarged Heart)" probability MUST be 0 (heart is not in this image)
  → "Pleural Effusion" probability MUST be 0
  → "Pneumothorax" probability MUST be 0
  → "Atelectasis" probability MUST be 0
  → Focus ONLY on: Normal bone | Bone Fracture / Dislocation
  → If you see ANY crack, break, discontinuity, or misalignment in the bone → primary_finding = "Bone Fracture / Dislocation"

If it is a CHEST X-ray:
  → Look for lung cloudiness (infection), heart size, fluid, air pockets
  → Bone fracture is only valid if you clearly see a broken rib or clavicle
  → DO NOT report pneumonia unless you clearly see white cloudy patches in the lung fields

STEP 3 — ASSIGN PROBABILITIES:
- Base ALL probabilities on what you actually see in the image
- The primary_finding condition MUST have the highest probability
- Conditions that are anatomically impossible for this image type MUST be 0

Write the report in {language} using simple everyday words (6th-grade level).
Return ONLY valid JSON (no markdown, no extra text):
{{
  "xray_type": "<Chest X-ray | Bone/Limb X-ray | Skull X-ray | Spine X-ray | Other>",
  "primary_finding": "<Normal | Pneumonia / Infiltration | Cardiomegaly (Enlarged Heart) | Pleural Effusion (Fluid in Lungs) | Pneumothorax (Collapsed Lung) | Atelectasis (Partial Lung Collapse) | Bone Fracture / Dislocation>",
  "confidence": <integer 60-97>,
  "severity": "<Normal | Mild to Moderate | Moderate | Moderate to High | Urgent / High>",
  "anatomical_region": "<specific region e.g. Right Femur Mid-Shaft, Lower Left Lung, Cardiac Shadow, Left Wrist>",
  "focus_point": {{"x": <0.0-1.0>, "y": <0.0-1.0>, "r": <0.1-0.4>}},
  "conditions": [
    {{"name": "Normal", "probability": <0-100 based on actual image>}},
    {{"name": "Pneumonia / Infiltration", "probability": <0 if not a chest X-ray, else 0-100>}},
    {{"name": "Cardiomegaly (Enlarged Heart)", "probability": <0 if not a chest X-ray, else 0-100>}},
    {{"name": "Pleural Effusion (Fluid in Lungs)", "probability": <0 if not a chest X-ray, else 0-100>}},
    {{"name": "Pneumothorax (Collapsed Lung)", "probability": <0 if not a chest X-ray, else 0-100>}},
    {{"name": "Atelectasis (Partial Lung Collapse)", "probability": <0 if not a chest X-ray, else 0-100>}},
    {{"name": "Bone Fracture / Dislocation", "probability": <0-100 based on actual bone appearance>}}
  ],
  "report": {{
    "title": "<Plain-English title e.g. Broken Bone Detected in Forearm | Healthy Chest X-Ray | Signs of Lung Infection>",
    "summary": "<2 simple sentences describing exactly what was spotted in this specific image>",
    "explanation": "<2-3 sentences explaining what this means for the patient using a simple everyday comparison>",
    "urgency": "<1 clear sentence about when to see a doctor matched to the actual severity>",
    "symptoms": ["<symptom specific to THIS finding>", "<symptom>", "<symptom>"],
    "questions": ["<question for doctor about THIS finding>", "<question>", "<question>"]
  }}
}}"""

    payload = {
        "contents": [
            {
                "parts": [
                    {"inline_data": {"mime_type": mime_type, "data": image_b64}},
                    {"text": prompt},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "topP": 0.8,
            "maxOutputTokens": 1200
        }
    }
    body = json.dumps(payload).encode("utf-8")

    last_err = None
    for model_name in ["gemini-2.5-flash", "gemini-1.5-flash", "gemini-1.5-pro"]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                raw_resp = json.loads(resp.read().decode("utf-8"))
            text = raw_resp["candidates"][0]["content"]["parts"][0]["text"]
            # Strip markdown fences if model added them anyway
            text = re.sub(r"```(?:json)?", "", text).strip()
            match = re.search(r"\{.*\}", text, re.DOTALL)
            parsed = json.loads(match.group(0) if match else text)
            parsed["provider"] = f"Gemini Vision AI ({model_name})"
            return parsed
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")
            last_err = f"HTTP {e.code}: {err_body[:200]}"
            if e.code in (404, 400, 429, 503):
                continue
            raise RuntimeError(last_err)
        except Exception as e:
            last_err = str(e)
            continue

    raise RuntimeError(last_err or "Gemini API unavailable")


class handler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, data: dict):
        payload = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(payload)

    def do_OPTIONS(self):
        self._send_json(200, {"ok": True})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length)
            req_data = json.loads(raw.decode("utf-8"))

            image_data_url = req_data.get("image", "")
            language = req_data.get("language", "English")
            api_key = (req_data.get("apiKey") or os.environ.get("GEMINI_API_KEY") or "").strip()

            if not image_data_url:
                return self._send_json(400, {"error": "No image provided."})
            if not api_key:
                return self._send_json(400, {"error": "No Gemini API key configured. Add GEMINI_API_KEY in Vercel Environment Variables or in Settings."})

            if "," in image_data_url:
                header, b64_data = image_data_url.split(",", 1)
                mime = header.split(";")[0].replace("data:", "") or "image/jpeg"
            else:
                b64_data = image_data_url
                mime = "image/jpeg"

            result = _call_gemini(b64_data, mime, api_key, language)
            return self._send_json(200, result)

        except Exception as e:
            return self._send_json(502, {"error": str(e)})

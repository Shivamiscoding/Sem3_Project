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
    prompt = f"""You are an expert medical imaging AI and a kind doctor explaining an X-ray to a patient in {language}.
Analyze the medical radiograph carefully and return ONLY valid JSON (no markdown fences) with this exact structure:
{{
  "primary_finding": "One of: Normal | Pneumonia / Infiltration | Cardiomegaly (Enlarged Heart) | Pleural Effusion (Fluid in Lungs) | Pneumothorax (Collapsed Lung) | Atelectasis (Partial Lung Collapse) | Bone Fracture / Dislocation",
  "confidence": 85,
  "severity": "One of: Normal | Mild to Moderate | Moderate | Moderate to High | Urgent / High",
  "anatomical_region": "Short area name, e.g. Middle Right Lung Area or Heart & Central Chest",
  "focus_point": {{"x": 0.38, "y": 0.55, "r": 0.22}},
  "conditions": [
    {{"name": "Normal", "probability": 10.0}},
    {{"name": "Pneumonia / Infiltration", "probability": 85.0}},
    {{"name": "Cardiomegaly (Enlarged Heart)", "probability": 12.0}},
    {{"name": "Pleural Effusion (Fluid in Lungs)", "probability": 15.0}},
    {{"name": "Pneumothorax (Collapsed Lung)", "probability": 5.0}},
    {{"name": "Atelectasis (Partial Lung Collapse)", "probability": 20.0}},
    {{"name": "Bone Fracture / Dislocation", "probability": 4.0}}
  ],
  "report": {{
    "title": "Short plain-English title (e.g. Possible Lung Infection (Pneumonia))",
    "summary": "2 simple sentences in 6th-grade everyday words explaining what was spotted.",
    "explanation": "2-3 simple sentences explaining what this means using an easy everyday comparison.",
    "urgency": "1 clear sentence telling the patient when to see a doctor.",
    "symptoms": ["short symptom 1", "short symptom 2", "short symptom 3"],
    "questions": ["short question 1", "short question 2", "short question 3"]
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
        ]
    }
    body = json.dumps(payload).encode("utf-8")

    last_err = None
    for model_name in ["gemini-3.8-flash", "gemini-2.5-flash", "gemini-1.5-flash"]:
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
            match = re.search(r"\{.*\}", text, re.DOTALL)
            parsed = json.loads(match.group(0) if match else text)
            parsed["provider"] = f"Gemini Vision AI ({model_name})"
            return parsed
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")
            last_err = f"HTTP {e.code}: {err_body[:200]}"
            if e.code in (404, 400):
                continue
            if e.code in (429, 503):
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

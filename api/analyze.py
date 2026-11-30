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
    prompt = f"""You are an expert radiologist AI. Carefully analyze the provided medical radiograph image.
Your job is to detect ANY visible abnormality: bone fractures, lung diseases, heart problems, fluid buildup, tumors, or any other condition.

CRITICAL RULES — follow strictly:
- Look at the actual image. Do NOT default to any condition.
- If you see a broken or cracked bone → primary_finding MUST be "Bone Fracture / Dislocation"
- If the heart shadow is enlarged (wider than 50% of chest width) → primary_finding MUST be "Cardiomegaly (Enlarged Heart)"
- If lungs look clear, bones intact, no abnormalities → primary_finding MUST be "Normal"
- If you see white cloudy patches in lungs suggesting infection → primary_finding = "Pneumonia / Infiltration"
- If you see fluid in lower lung areas → primary_finding = "Pleural Effusion (Fluid in Lungs)"
- If lung is collapsed with air between chest wall and lung → primary_finding = "Pneumothorax (Collapsed Lung)"
- Assign probability scores based ONLY on what you visually observe. The primary_finding condition must have the highest probability.
- Do NOT copy or repeat the placeholder values shown in the JSON structure below.

Write the report section in {language} using simple 6th-grade everyday words.

Return ONLY valid JSON (no markdown fences, no extra text):
{{
  "primary_finding": "<one of the 7 conditions listed above>",
  "confidence": <integer from 60 to 97, based on how clearly visible the finding is>,
  "severity": "<one of: Normal | Mild to Moderate | Moderate | Moderate to High | Urgent / High>",
  "anatomical_region": "<specific region e.g. Lower Left Lung, Right Femur, Cardiac Shadow, Left Rib Cage>",
  "focus_point": {{"x": <0.0-1.0 horizontal position of main finding>, "y": <0.0-1.0 vertical position>, "r": <0.1-0.4 radius>}},
  "conditions": [
    {{"name": "Normal", "probability": <0-100>}},
    {{"name": "Pneumonia / Infiltration", "probability": <0-100>}},
    {{"name": "Cardiomegaly (Enlarged Heart)", "probability": <0-100>}},
    {{"name": "Pleural Effusion (Fluid in Lungs)", "probability": <0-100>}},
    {{"name": "Pneumothorax (Collapsed Lung)", "probability": <0-100>}},
    {{"name": "Atelectasis (Partial Lung Collapse)", "probability": <0-100>}},
    {{"name": "Bone Fracture / Dislocation", "probability": <0-100>}}
  ],
  "report": {{
    "title": "<Plain-English title about what was actually found, e.g. Broken Bone Detected | Healthy X-Ray | Signs of Lung Infection>",
    "summary": "<2 simple sentences describing exactly what was spotted in this image>",
    "explanation": "<2-3 sentences explaining what this finding means for the patient using an easy everyday comparison>",
    "urgency": "<1 clear sentence about when to see a doctor, matched to the actual severity>",
    "symptoms": ["<symptom relevant to THIS specific finding>", "<another symptom>", "<third symptom>"],
    "questions": ["<question a doctor would ask about THIS finding>", "<another question>", "<third question>"]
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
            "maxOutputTokens": 1024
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

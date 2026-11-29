"""
MedVision Simple-Language Patient Report Generator.
Generates clear, jargon-free explanations using Google Gemini Vision API
with a fast, reliable offline plain-language clinical engine fallback.
"""

import io
import json
import os
import re
from dataclasses import dataclass
from typing import List, Optional

try:
    from google import genai
    from google.genai import types
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False


@dataclass
class ClinicalReport:
    title: str
    patient_summary: str
    finding_explanation: str
    severity_level: str
    urgency_recommendation: str
    common_symptoms: List[str]
    questions_for_doctor: List[str]
    disclaimer: str
    provider: str
    full_markdown: str


# Plain-language, jargon-free knowledge base
SIMPLE_CLINICAL_GUIDE = {
    "Normal": {
        "title": "Everything Looks Clear (Normal Scan)",
        "summary": "Good news! Your scan looks healthy and normal. No signs of infection, fluid, or broken bones were found.",
        "explanation": (
            "Your lungs look clear and well-filled with air, your heart appears to be a normal size, "
            "and there are no signs of fluid buildup or bone injury in this image."
        ),
        "severity": "Normal",
        "urgency": "No urgent action needed. Keep up with your regular checkups.",
        "symptoms": [
            "No abnormal signs seen on this scan",
            "If you still have a cough, fever, or pain, let your doctor know"
        ],
        "questions": [
            "Are any other tests needed based on how I am feeling?",
            "When should I come back for a routine checkup?"
        ]
    },
    "Pneumonia / Infiltration": {
        "title": "Possible Lung Infection (Pneumonia)",
        "summary": "The AI spotted a cloudy patch in your lung. This is commonly caused by a lung infection like pneumonia.",
        "explanation": (
            "Healthy lungs look dark on an X-ray because they are full of air. "
            "When an infection (from bacteria or a virus) causes fluid or mucus to collect in the tiny air pockets, "
            "that area shows up as a lighter, cloudy spot."
        ),
        "severity": "Moderate to High",
        "urgency": "See a doctor within 24 to 48 hours. Pneumonia is very treatable when caught early.",
        "symptoms": [
            "Cough (often with phlegm or mucus)",
            "Fever, chills, or sweating",
            "Feeling short of breath or tired",
            "Chest pain when breathing deeply or coughing"
        ],
        "questions": [
            "Do I need antibiotics or other medicine to clear this infection?",
            "Should I rest at home, and how long will recovery take?",
            "Do I need another X-ray after treatment to make sure it is gone?"
        ]
    },
    "Cardiomegaly (Enlarged Heart)": {
        "title": "Heart Appears Slightly Larger Than Usual",
        "summary": "The heart shadow on this X-ray looks wider than normal. Doctors call this an enlarged heart.",
        "explanation": (
            "Just like any muscle, the heart can get larger if it has been pumping harder than usual — "
            "for example, due to high blood pressure or a heart valve issue. An X-ray only shows the outline, "
            "so a doctor usually checks this with a simple ultrasound of the heart."
        ),
        "severity": "Moderate",
        "urgency": "Book a non-urgent appointment with your doctor within 1 to 2 weeks.",
        "symptoms": [
            "Shortness of breath during exercise or when lying flat",
            "Swelling in your feet, ankles, or legs",
            "Feeling unusually tired or noticing a fast heartbeat"
        ],
        "questions": [
            "Should I get a heart ultrasound (echocardiogram) to check my heart?",
            "Is my blood pressure at a healthy level?",
            "Are there simple lifestyle changes or medicines that can help?"
        ]
    },
    "Pleural Effusion (Fluid in Lungs)": {
        "title": "Extra Fluid Around the Lung",
        "summary": "There appears to be a buildup of extra fluid in the thin space around the outside of the lung.",
        "explanation": (
            "Your lungs sit inside a thin, protective lining. Sometimes extra fluid collects in that space "
            "due to an infection, inflammation, or heart/kidney issues. This can press on the lung and make "
            "taking a deep breath feel harder."
        ),
        "severity": "Moderate to High",
        "urgency": "Contact your doctor within 24 to 48 hours. Go to urgent care right away if breathing is hard.",
        "symptoms": [
            "Shortness of breath or trouble catching your breath",
            "Heaviness or ache in the chest when taking a deep breath",
            "Dry cough or discomfort when lying down"
        ],
        "questions": [
            "What is causing this extra fluid around my lung?",
            "Can medicine clear the fluid, or does it need to be drained?",
            "What warning signs mean I should go to the emergency room?"
        ]
    },
    "Pneumothorax (Collapsed Lung)": {
        "title": "Air Pocket Outside the Lung (Collapsed Lung)",
        "summary": "The scan shows a pocket of air trapped outside the lung, which can keep part of the lung from fully expanding.",
        "explanation": (
            "Normally, the lung stays puffed up tightly inside the chest. If a small leak lets air escape into "
            "the space around the lung, that air pushes on the lung from the outside and causes part of it to shrink."
        ),
        "severity": "High / Urgent",
        "urgency": "Seek immediate medical care today at an urgent care clinic or emergency room.",
        "symptoms": [
            "Sudden, sharp pain on one side of the chest",
            "Sudden shortness of breath",
            "Fast heartbeat or feeling lightheaded"
        ],
        "questions": [
            "How small or large is the air pocket?",
            "Will it heal on its own with oxygen, or does the air need to be let out?",
            "When is it safe for me to exercise or fly again?"
        ]
    },
    "Atelectasis (Partial Lung Collapse)": {
        "title": "Small Area of Under-Inflated Lung",
        "summary": "A small section of the lung looks slightly deflated, meaning those tiny air pockets are not opening all the way.",
        "explanation": (
            "This happens when part of the lung does not fill completely with air — often from shallow breathing, "
            "a bit of mucus blocking a small airway, or recovering after a cold or surgery. It often improves "
            "with deep breathing."
        ),
        "severity": "Mild to Moderate",
        "urgency": "Mention this at your next doctor visit within a few days.",
        "symptoms": [
            "Mild shortness of breath",
            "A light cough or mild fever"
        ],
        "questions": [
            "Would deep breathing exercises help open this area back up?",
            "Is there mucus or anything else blocking the airway?"
        ]
    },
    "Bone Fracture / Dislocation": {
        "title": "Possible Broken Bone (Fracture)",
        "summary": "The scan shows a crack or break in the bone. Keep the area still and have a doctor examine it right away.",
        "explanation": (
            "Healthy bone has a smooth, solid white edge on an X-ray. Here, there is a visible break or line "
            "across that edge, which usually means a fracture from a fall, impact, or stress."
        ),
        "severity": "High / Urgent",
        "urgency": "Visit an urgent care clinic or orthopedic doctor today. Avoid moving or putting weight on it.",
        "symptoms": [
            "Sharp pain when touching or moving the area",
            "Swelling, bruising, or an unusual shape",
            "Trouble using or putting weight on the limb"
        ],
        "questions": [
            "Is this a simple hairline crack or is the bone out of place?",
            "Do I need a cast, splint, or brace?",
            "How many weeks will it take to heal?"
        ]
    }
}

STANDARD_DISCLAIMER = (
    "Note: This AI summary is meant to help you understand your scan in simple words. "
    "It is not an official medical diagnosis. Always review your X-ray with a licensed doctor."
)


def _format_markdown(title: str, summary: str, explanation: str, urgency: str,
                     severity: str, symptoms: List[str], questions: List[str],
                     confidence: float, region: str) -> str:
    sym_text = "\n".join(f"- {s}" for s in symptoms)
    q_text = "\n".join(f"- [ ] {q}" for q in questions)
    return (
        f"# {title}\n"
        f"**Confidence:** {confidence}%  |  **Area:** {region}  |  **Priority:** {severity}\n\n"
        f"### In Simple Words\n{summary}\n\n"
        f"### What This Means\n{explanation}\n\n"
        f"### What To Do Next\n{urgency}\n\n"
        f"### Symptoms To Watch For\n{sym_text}\n\n"
        f"### Questions For Your Doctor\n{q_text}\n\n"
        f"---\n*{STANDARD_DISCLAIMER}*\n"
    )


def _generate_offline_report(detection_result) -> ClinicalReport:
    """Generate a clean, simple-language report from the offline guide."""
    finding = detection_result.primary_finding
    info = SIMPLE_CLINICAL_GUIDE.get(finding, SIMPLE_CLINICAL_GUIDE["Normal"])

    explanation = f"{info['explanation']} (Highlighted area: {detection_result.anatomical_region}.)"
    md = _format_markdown(
        title=info["title"],
        summary=info["summary"],
        explanation=explanation,
        urgency=info["urgency"],
        severity=detection_result.severity,
        symptoms=info["symptoms"],
        questions=info["questions"],
        confidence=detection_result.confidence,
        region=detection_result.anatomical_region,
    )

    return ClinicalReport(
        title=info["title"],
        patient_summary=info["summary"],
        finding_explanation=explanation,
        severity_level=detection_result.severity,
        urgency_recommendation=info["urgency"],
        common_symptoms=info["symptoms"],
        questions_for_doctor=info["questions"],
        disclaimer=STANDARD_DISCLAIMER,
        provider="MedVision Clinical Engine",
        full_markdown=md,
    )


def generate_patient_report(
    detection_result,
    api_key: Optional[str] = None,
    language: str = "English"
) -> ClinicalReport:
    """
    Generate a simple, patient-friendly report using Gemini Vision API when available,
    falling back cleanly and quickly to the offline simple-language guide.
    """
    key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not key or not GEMINI_AVAILABLE:
        return _generate_offline_report(detection_result)

    try:
        client = genai.Client(api_key=key, http_options={"timeout": 12000})

        img_byte_arr = io.BytesIO()
        detection_result.original_image.convert("RGB").save(img_byte_arr, format="JPEG", quality=88)
        img_bytes = img_byte_arr.getvalue()

        prompt = f"""You are a friendly doctor explaining a medical X-ray to a patient in {language}.
Use VERY SIMPLE everyday words (6th-grade reading level). Avoid complex medical jargon. Keep sentences short and reassuring.

Our local medical neural network detected:
- Primary Finding: {detection_result.primary_finding} ({detection_result.confidence}%)
- Highlighted Area: {detection_result.anatomical_region}

Look at the image yourself. If you clearly see a different condition, use what you see in the image.
Return ONLY valid JSON with these exact keys:
{{
  "title": "Short plain-English title (e.g. Possible Lung Infection (Pneumonia))",
  "summary": "2 simple sentences explaining what was found in everyday words.",
  "explanation": "2-3 simple sentences explaining what this means using an easy comparison.",
  "urgency": "1 clear sentence telling the patient when to see a doctor.",
  "symptoms": ["short symptom 1", "short symptom 2", "short symptom 3"],
  "questions": ["short question 1", "short question 2", "short question 3"]
}}"""

        response = None
        for model_name in ["gemini-3.8-flash", "gemini-2.5-flash", "gemini-1.5-flash"]:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                        prompt,
                    ],
                )
                if response and getattr(response, "text", None):
                    break
            except Exception as err:
                err_str = str(err)
                if "NOT_FOUND" in err_str or "no longer available" in err_str:
                    continue
                raise

        if not response or not getattr(response, "text", None):
            return _generate_offline_report(detection_result)

        raw = response.text.strip()
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(match.group(0) if match else raw)

        title = data.get("title", detection_result.primary_finding)
        summary = data.get("summary", "")
        explanation = data.get("explanation", "")
        urgency = data.get("urgency", "Consult your doctor to review these results.")
        symptoms = data.get("symptoms", [])[:4]
        questions = data.get("questions", [])[:4]

        md = _format_markdown(
            title=title,
            summary=summary,
            explanation=explanation,
            urgency=urgency,
            severity=detection_result.severity,
            symptoms=symptoms,
            questions=questions,
            confidence=detection_result.confidence,
            region=detection_result.anatomical_region,
        )

        return ClinicalReport(
            title=title,
            patient_summary=summary,
            finding_explanation=explanation,
            severity_level=detection_result.severity,
            urgency_recommendation=urgency,
            common_symptoms=symptoms,
            questions_for_doctor=questions,
            disclaimer=STANDARD_DISCLAIMER,
            provider="Gemini Vision AI",
            full_markdown=md,
        )
    except Exception as e:
        print(f"[MedVision] Gemini API unavailable ({type(e).__name__}); using local clinical engine.")
        return _generate_offline_report(detection_result)

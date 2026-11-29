"""
MedVision AI — Dark-Themed Web Application
Medical Radiograph Anomaly Detector & Plain-Language Patient Report Generator.
"""

import os
import numpy as np
import streamlit as st
from PIL import Image
from dotenv import load_dotenv

load_dotenv()

from vision.detector import MedVisionDetector
from report.generator import generate_patient_report, STANDARD_DISCLAIMER

st.set_page_config(
    page_title="MedVision AI — Medical Imaging Diagnostic Suite",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dark Medical UI Styling matching MedVision Desktop Suite
st.markdown("""
<style>
    .stApp {
        background-color: #0B0F17;
        color: #E6EDF3;
    }
    [data-testid="stSidebar"] {
        background-color: #111622;
        border-right: 1px solid #1E2636;
    }
    .med-header {
        background: linear-gradient(135deg, #111622 0%, #131B2B 100%);
        border: 1px solid #1E2636;
        border-left: 4px solid #1F6FEB;
        padding: 20px 26px;
        border-radius: 14px;
        margin-bottom: 20px;
    }
    .med-header h1 {
        margin: 0;
        font-size: 1.9rem;
        font-weight: 800;
        color: #F0F6FC;
        letter-spacing: -0.4px;
    }
    .med-header p {
        margin: 4px 0 0 0;
        font-size: 0.95rem;
        color: #8B949E;
    }
    .badge-normal {
        background-color: #122E22;
        color: #3FB950;
        border: 1px solid #238636;
        padding: 10px 16px;
        border-radius: 10px;
        font-weight: 700;
        display: inline-block;
        margin-bottom: 12px;
    }
    .badge-moderate {
        background-color: #2E220D;
        color: #E3B341;
        border: 1px solid #9E6A03;
        padding: 10px 16px;
        border-radius: 10px;
        font-weight: 700;
        display: inline-block;
        margin-bottom: 12px;
    }
    .badge-urgent {
        background-color: #331416;
        color: #FF7B72;
        border: 1px solid #DA3633;
        padding: 10px 16px;
        border-radius: 10px;
        font-weight: 700;
        display: inline-block;
        margin-bottom: 12px;
    }
    .summary-box {
        background-color: #131B2B;
        border: 1px solid #1F6FEB55;
        border-radius: 14px;
        padding: 18px 22px;
        margin: 14px 0 20px 0;
    }
    .summary-box h3 {
        margin: 0 0 8px 0;
        color: #58A6FF;
        font-size: 1.1rem;
    }
    .summary-box p {
        color: #E6EDF3;
        margin: 0 0 8px 0;
        line-height: 1.55;
    }
    .med-card {
        background-color: #131926;
        border: 1px solid #1E2636;
        border-radius: 12px;
        padding: 16px;
    }
    .disclaimer-box {
        background-color: #16141C;
        border: 1px solid #3D1A1A;
        border-radius: 10px;
        padding: 14px 18px;
        color: #8B949E;
        font-size: 0.85rem;
        margin-top: 16px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_detector():
    """Load and cache TorchXRayVision DenseNet121 medical detector."""
    return MedVisionDetector()


def main():
    detector = get_detector()

    # ---- Sidebar ----
    with st.sidebar:
        st.markdown("## ⬡ MedVision AI")
        st.caption("MEDICAL IMAGING DIAGNOSTIC SUITE")
        st.markdown("---")

        st.markdown("### 📂 Sample Library")
        st.caption("Click any case to load & analyze immediately:")
        sample_dir = os.path.join(os.path.dirname(__file__), "data", "samples")

        samples = [
            ("🦠 Pneumonia (Real X-Ray)", "pneumonia_chest_xray.jpg"),
            ("🫀 Cardiomegaly (NIH X-Ray)", "cardiomegaly_chest_xray.jpg"),
            ("🫁 Normal Chest X-Ray", "normal_chest_xray.jpg"),
            ("🦴 Bone Fracture (Forearm)", "bone_fracture_xray.jpg"),
        ]
        for label, fname in samples:
            if st.button(label, use_container_width=True):
                fpath = os.path.join(sample_dir, fname)
                if os.path.exists(fpath):
                    st.session_state.active_image = Image.open(fpath).convert("RGB")
                    st.session_state.active_source = fname

        if st.session_state.get("active_image") is not None:
            if st.button("✕ Clear Active Scan", use_container_width=True):
                st.session_state.active_image = None
                st.session_state.active_source = ""
                st.rerun()

        st.markdown("---")
        st.markdown("### ⚙️ Settings")
        env_key = os.getenv("GEMINI_API_KEY", "")
        api_key_input = st.text_input(
            "Gemini API Key (Free Tier)",
            value=env_key,
            type="password",
            help="Free key from aistudio.google.com. Falls back to offline clinical engine if unavailable."
        )
        language = st.selectbox("Report Language", ["English", "Hindi", "Spanish", "French", "Arabic"])
        alpha_pct = st.slider("Grad-CAM Overlay Blend (%)", min_value=10, max_value=90, value=45, step=5)
        alpha = alpha_pct / 100.0

        st.markdown("---")
        st.caption("Engine: TorchXRayVision DenseNet121 + Grad-CAM")

    # ---- Header ----
    st.markdown("""
    <div class="med-header">
        <h1>🩺 MedVision AI</h1>
        <p>Dark-Themed Medical Radiograph Anomaly Detector &amp; Plain-Language Patient Report</p>
    </div>
    """, unsafe_allow_html=True)

    # ---- Uploader ----
    uploaded_file = st.file_uploader(
        "Drag & Drop or Browse a Medical Radiograph (JPEG, PNG, BMP)",
        type=["jpg", "jpeg", "png", "bmp"]
    )

    if uploaded_file is not None:
        st.session_state.active_image = Image.open(uploaded_file).convert("RGB")
        st.session_state.active_source = uploaded_file.name

    image_to_process = st.session_state.get("active_image")
    source_label = st.session_state.get("active_source", "Radiograph")

    if image_to_process is not None:
        with st.spinner("🔬 Analyzing scan with DenseNet121 & Grad-CAM..."):
            result = detector.predict(image_to_process, alpha=alpha)
            report = generate_patient_report(result, api_key=api_key_input, language=language)

        # ---- Status Badge ----
        if not result.is_anomaly or result.primary_finding == "Normal":
            st.markdown(
                f'<div class="badge-normal">✅ Normal Scan — {result.primary_finding} ({result.confidence}% confidence)</div>',
                unsafe_allow_html=True
            )
        elif "Urgent" in result.severity or "High" in result.severity:
            st.markdown(
                f'<div class="badge-urgent">⚠️ High Priority: {result.primary_finding} ({result.confidence}% confidence) — {result.severity}</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="badge-moderate">🔔 Finding: {result.primary_finding} ({result.confidence}% confidence) — {result.severity}</div>',
                unsafe_allow_html=True
            )

        st.caption(f"📍 Highlighted Area: **{result.anatomical_region}**  |  🧠 Report Engine: `{report.provider}`")

        # ---- 3-Panel Visualization ----
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**1. Original X-Ray**")
            st.image(result.original_image, use_container_width=True, caption=source_label)
        with col2:
            st.markdown("**2. AI Focus Map (Grad-CAM)**")
            st.image(result.heatmap_image, use_container_width=True, caption="Where the AI is looking")
        with col3:
            st.markdown("**3. Highlighted View**")
            st.image(result.overlay_image, use_container_width=True, caption=f"Overlay blend: {alpha_pct}%")

        # ---- Inline Plain-Language Summary ----
        st.markdown(f"""
        <div class="summary-box">
            <h3>💡 {report.title}</h3>
            <p>{report.patient_summary}</p>
            <p style="color:#8B949E;">{report.finding_explanation}</p>
            <p style="color:#E3B341; font-weight:600; margin-top:10px;">Next Step: {report.urgency_recommendation}</p>
        </div>
        """, unsafe_allow_html=True)

        # ---- Bottom Columns: Probabilities + Full Report Tabs ----
        col_left, col_right = st.columns([1, 1.8])

        with col_left:
            st.markdown("### 📊 Condition Confidence")
            for cond in result.detected_conditions:
                c_name, c_pct = st.columns([3, 1])
                with c_name:
                    st.write(f"**{cond.name}**")
                with c_pct:
                    st.write(f"`{cond.probability:.1f}%`")
                st.progress(min(1.0, cond.probability / 100.0))

        with col_right:
            st.markdown("### 📋 Full Patient Report")
            t1, t2, t3, t4 = st.tabs([
                "💡 Summary",
                "🩺 Symptoms & Action",
                "❓ Doctor Questions",
                "📄 Full Report & Export"
            ])
            with t1:
                st.markdown(f"#### {report.title}")
                st.info(report.patient_summary)
                st.write(report.finding_explanation)
            with t2:
                st.warning(f"**Priority:** {report.severity_level}\n\n**What To Do:** {report.urgency_recommendation}")
                if report.common_symptoms:
                    st.markdown("**Symptoms To Watch For:**")
                    for s in report.common_symptoms:
                        st.markdown(f"- {s}")
            with t3:
                st.markdown("**Take these questions to your next doctor visit:**")
                for idx, q in enumerate(report.questions_for_doctor):
                    st.checkbox(q, key=f"web_q_{idx}")
            with t4:
                st.markdown(report.full_markdown)
                st.download_button(
                    label="💾 Download Patient Report (.txt)",
                    data=report.full_markdown,
                    file_name="medvision_patient_report.txt",
                    mime="text/plain",
                    use_container_width=True
                )

        st.markdown(
            f'<div class="disclaimer-box">⚖️ <b>Medical Disclaimer:</b> {STANDARD_DISCLAIMER}</div>',
            unsafe_allow_html=True
        )
    else:
        st.info("👆 Upload an X-ray above or click any sample case in the left sidebar to begin.")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown('<div class="med-card"><h4>🫁 Chest Conditions</h4><p style="color:#8B949E;">Pneumonia, Pleural Effusion, Pneumothorax, Atelectasis</p></div>', unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="med-card"><h4>🫀 Heart Findings</h4><p style="color:#8B949E;">Cardiomegaly (Enlarged Heart), Mediastinal widening</p></div>', unsafe_allow_html=True)
        with c3:
            st.markdown('<div class="med-card"><h4>🦴 Bone & Trauma</h4><p style="color:#8B949E;">Cortical Fractures, Dislocations</p></div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()

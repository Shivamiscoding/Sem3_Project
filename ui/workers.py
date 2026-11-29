"""
MedVision AI — PyQt6 Workers for Background Threading.
Keeps the UI responsive during model inference and report generation.
"""

from PyQt6.QtCore import QThread, pyqtSignal, QObject
from PIL import Image
import traceback


class AnalysisWorker(QThread):
    """
    Background thread that runs model inference + report generation.
    Emits signals to update the UI from the main thread.
    """
    progress_update = pyqtSignal(str)        # Status message text
    analysis_complete = pyqtSignal(object, object)  # (DetectionResult, ClinicalReport)
    analysis_error = pyqtSignal(str)         # Error message

    def __init__(self, detector, image: Image.Image, api_key: str, language: str, alpha: float):
        super().__init__()
        self.detector = detector
        self.image = image
        self.api_key = api_key
        self.language = language
        self.alpha = alpha

    def run(self):
        try:
            self.progress_update.emit("🔬  Running deep learning anomaly detection...")
            result = self.detector.predict(self.image, alpha=self.alpha)

            self.progress_update.emit("📋  Generating patient-friendly report with Gemini AI...")
            from report.generator import generate_patient_report
            report = generate_patient_report(result, api_key=self.api_key, language=self.language)

            self.analysis_complete.emit(result, report)

        except Exception as e:
            self.analysis_error.emit(f"{type(e).__name__}: {str(e)}\n\n{traceback.format_exc()}")

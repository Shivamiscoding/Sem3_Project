"""
MedVision AI — Analyze Page
Clean, modern medical radiograph upload, Grad-CAM visualization, and simple summary.
"""

import os
from PIL import Image

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFileDialog, QFrame, QScrollArea, QProgressBar, QSizePolicy, QSlider
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QPixmap, QImage, QDragEnterEvent, QDropEvent

from ui.workers import AnalysisWorker
from vision.detector import MedVisionDetector, MEDICAL_CONDITIONS
from dotenv import load_dotenv

load_dotenv()


def pil_to_qpixmap(pil_image: Image.Image, max_size: int = 300) -> QPixmap:
    """Convert PIL Image to QPixmap, scaled cleanly to fit within max_size."""
    pil_image = pil_image.convert("RGB")
    w, h = pil_image.size
    scale = min(max_size / w, max_size / h, 1.0)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    pil_image = pil_image.resize((new_w, new_h), Image.LANCZOS)
    data = pil_image.tobytes("raw", "RGB")
    qimage = QImage(data, new_w, new_h, new_w * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimage)


class ImageCard(QFrame):
    """Displays a labeled medical radiograph inside a dark card."""
    def __init__(self, title: str, caption: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setMinimumSize(250, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        title_lbl = QLabel(title)
        title_lbl.setStyleSheet("color: #F0F6FC; font-size: 13px; font-weight: 700;")
        layout.addWidget(title_lbl)

        self.image_label = QLabel("No Image")
        self.image_label.setObjectName("image_frame")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(220, 220)
        self.image_label.setStyleSheet(
            "background-color: #090C12; border: 1px solid #1E2636; "
            "border-radius: 10px; color: #484F58; font-size: 12px;"
        )
        layout.addWidget(self.image_label)

        self.caption_lbl = QLabel(caption)
        self.caption_lbl.setStyleSheet("color: #7D8590; font-size: 11px;")
        self.caption_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.caption_lbl.setWordWrap(True)
        layout.addWidget(self.caption_lbl)

    def set_image(self, pil_image: Image.Image, caption: str = ""):
        pixmap = pil_to_qpixmap(pil_image, max_size=240)
        self.image_label.setPixmap(pixmap)
        if caption:
            self.caption_lbl.setText(caption)

    def clear_image(self, placeholder: str = "Run analysis to view"):
        self.image_label.setPixmap(QPixmap())
        self.image_label.setText(placeholder)


class DropZone(QFrame):
    """Compact, sleek drag-and-drop image upload zone."""
    file_dropped = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("drop_zone")
        self.setAcceptDrops(True)
        self.setFixedHeight(110)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(24, 16, 24, 16)
        layout.setSpacing(18)

        icon_lbl = QLabel("🩻")
        icon_lbl.setStyleSheet("font-size: 32px;")
        layout.addWidget(icon_lbl)

        text_col = QVBoxLayout()
        text_col.setSpacing(3)
        main_text = QLabel("Drag & Drop Medical X-ray Here")
        main_text.setStyleSheet("color: #F0F6FC; font-size: 15px; font-weight: 700;")
        sub_text = QLabel("Supports JPEG, PNG, BMP — Chest X-rays, Bone Scans, Radiographs")
        sub_text.setStyleSheet("color: #7D8590; font-size: 12px;")
        text_col.addWidget(main_text)
        text_col.addWidget(sub_text)
        layout.addLayout(text_col)

        layout.addStretch()

        self.browse_btn = QPushButton("Browse File")
        self.browse_btn.setObjectName("btn_primary")
        self.browse_btn.setFixedSize(135, 38)
        self.browse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self.browse_btn)

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self.setStyleSheet(
                "#drop_zone { background-color: #151C2C; border: 2px dashed #388BFD; border-radius: 16px; }"
            )

    def dragLeaveEvent(self, event):
        self.setStyleSheet("")

    def dropEvent(self, event: QDropEvent):
        self.setStyleSheet("")
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                self.file_dropped.emit(path)


class ProbabilityRow(QWidget):
    """A clean labeled probability bar for one condition."""
    def __init__(self, name: str, prob: float, parent=None):
        super().__init__(parent)
        self.setStyleSheet("background: transparent;")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 3, 0, 3)
        layout.setSpacing(4)

        top_row = QHBoxLayout()
        name_lbl = QLabel(name)
        name_lbl.setStyleSheet("color: #D0D7DE; font-size: 12px; font-weight: 500;")
        pct_lbl = QLabel(f"{prob:.1f}%")
        pct_lbl.setStyleSheet("color: #7D8590; font-size: 12px; font-weight: 600;")
        top_row.addWidget(name_lbl)
        top_row.addStretch()
        top_row.addWidget(pct_lbl)
        layout.addLayout(top_row)

        bar = QProgressBar()
        bar.setValue(int(prob))
        bar.setMaximum(100)
        bar.setTextVisible(False)
        bar.setFixedHeight(6)

        if prob >= 55:
            color = "#F85149"
        elif prob >= 30:
            color = "#E3B341"
        else:
            color = "#3FB950"
        bar.setStyleSheet(
            f"QProgressBar {{ background: #1C2333; border-radius: 3px; border: none; }}"
            f"QProgressBar::chunk {{ background-color: {color}; border-radius: 3px; }}"
        )
        layout.addWidget(bar)


class AnalyzePage(QWidget):
    """Main analysis page with upload, 3-panel visualization, and plain-language summary."""
    analysis_done = pyqtSignal(object, object)
    open_report_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._api_key = os.getenv("GEMINI_API_KEY", "")
        self._language = "English"
        self._alpha = 0.45
        self._current_image = None
        self._last_result = None
        self._worker = None

        try:
            self.detector = MedVisionDetector()
        except Exception as e:
            self.detector = None
            print(f"[MedVision] Detector load error: {e}")

        self._build_ui()

    def _build_ui(self):
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content = QWidget()
        content.setObjectName("page_scroll_content")
        scroll.setWidget(content)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        main_layout = QVBoxLayout(content)
        main_layout.setContentsMargins(28, 20, 28, 24)
        main_layout.setSpacing(18)

        # ---- Compact Drop Zone ----
        self.drop_zone = DropZone()
        self.drop_zone.browse_btn.clicked.connect(self._browse_file)
        self.drop_zone.file_dropped.connect(self.load_image_from_path)
        main_layout.addWidget(self.drop_zone)

        # ---- Action Bar ----
        btn_row = QHBoxLayout()
        btn_row.setSpacing(14)

        self.analyze_btn = QPushButton("🔬  Run AI Analysis")
        self.analyze_btn.setObjectName("btn_primary")
        self.analyze_btn.setFixedHeight(42)
        self.analyze_btn.setEnabled(False)
        self.analyze_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.analyze_btn.clicked.connect(self._run_analysis)
        btn_row.addWidget(self.analyze_btn)

        self.clear_btn = QPushButton("✕  Clear")
        self.clear_btn.setFixedHeight(42)
        self.clear_btn.setVisible(False)
        self.clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_btn.clicked.connect(self._clear_scan)
        btn_row.addWidget(self.clear_btn)

        self.status_label = QLabel("Upload an X-ray or pick a case from Sample Library")
        self.status_label.setStyleSheet("color: #7D8590; font-size: 13px;")
        btn_row.addWidget(self.status_label)
        btn_row.addStretch()

        self.view_report_btn = QPushButton("📋  View Full Report →")
        self.view_report_btn.setFixedHeight(38)
        self.view_report_btn.setVisible(False)
        self.view_report_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.view_report_btn.clicked.connect(self.open_report_requested.emit)
        btn_row.addWidget(self.view_report_btn)

        main_layout.addLayout(btn_row)

        # ---- Visualization Cards Row ----
        cards_row = QHBoxLayout()
        cards_row.setSpacing(16)
        self.card_original = ImageCard("1. Original X-Ray", "Uploaded scan")
        self.card_heatmap = ImageCard("2. AI Focus Map", "Where the AI is looking")
        self.card_overlay = ImageCard("3. Highlighted View", "Combined scan & focus map")
        cards_row.addWidget(self.card_original)
        cards_row.addWidget(self.card_heatmap)
        cards_row.addWidget(self.card_overlay)
        main_layout.addLayout(cards_row)

        # ---- Live Heatmap Opacity Slider ----
        self.blend_bar = QFrame()
        self.blend_bar.setObjectName("card")
        self.blend_bar.setVisible(False)
        bb_layout = QHBoxLayout(self.blend_bar)
        bb_layout.setContentsMargins(18, 10, 18, 10)
        bb_layout.setSpacing(14)

        bb_lbl = QLabel("🎚️  Heatmap Overlay Blend:")
        bb_lbl.setStyleSheet("color: #8B949E; font-size: 12px; font-weight: 600;")
        self.alpha_slider = QSlider(Qt.Orientation.Horizontal)
        self.alpha_slider.setMinimum(10)
        self.alpha_slider.setMaximum(90)
        self.alpha_slider.setValue(45)
        self.alpha_slider.valueChanged.connect(self._on_alpha_live_change)
        self.alpha_val_lbl = QLabel("45%")
        self.alpha_val_lbl.setFixedWidth(40)
        self.alpha_val_lbl.setStyleSheet("color: #58A6FF; font-size: 12px; font-weight: 700;")

        bb_layout.addWidget(bb_lbl)
        bb_layout.addWidget(self.alpha_slider)
        bb_layout.addWidget(self.alpha_val_lbl)
        main_layout.addWidget(self.blend_bar)

        # ---- Simple-Language Summary Card (shown after analysis) ----
        self.summary_card = QFrame()
        self.summary_card.setObjectName("summary_card")
        self.summary_card.setVisible(False)
        sc_layout = QVBoxLayout(self.summary_card)
        sc_layout.setContentsMargins(20, 16, 20, 16)
        sc_layout.setSpacing(8)

        sc_top = QHBoxLayout()
        self.summary_title = QLabel("In Simple Words")
        self.summary_title.setStyleSheet("color: #58A6FF; font-size: 15px; font-weight: 700;")
        self.provider_badge = QLabel("")
        self.provider_badge.setStyleSheet("color: #7D8590; font-size: 11px;")
        sc_top.addWidget(self.summary_title)
        sc_top.addStretch()
        sc_top.addWidget(self.provider_badge)
        sc_layout.addLayout(sc_top)

        self.summary_body = QLabel("")
        self.summary_body.setWordWrap(True)
        self.summary_body.setStyleSheet("color: #E6EDF3; font-size: 13px; line-height: 1.5;")
        sc_layout.addWidget(self.summary_body)

        self.urgency_line = QLabel("")
        self.urgency_line.setWordWrap(True)
        self.urgency_line.setStyleSheet("color: #E3B341; font-size: 12px; font-weight: 600; padding-top: 4px;")
        sc_layout.addWidget(self.urgency_line)

        main_layout.addWidget(self.summary_card)

        # ---- Bottom Row: Finding Card + Probabilities ----
        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(16)

        finding_card = QFrame()
        finding_card.setObjectName("card")
        finding_card.setMinimumWidth(300)
        finding_layout = QVBoxLayout(finding_card)
        finding_layout.setContentsMargins(20, 18, 20, 18)
        finding_layout.setSpacing(12)

        fl = QLabel("PRIMARY FINDING")
        fl.setStyleSheet("color: #7D8590; font-size: 11px; font-weight: 700; letter-spacing: 1px;")
        finding_layout.addWidget(fl)

        self.badge_label = QLabel("Awaiting Analysis")
        self.badge_label.setObjectName("badge_moderate")
        self.badge_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.badge_label.setWordWrap(True)
        finding_layout.addWidget(self.badge_label)

        self.region_label = QLabel("📍  Area: —")
        self.region_label.setStyleSheet("color: #8B949E; font-size: 12px;")
        self.conf_label = QLabel("🎯  Confidence: —")
        self.conf_label.setStyleSheet("color: #8B949E; font-size: 12px;")
        self.severity_label = QLabel("⚠️  Priority: —")
        self.severity_label.setStyleSheet("color: #8B949E; font-size: 12px;")

        finding_layout.addWidget(self.region_label)
        finding_layout.addWidget(self.conf_label)
        finding_layout.addWidget(self.severity_label)
        finding_layout.addStretch()
        bottom_row.addWidget(finding_card)

        prob_card = QFrame()
        prob_card.setObjectName("card")
        prob_layout = QVBoxLayout(prob_card)
        prob_layout.setContentsMargins(20, 18, 20, 18)
        prob_layout.setSpacing(6)

        prob_title = QLabel("Condition Confidence Scores")
        prob_title.setObjectName("section_title")
        prob_layout.addWidget(prob_title)

        self.prob_container = QVBoxLayout()
        self.prob_container.setSpacing(2)
        prob_layout.addLayout(self.prob_container)

        for cond in MEDICAL_CONDITIONS:
            self.prob_container.addWidget(ProbabilityRow(cond, 0.0))

        prob_layout.addStretch()
        bottom_row.addWidget(prob_card, stretch=1)

        main_layout.addLayout(bottom_row)
        main_layout.addStretch()

    def _browse_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Medical Radiograph", "",
            "Image Files (*.jpg *.jpeg *.png *.bmp)"
        )
        if path:
            self.load_image_from_path(path)

    def load_image_from_path(self, path: str, auto_analyze: bool = False):
        try:
            self._current_image = Image.open(path).convert("RGB")
            self.card_original.set_image(self._current_image, os.path.basename(path))
            self.card_heatmap.clear_image("Run analysis to view")
            self.card_overlay.clear_image("Run analysis to view")
            self.summary_card.setVisible(False)
            self.view_report_btn.setVisible(False)
            self.blend_bar.setVisible(False)
            self.clear_btn.setVisible(True)

            self.analyze_btn.setEnabled(True)
            self.status_label.setText(f"Loaded: {os.path.basename(path)}")
            self.status_label.setStyleSheet("color: #3FB950; font-size: 13px;")
            self.badge_label.setText("Ready to Analyze")

            if auto_analyze:
                self._run_analysis()
        except Exception as e:
            self.status_label.setText(f"Error loading image: {e}")
            self.status_label.setStyleSheet("color: #F85149; font-size: 13px;")

    def _clear_scan(self):
        self._current_image = None
        self._last_result = None
        self.card_original.clear_image("No Image")
        self.card_heatmap.clear_image("No Image")
        self.card_overlay.clear_image("No Image")
        self.summary_card.setVisible(False)
        self.view_report_btn.setVisible(False)
        self.blend_bar.setVisible(False)
        self.clear_btn.setVisible(False)
        self.analyze_btn.setEnabled(False)
        self.status_label.setText("Upload an X-ray or pick a case from Sample Library")
        self.status_label.setStyleSheet("color: #7D8590; font-size: 13px;")
        self.badge_label.setText("Awaiting Analysis")
        self.badge_label.setObjectName("badge_moderate")
        self.badge_label.style().unpolish(self.badge_label)
        self.badge_label.style().polish(self.badge_label)
        self.region_label.setText("📍  Area: —")
        self.conf_label.setText("🎯  Confidence: —")
        self.severity_label.setText("⚠️  Priority: —")

    def _on_alpha_live_change(self, val: int):
        self._alpha = val / 100.0
        self.alpha_val_lbl.setText(f"{val}%")
        if self._last_result is not None:
            import numpy as np
            orig_np = np.array(self._last_result.original_image.convert("RGB"), dtype=np.float32)
            heat_np = np.array(self._last_result.heatmap_image.convert("RGB"), dtype=np.float32)
            blended = np.uint8(np.clip(self._alpha * heat_np + (1.0 - self._alpha) * orig_np, 0, 255))
            self.card_overlay.set_image(Image.fromarray(blended), f"Overlay (blend {val}%)")

    def apply_settings(self, settings: dict):
        self._api_key = settings.get("api_key", self._api_key)
        self._language = settings.get("language", self._language)
        self._alpha = settings.get("alpha", self._alpha)
        self.alpha_slider.setValue(int(self._alpha * 100))

    def _run_analysis(self):
        if not self._current_image or not self.detector:
            return

        self.analyze_btn.setEnabled(False)
        self.analyze_btn.setText("⏳  Analyzing...")
        self.status_label.setText("Analyzing scan with medical AI...")
        self.status_label.setStyleSheet("color: #58A6FF; font-size: 13px;")

        self._worker = AnalysisWorker(
            self.detector,
            self._current_image,
            self._api_key,
            self._language,
            self._alpha
        )
        self._worker.progress_update.connect(self._on_progress)
        self._worker.analysis_complete.connect(self._on_complete)
        self._worker.analysis_error.connect(self._on_error)
        self._worker.start()

    def _on_progress(self, msg: str):
        self.status_label.setText(msg)

    def _on_complete(self, result, report):
        self._last_result = result
        self.analyze_btn.setEnabled(True)
        self.analyze_btn.setText("🔬  Run AI Analysis")
        self.status_label.setText("Analysis complete")
        self.status_label.setStyleSheet("color: #3FB950; font-size: 13px;")

        self.card_heatmap.set_image(result.heatmap_image, "AI attention heatmap")
        self.card_overlay.set_image(result.overlay_image, f"Overlay (blend {self._alpha:.0%})")
        self.blend_bar.setVisible(True)

        severity = result.severity
        if "Urgent" in severity or "High" in severity:
            obj_name = "badge_urgent"
        elif result.primary_finding == "Normal":
            obj_name = "badge_normal"
        else:
            obj_name = "badge_moderate"

        self.badge_label.setText(result.primary_finding)
        self.badge_label.setObjectName(obj_name)
        self.badge_label.style().unpolish(self.badge_label)
        self.badge_label.style().polish(self.badge_label)

        self.region_label.setText(f"📍  Area: {result.anatomical_region}")
        self.conf_label.setText(f"🎯  Confidence: {result.confidence}%")
        self.severity_label.setText(f"⚠️  Priority: {severity}")

        # Simple inline summary
        self.summary_title.setText(f"💡  {report.title}")
        self.provider_badge.setText(report.provider)
        self.summary_body.setText(f"{report.patient_summary}\n\n{report.finding_explanation}")
        self.urgency_line.setText(f"Next Step: {report.urgency_recommendation}")
        self.summary_card.setVisible(True)
        self.view_report_btn.setVisible(True)

        while self.prob_container.count():
            item = self.prob_container.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        for cond in result.detected_conditions:
            self.prob_container.addWidget(ProbabilityRow(cond.name, cond.probability))

        self.analysis_done.emit(result, report)

    def _on_error(self, msg: str):
        self.analyze_btn.setEnabled(True)
        self.analyze_btn.setText("🔬  Run AI Analysis")
        self.status_label.setText("Error during analysis — check terminal log")
        self.status_label.setStyleSheet("color: #F85149; font-size: 13px;")
        print(f"[MedVision Analysis Error]\n{msg}")

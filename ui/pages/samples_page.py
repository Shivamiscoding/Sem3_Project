"""
MedVision AI — Sample Library Page
Pre-loaded test cases in a balanced 2x2 grid with one-click load & analyze.
"""

import os
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFrame, QScrollArea, QGridLayout, QSizePolicy
)
from PyQt6.QtCore import Qt, pyqtSignal
from PIL import Image

from ui.pages.analyze_page import pil_to_qpixmap
from download_dataset import create_realistic_xray_sample


SAMPLE_CASES = [
    {
        "id": "pneumonia_chest_xray.jpg",
        "title": "Pneumonia — Real Chest X-Ray",
        "subtitle": "Lung infection / cloudy opacity",
        "tag": "ANOMALY",
        "tag_color": "#FF7B72",
        "tag_bg": "#331416",
        "icon": "🦠",
        "description": "Real clinical chest X-ray showing lung infection (pneumonia). Click Load & Analyze to see AI detection and heatmap."
    },
    {
        "id": "cardiomegaly_chest_xray.jpg",
        "title": "Cardiomegaly — Real Chest X-Ray",
        "subtitle": "Enlarged heart silhouette (NIH Dataset)",
        "tag": "ANOMALY",
        "tag_color": "#E3B341",
        "tag_bg": "#2E220D",
        "icon": "🫀",
        "description": "Real NIH ChestX-ray8 scan where the heart outline is wider than normal. Ideal for testing cardiomegaly detection."
    },
    {
        "id": "normal_chest_xray.jpg",
        "title": "Normal Chest Radiograph",
        "subtitle": "Clear lung fields, normal heart size",
        "tag": "NORMAL",
        "tag_color": "#3FB950",
        "tag_bg": "#122E22",
        "icon": "🫁",
        "description": "Healthy reference chest scan with clear air-filled lungs and normal chest proportions."
    },
    {
        "id": "bone_fracture_xray.jpg",
        "title": "Bone Fracture — Forearm Scan",
        "subtitle": "Visible break along the bone shaft",
        "tag": "URGENT",
        "tag_color": "#FF7B72",
        "tag_bg": "#331416",
        "icon": "🦴",
        "description": "Forearm X-ray demonstrating a cortical fracture line for musculoskeletal anomaly testing."
    },
]


class SampleCard(QFrame):
    """A balanced sample case card with preview image and 1-click analyze button."""
    load_clicked = pyqtSignal(str)

    def __init__(self, case: dict, samples_dir: str, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumHeight(340)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        top_row = QHBoxLayout()
        icon = QLabel(case["icon"])
        icon.setStyleSheet("font-size: 22px;")
        top_row.addWidget(icon)

        title = QLabel(case["title"])
        title.setStyleSheet("color: #F0F6FC; font-size: 14px; font-weight: 700; padding-left: 6px;")
        top_row.addWidget(title)
        top_row.addStretch()

        tag = QLabel(case["tag"])
        tag.setStyleSheet(
            f"background-color: {case['tag_bg']}; color: {case['tag_color']}; "
            f"border: 1px solid {case['tag_color']}55; border-radius: 6px; "
            f"padding: 3px 10px; font-size: 10px; font-weight: 700; letter-spacing: 0.8px;"
        )
        top_row.addWidget(tag)
        layout.addLayout(top_row)

        img_path = os.path.join(samples_dir, case["id"])
        img_lbl = QLabel()
        img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        img_lbl.setFixedHeight(175)
        img_lbl.setStyleSheet("background-color: #090C12; border: 1px solid #1E2636; border-radius: 10px;")

        if os.path.exists(img_path):
            try:
                pil_img = Image.open(img_path).convert("RGB")
                img_lbl.setPixmap(pil_to_qpixmap(pil_img, max_size=165))
            except Exception:
                img_lbl.setText("Preview unavailable")
        else:
            img_lbl.setText("Sample missing")
        layout.addWidget(img_lbl)

        sub = QLabel(case["subtitle"])
        sub.setStyleSheet("color: #58A6FF; font-size: 12px; font-weight: 600;")
        layout.addWidget(sub)

        desc = QLabel(case["description"])
        desc.setStyleSheet("color: #8B949E; font-size: 12px;")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        layout.addStretch()

        load_btn = QPushButton("▶  Load & Analyze")
        load_btn.setObjectName("btn_primary")
        load_btn.setFixedHeight(38)
        load_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        load_btn.clicked.connect(lambda: self.load_clicked.emit(img_path))
        layout.addWidget(load_btn)


class SamplesPage(QWidget):
    sample_selected = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.samples_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data", "samples"
        )
        self._ensure_samples()
        self._build_ui()

    def _ensure_samples(self):
        os.makedirs(self.samples_dir, exist_ok=True)
        condition_map = {
            "normal_chest_xray.jpg": "Normal",
            "pneumonia_chest_xray.jpg": "Pneumonia",
            "cardiomegaly_chest_xray.jpg": "Cardiomegaly",
            "bone_fracture_xray.jpg": "Bone_Fracture"
        }
        for filename, cond in condition_map.items():
            path = os.path.join(self.samples_dir, filename)
            if not os.path.exists(path):
                try:
                    create_realistic_xray_sample(cond, path)
                except Exception:
                    pass

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll)

        content = QWidget()
        content.setObjectName("page_scroll_content")
        scroll.setWidget(content)

        layout = QVBoxLayout(content)
        layout.setContentsMargins(28, 22, 28, 24)
        layout.setSpacing(16)

        title = QLabel("Pre-loaded Medical Imaging Test Cases")
        title.setStyleSheet("color: #F0F6FC; font-size: 18px; font-weight: 700;")
        layout.addWidget(title)

        sub = QLabel("Click any sample below to load it into the analyzer and run AI detection automatically.")
        sub.setStyleSheet("color: #8B949E; font-size: 13px;")
        sub.setWordWrap(True)
        layout.addWidget(sub)

        grid = QGridLayout()
        grid.setSpacing(16)

        for idx, case in enumerate(SAMPLE_CASES):
            card = SampleCard(case, self.samples_dir)
            card.load_clicked.connect(self.sample_selected.emit)
            grid.addWidget(card, idx // 2, idx % 2)

        layout.addLayout(grid)
        layout.addStretch()

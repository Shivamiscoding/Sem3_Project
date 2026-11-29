"""
MedVision AI — Settings Page
API key configuration, model, language, and display preferences.
"""

import os
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFrame, QLineEdit, QComboBox, QSlider, QScrollArea
)
from PyQt6.QtCore import Qt, pyqtSignal
from dotenv import load_dotenv, set_key

load_dotenv()


class SettingsSection(QFrame):
    """A titled settings section card."""
    def __init__(self, title: str, icon: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.inner_layout = QVBoxLayout(self)
        self.inner_layout.setContentsMargins(20, 18, 20, 18)
        self.inner_layout.setSpacing(16)

        header = QHBoxLayout()
        if icon:
            icon_lbl = QLabel(icon)
            icon_lbl.setStyleSheet("font-size: 18px;")
            header.addWidget(icon_lbl)
        title_lbl = QLabel(title)
        title_lbl.setStyleSheet("color: #E6EDF3; font-size: 15px; font-weight: 700;")
        header.addWidget(title_lbl)
        header.addStretch()
        self.inner_layout.addLayout(header)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("background: #21262D; max-height: 1px; border: none;")
        self.inner_layout.addWidget(sep)

    def add_row(self, label: str, widget: QWidget, hint: str = ""):
        row = QVBoxLayout()
        row.setSpacing(6)
        lbl = QLabel(label)
        lbl.setStyleSheet("color: #8B949E; font-size: 12px; font-weight: 600; letter-spacing: 0.5px;")
        row.addWidget(lbl)
        row.addWidget(widget)
        if hint:
            hint_lbl = QLabel(hint)
            hint_lbl.setStyleSheet("color: #484F58; font-size: 11px;")
            hint_lbl.setWordWrap(True)
            row.addWidget(hint_lbl)
        self.inner_layout.addLayout(row)


class SettingsPage(QWidget):
    settings_changed = pyqtSignal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self):
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        root_layout.addWidget(scroll)

        content = QWidget()
        content.setObjectName("page_scroll_content")
        scroll.setWidget(content)

        outer = QVBoxLayout(content)
        outer.setContentsMargins(28, 24, 28, 24)
        outer.setSpacing(20)

        page_title = QLabel("Settings & Configuration")
        page_title.setStyleSheet("color: #E6EDF3; font-size: 18px; font-weight: 800;")
        outer.addWidget(page_title)

        page_sub = QLabel("Configure AI brain, model parameters, language, and display options.")
        page_sub.setStyleSheet("color: #8B949E; font-size: 13px;")
        outer.addWidget(page_sub)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("background: #21262D; max-height: 1px; border: none;")
        outer.addWidget(sep)

        # ---- AI Brain Section ----
        ai_section = SettingsSection("AI Brain Configuration", "🧠")

        self.api_key_input = QLineEdit()
        self.api_key_input.setPlaceholderText("Enter your Gemini API key (Free from Google AI Studio)")
        self.api_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        saved_key = os.getenv("GEMINI_API_KEY", "")
        if saved_key:
            self.api_key_input.setText(saved_key)
        ai_section.add_row(
            "GOOGLE GEMINI API KEY",
            self.api_key_input,
            "Free tier from https://aistudio.google.com/app/apikey  |  Leave blank to use offline clinical engine."
        )

        # API key toggle visibility
        key_actions = QHBoxLayout()
        toggle_btn = QPushButton("👁  Show Key")
        toggle_btn.setFixedHeight(32)
        toggle_btn.clicked.connect(self._toggle_key_visibility)
        self._showing_key = False

        get_key_btn = QPushButton("🔗  Get Free API Key")
        get_key_btn.setFixedHeight(32)
        get_key_btn.clicked.connect(self._open_api_link)

        key_actions.addWidget(toggle_btn)
        key_actions.addWidget(get_key_btn)
        key_actions.addStretch()
        ai_section.inner_layout.addLayout(key_actions)

        self.api_status = QLabel("⏳  Status: Not verified (save to verify)")
        self.api_status.setStyleSheet("color: #8B949E; font-size: 12px;")
        ai_section.inner_layout.addWidget(self.api_status)

        outer.addWidget(ai_section)

        # ---- Model Section ----
        model_section = SettingsSection("Analysis Parameters", "🔬")

        self.language_combo = QComboBox()
        self.language_combo.addItems(["English", "Hindi", "Spanish", "French", "Arabic"])
        model_section.add_row(
            "REPORT LANGUAGE",
            self.language_combo,
            "AI report will be generated in the selected language."
        )

        alpha_container = QWidget()
        alpha_layout = QHBoxLayout(alpha_container)
        alpha_layout.setContentsMargins(0, 0, 0, 0)
        self.alpha_slider = QSlider(Qt.Orientation.Horizontal)
        self.alpha_slider.setMinimum(10)
        self.alpha_slider.setMaximum(90)
        self.alpha_slider.setValue(45)
        self.alpha_slider.setTickInterval(10)
        self.alpha_lbl = QLabel("0.45")
        self.alpha_lbl.setFixedWidth(36)
        self.alpha_lbl.setStyleSheet("color: #58A6FF; font-weight: 700; font-size: 13px;")
        self.alpha_slider.valueChanged.connect(lambda v: self.alpha_lbl.setText(f"{v/100:.2f}"))
        alpha_layout.addWidget(self.alpha_slider)
        alpha_layout.addWidget(self.alpha_lbl)
        model_section.add_row(
            "GRAD-CAM OVERLAY INTENSITY",
            alpha_container,
            "Controls how strongly the heatmap is blended over the original radiograph image."
        )

        outer.addWidget(model_section)

        # ---- Model Info Section ----
        info_section = SettingsSection("Model Information", "ℹ️")

        info_grid = QVBoxLayout()
        for label, value in [
            ("Neural Architecture", "TorchXRayVision DenseNet121 (NIH, CheXpert, PadChest, RSNA Pneumonia)"),
            ("Explainability Method", "Gradient-weighted Class Activation Mapping (Grad-CAM)"),
            ("Supported Scan Types", "Chest X-ray (PA/AP), Bone Radiograph, General Radiograph"),
            ("Detectable Conditions", "Normal, Pneumonia, Cardiomegaly, Pleural Effusion, Pneumothorax, Atelectasis, Bone Fracture"),
            ("AI Report Provider", "Google Gemini Vision + Plain-Language Clinical Engine"),
            ("Compute Backend", "PyTorch CPU / CUDA (auto-detected)"),
        ]:
            row = QHBoxLayout()
            k = QLabel(label)
            k.setStyleSheet("color: #8B949E; font-size: 12px; font-weight: 600;")
            k.setFixedWidth(220)
            v = QLabel(value)
            v.setStyleSheet("color: #C9D1D9; font-size: 12px;")
            v.setWordWrap(True)
            row.addWidget(k)
            row.addWidget(v)
            row.addStretch()
            info_grid.addLayout(row)
        info_section.inner_layout.addLayout(info_grid)
        outer.addWidget(info_section)

        # ---- Save Button ----
        btn_row = QHBoxLayout()
        save_btn = QPushButton("💾  Save Settings")
        save_btn.setObjectName("btn_primary")
        save_btn.setFixedHeight(44)
        save_btn.setFixedWidth(200)
        save_btn.clicked.connect(self._save_settings)
        btn_row.addWidget(save_btn)
        self.save_status_lbl = QLabel("")
        self.save_status_lbl.setStyleSheet("color: #3FB950; font-size: 13px; padding-left: 12px;")
        btn_row.addWidget(self.save_status_lbl)
        btn_row.addStretch()
        outer.addLayout(btn_row)

        outer.addStretch()

    def _toggle_key_visibility(self):
        self._showing_key = not self._showing_key
        self.api_key_input.setEchoMode(
            QLineEdit.EchoMode.Normal if self._showing_key else QLineEdit.EchoMode.Password
        )

    def _open_api_link(self):
        import subprocess
        subprocess.Popen(["open", "https://aistudio.google.com/app/apikey"])

    def _save_settings(self):
        api_key = self.api_key_input.text().strip()
        language = self.language_combo.currentText()
        alpha = self.alpha_slider.value() / 100.0

        # Persist to .env
        env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), ".env")
        try:
            with open(env_path, "w") as f:
                f.write(f"GEMINI_API_KEY={api_key}\n")
            os.environ["GEMINI_API_KEY"] = api_key
            self.api_status.setText("✅  API key saved successfully.")
            self.api_status.setStyleSheet("color: #3FB950; font-size: 12px;")
        except Exception as e:
            self.api_status.setText(f"❌  Save error: {e}")

        self.settings_changed.emit({
            "api_key": api_key,
            "language": language,
            "alpha": alpha
        })
        self.save_status_lbl.setText("✅  Settings applied to analyzer!")
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(3000, lambda: self.save_status_lbl.setText(""))

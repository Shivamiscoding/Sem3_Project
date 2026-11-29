"""
MedVision AI — Main Window
Professional dark-themed PyQt6 desktop application.
"""

import os
import sys
from pathlib import Path

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QPushButton, QLabel, QFrame, QStackedWidget, QStatusBar,
    QSizePolicy
)
from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QIcon, QFont, QPixmap, QColor, QPainter, QPainterPath

from ui.pages.analyze_page import AnalyzePage
from ui.pages.report_page import ReportPage
from ui.pages.samples_page import SamplesPage
from ui.pages.settings_page import SettingsPage


class LogoWidget(QWidget):
    """Renders the MedVision logo in the sidebar header."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(80)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 0, 20, 0)
        layout.setSpacing(2)
        layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        icon_row = QHBoxLayout()
        icon_row.setContentsMargins(0, 0, 0, 0)
        icon_row.setSpacing(10)

        pulse = QLabel("⬡")
        pulse.setStyleSheet("color: #1F6FEB; font-size: 26px; font-weight: 900;")
        icon_row.addWidget(pulse)

        name_col = QVBoxLayout()
        name_col.setSpacing(0)
        app_name = QLabel("MedVision")
        app_name.setStyleSheet("color: #E6EDF3; font-size: 17px; font-weight: 800; letter-spacing: -0.3px;")
        sub_name = QLabel("AI Diagnostic Suite")
        sub_name.setStyleSheet("color: #58A6FF; font-size: 10px; font-weight: 600; letter-spacing: 1.5px; text-transform: uppercase;")
        name_col.addWidget(app_name)
        name_col.addWidget(sub_name)

        icon_row.addLayout(name_col)
        icon_row.addStretch()
        layout.addLayout(icon_row)


class NavButton(QPushButton):
    """Sidebar navigation button."""
    def __init__(self, icon_char: str, label: str, parent=None):
        super().__init__(parent)
        self.icon_char = icon_char
        self.label = label
        self.setText(f"  {icon_char}   {label}")
        self.setFixedHeight(44)
        self.setObjectName("nav_button")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setCheckable(True)

    def set_active(self, active: bool):
        self.setObjectName("nav_button_active" if active else "nav_button")
        self.style().unpolish(self)
        self.style().polish(self)


class Sidebar(QWidget):
    """Left navigation sidebar."""
    def __init__(self, stack: QStackedWidget, parent=None):
        super().__init__(parent)
        self.setObjectName("sidebar")
        self.setFixedWidth(220)
        self.stack = stack
        self.nav_buttons = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Logo area
        logo = LogoWidget()
        logo.setObjectName("sidebar_logo_area")
        layout.addWidget(logo)

        # Thin separator
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("background: #21262D; max-height: 1px; border: none;")
        layout.addWidget(sep)

        # Navigation section label
        nav_label = QLabel("NAVIGATION")
        nav_label.setStyleSheet(
            "color: #484F58; font-size: 10px; font-weight: 700; "
            "letter-spacing: 1.5px; padding: 20px 20px 8px 20px;"
        )
        layout.addWidget(nav_label)

        # Nav buttons
        pages = [
            ("🔬", "Analyze Image", 0),
            ("📋", "Report Viewer", 1),
            ("📂", "Sample Library", 2),
            ("⚙️", "Settings", 3),
        ]

        for icon, label, idx in pages:
            btn = NavButton(icon, label)
            btn.clicked.connect(lambda checked, i=idx: self._switch_page(i))
            self.nav_buttons.append(btn)
            layout.addWidget(btn)

        layout.addStretch()

        # Bottom version label
        sep2 = QFrame()
        sep2.setFrameShape(QFrame.Shape.HLine)
        sep2.setStyleSheet("background: #21262D; max-height: 1px; border: none;")
        layout.addWidget(sep2)

        ver = QLabel("MedVision AI  v2.0  |  Gemini Vision")
        ver.setStyleSheet("color: #484F58; font-size: 10px; padding: 12px 20px;")
        layout.addWidget(ver)

        self._switch_page(0)

    def _switch_page(self, index: int):
        self.stack.setCurrentIndex(index)
        for i, btn in enumerate(self.nav_buttons):
            btn.set_active(i == index)


class HeaderBar(QWidget):
    """Top application header bar."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("header_bar")
        self.setFixedHeight(64)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(28, 0, 28, 0)

        self.title_label = QLabel("Image Analysis")
        self.title_label.setObjectName("header_title")

        self.subtitle_label = QLabel("Upload a medical radiograph to begin AI analysis")
        self.subtitle_label.setObjectName("header_subtitle")

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        title_col.addWidget(self.title_label)
        title_col.addWidget(self.subtitle_label)
        layout.addLayout(title_col)

        layout.addStretch()

        # Status indicator
        self.status_dot = QLabel("●")
        self.status_dot.setStyleSheet("color: #3FB950; font-size: 10px;")
        self.status_text = QLabel("Ready")
        self.status_text.setStyleSheet("color: #3FB950; font-size: 12px; font-weight: 600;")

        layout.addWidget(self.status_dot)
        layout.addWidget(self.status_text)

    def set_title(self, title: str, subtitle: str = ""):
        self.title_label.setText(title)
        self.subtitle_label.setText(subtitle)

    def set_status(self, text: str, color: str = "#3FB950"):
        self.status_dot.setStyleSheet(f"color: {color}; font-size: 10px;")
        self.status_text.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 600;")
        self.status_text.setText(text)


class MedVisionMainWindow(QMainWindow):
    """Main application window."""
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MedVision AI — Medical Imaging Diagnostic Suite")
        self.setMinimumSize(1280, 820)
        self.resize(1400, 900)

        # Central widget
        central = QWidget()
        central.setObjectName("central_widget")
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Page stack
        self.stack = QStackedWidget()
        self.stack.setContentsMargins(0, 0, 0, 0)

        # Instantiate all pages
        self.analyze_page = AnalyzePage()
        self.report_page = ReportPage()
        self.samples_page = SamplesPage()
        self.settings_page = SettingsPage()

        self.stack.addWidget(self.analyze_page)   # 0
        self.stack.addWidget(self.report_page)    # 1
        self.stack.addWidget(self.samples_page)   # 2
        self.stack.addWidget(self.settings_page)  # 3

        # Wire pages together
        self.analyze_page.analysis_done.connect(self._on_analysis_complete)
        self.analyze_page.open_report_requested.connect(lambda: self.sidebar._switch_page(1))
        self.samples_page.sample_selected.connect(self._on_sample_chosen)
        self.settings_page.settings_changed.connect(self.analyze_page.apply_settings)

        # Sidebar + header column
        right_col = QVBoxLayout()
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(0)

        self.header = HeaderBar()
        right_col.addWidget(self.header)

        # Separator under header
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("background: #21262D; max-height: 1px; border: none;")
        right_col.addWidget(sep)

        right_col.addWidget(self.stack)

        right_wrapper = QWidget()
        right_wrapper.setLayout(right_col)

        # Build sidebar (needs stack reference)
        self.sidebar = Sidebar(self.stack)
        self.stack.currentChanged.connect(self._on_page_changed)

        root_layout.addWidget(self.sidebar)

        # Thin vertical separator
        vsep = QFrame()
        vsep.setFrameShape(QFrame.Shape.VLine)
        vsep.setStyleSheet("background: #21262D; max-width: 1px; border: none;")
        root_layout.addWidget(vsep)

        root_layout.addWidget(right_wrapper)

        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("MedVision AI ready.  Upload an X-ray or select a sample from the library.")

        self._on_page_changed(0)

    def _on_page_changed(self, index: int):
        titles = [
            ("Image Analysis", "Upload a medical radiograph to begin AI anomaly detection"),
            ("Report Viewer", "Plain-language AI-generated patient report"),
            ("Sample Library", "Pre-loaded medical imaging test cases"),
            ("Settings & Configuration", "API keys, model, and display preferences"),
        ]
        t, s = titles[index]
        self.header.set_title(t, s)

    def _on_sample_chosen(self, path: str):
        self.sidebar._switch_page(0)
        self.analyze_page.load_image_from_path(path, auto_analyze=True)

    def _on_analysis_complete(self, result, report):
        self.report_page.display_report(result, report)
        self.status_bar.showMessage(
            f"Analysis complete — {result.primary_finding} ({result.confidence}% confidence)"
        )
        self.header.set_status("Analysis Complete", "#3FB950")

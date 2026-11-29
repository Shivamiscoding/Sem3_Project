"""
MedVision AI — Report Viewer Page
Displays the AI-generated patient-friendly clinical report.
"""

import os
from pathlib import Path
from datetime import datetime

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFrame, QScrollArea, QTextEdit, QTabWidget, QCheckBox,
    QFileDialog, QSizePolicy, QGridLayout, QSpacerItem
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont, QTextCursor

from ui.pages.analyze_page import pil_to_qpixmap


class InfoBlock(QFrame):
    """A styled info card block showing a labeled value."""
    def __init__(self, icon: str, label: str, value: str = "—", parent=None):
        super().__init__(parent)
        self.setObjectName("card_elevated")
        self.setFixedHeight(76)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(4)

        top = QHBoxLayout()
        icon_lbl = QLabel(icon)
        icon_lbl.setStyleSheet("font-size: 15px;")
        lbl = QLabel(label)
        lbl.setStyleSheet("color: #8B949E; font-size: 11px; font-weight: 600; letter-spacing: 0.5px;")
        top.addWidget(icon_lbl)
        top.addWidget(lbl)
        top.addStretch()
        layout.addLayout(top)

        self.value_lbl = QLabel(value)
        self.value_lbl.setStyleSheet("color: #E6EDF3; font-size: 13px; font-weight: 700;")
        self.value_lbl.setWordWrap(True)
        layout.addWidget(self.value_lbl)

    def set_value(self, value: str, color: str = "#E6EDF3"):
        self.value_lbl.setText(value)
        self.value_lbl.setStyleSheet(f"color: {color}; font-size: 13px; font-weight: 700;")


class SymptomCheckItem(QFrame):
    """A styled checklist item for doctor questions."""
    def __init__(self, text: str, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(10)
        cb = QCheckBox()
        cb.setStyleSheet("QCheckBox::indicator { width: 16px; height: 16px; } "
                         "QCheckBox::indicator:unchecked { background: #21262D; border: 1px solid #30363D; border-radius: 4px; }"
                         "QCheckBox::indicator:checked { background: #1F6FEB; border: 1px solid #1F6FEB; border-radius: 4px; }")
        lbl = QLabel(text)
        lbl.setWordWrap(True)
        lbl.setStyleSheet("color: #C9D1D9; font-size: 12px; line-height: 1.4;")
        layout.addWidget(cb, alignment=Qt.AlignmentFlag.AlignTop)
        layout.addWidget(lbl)
        layout.addStretch()


class ReportPage(QWidget):
    """Patient-friendly clinical report viewer."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._current_report = None
        self._current_result = None
        self._build_ui()

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        # Scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        outer.addWidget(scroll)

        content = QWidget()
        content.setObjectName("page_scroll_content")
        scroll.setWidget(content)

        layout = QVBoxLayout(content)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(20)

        # Empty state
        self.empty_label = QLabel(
            "📋\n\nNo report yet.\n\nGo to Analyze Image and run analysis to generate a clinical report."
        )
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setStyleSheet("color: #484F58; font-size: 15px; line-height: 1.8;")
        layout.addWidget(self.empty_label)

        # Report container (hidden until populated)
        self.report_widget = QWidget()
        self.report_widget.setVisible(False)
        report_layout = QVBoxLayout(self.report_widget)
        report_layout.setContentsMargins(0, 0, 0, 0)
        report_layout.setSpacing(20)

        # ---- Top meta row ----
        meta_row = QGridLayout()
        meta_row.setSpacing(12)

        self.block_finding = InfoBlock("🔬", "PRIMARY FINDING")
        self.block_confidence = InfoBlock("🎯", "CONFIDENCE SCORE")
        self.block_severity = InfoBlock("⚠️", "URGENCY LEVEL")
        self.block_region = InfoBlock("📍", "ANATOMICAL REGION")
        self.block_provider = InfoBlock("🧠", "AI PROVIDER")
        self.block_date = InfoBlock("🗓️", "ANALYSIS DATE", datetime.now().strftime("%d %b %Y, %H:%M"))

        meta_row.addWidget(self.block_finding, 0, 0)
        meta_row.addWidget(self.block_confidence, 0, 1)
        meta_row.addWidget(self.block_severity, 0, 2)
        meta_row.addWidget(self.block_region, 1, 0)
        meta_row.addWidget(self.block_provider, 1, 1)
        meta_row.addWidget(self.block_date, 1, 2)
        report_layout.addLayout(meta_row)

        # ---- Tabs ----
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)

        # Tab 1: Summary
        tab_summary = QWidget()
        ts_layout = QVBoxLayout(tab_summary)
        ts_layout.setContentsMargins(20, 18, 20, 18)
        ts_layout.setSpacing(16)

        sum_title = QLabel("Plain-Language Summary")
        sum_title.setObjectName("section_title")
        ts_layout.addWidget(sum_title)

        self.summary_text = QTextEdit()
        self.summary_text.setReadOnly(True)
        self.summary_text.setMinimumHeight(140)
        self.summary_text.setStyleSheet(
            "QTextEdit { background: #0D1117; border: 1px solid #21262D; border-radius: 8px; "
            "color: #C9D1D9; padding: 12px; font-size: 14px; line-height: 1.6; }"
        )
        ts_layout.addWidget(self.summary_text)

        exp_title = QLabel("What Does This Mean? (In Simple Terms)")
        exp_title.setObjectName("section_title")
        ts_layout.addWidget(exp_title)

        self.explanation_text = QTextEdit()
        self.explanation_text.setReadOnly(True)
        self.explanation_text.setMinimumHeight(120)
        self.explanation_text.setStyleSheet(
            "QTextEdit { background: #0D1117; border: 1px solid #21262D; border-radius: 8px; "
            "color: #C9D1D9; padding: 12px; font-size: 13px; line-height: 1.6; }"
        )
        ts_layout.addWidget(self.explanation_text)
        ts_layout.addStretch()
        self.tabs.addTab(tab_summary, "💡  Summary")

        # Tab 2: Symptoms & Action
        tab_action = QWidget()
        ta_layout = QVBoxLayout(tab_action)
        ta_layout.setContentsMargins(20, 18, 20, 18)
        ta_layout.setSpacing(14)

        urgency_title = QLabel("Recommended Action & Urgency")
        urgency_title.setObjectName("section_title")
        ta_layout.addWidget(urgency_title)

        self.urgency_frame = QFrame()
        self.urgency_frame.setObjectName("badge_moderate")
        urgency_fl = QVBoxLayout(self.urgency_frame)
        self.urgency_text = QLabel("— Run analysis to see urgency recommendation —")
        self.urgency_text.setWordWrap(True)
        self.urgency_text.setStyleSheet("font-size: 13px; font-weight: 600;")
        urgency_fl.addWidget(self.urgency_text)
        ta_layout.addWidget(self.urgency_frame)

        symp_title = QLabel("Symptoms to Watch For")
        symp_title.setObjectName("section_title")
        ta_layout.addWidget(symp_title)

        self.symptoms_container = QVBoxLayout()
        self.symptoms_container.setSpacing(4)
        ta_layout.addLayout(self.symptoms_container)
        ta_layout.addStretch()
        self.tabs.addTab(tab_action, "🩺  Symptoms & Action")

        # Tab 3: Doctor Questions
        tab_questions = QWidget()
        tq_layout = QVBoxLayout(tab_questions)
        tq_layout.setContentsMargins(20, 18, 20, 18)
        tq_layout.setSpacing(14)

        q_title = QLabel("Questions to Ask Your Doctor")
        q_title.setObjectName("section_title")
        tq_layout.addWidget(q_title)

        q_sub = QLabel("Check off the questions you want to bring up at your next appointment:")
        q_sub.setStyleSheet("color: #8B949E; font-size: 12px;")
        tq_layout.addWidget(q_sub)

        self.questions_container = QVBoxLayout()
        self.questions_container.setSpacing(4)
        tq_layout.addLayout(self.questions_container)
        tq_layout.addStretch()
        self.tabs.addTab(tab_questions, "❓  Doctor Questions")

        # Tab 4: Full Raw Report
        tab_full = QWidget()
        tf_layout = QVBoxLayout(tab_full)
        tf_layout.setContentsMargins(20, 18, 20, 18)
        tf_layout.setSpacing(12)

        full_title = QLabel("Full AI Report (Raw Markdown)")
        full_title.setObjectName("section_title")
        tf_layout.addWidget(full_title)

        self.full_report_text = QTextEdit()
        self.full_report_text.setReadOnly(True)
        self.full_report_text.setStyleSheet(
            "QTextEdit { background: #0D1117; border: 1px solid #21262D; border-radius: 8px; "
            "color: #C9D1D9; padding: 14px; font-family: 'Courier New', monospace; font-size: 12px; line-height: 1.6; }"
        )
        tf_layout.addWidget(self.full_report_text)
        self.tabs.addTab(tab_full, "📄  Full Report")

        report_layout.addWidget(self.tabs)

        # ---- Export Buttons ----
        export_row = QHBoxLayout()
        export_row.setSpacing(12)

        self.export_txt_btn = QPushButton("💾  Save as TXT Report")
        self.export_txt_btn.setObjectName("btn_success")
        self.export_txt_btn.setFixedHeight(40)
        self.export_txt_btn.clicked.connect(self._export_txt)

        self.export_md_btn = QPushButton("📋  Copy to Clipboard")
        self.export_md_btn.setFixedHeight(40)
        self.export_md_btn.clicked.connect(self._copy_to_clipboard)

        export_row.addWidget(self.export_txt_btn)
        export_row.addWidget(self.export_md_btn)
        export_row.addStretch()
        report_layout.addLayout(export_row)

        # Disclaimer
        disclaimer_frame = QFrame()
        disclaimer_frame.setObjectName("card")
        disclaimer_frame.setStyleSheet(
            "#card { background: #1A1A2E; border: 1px solid #3D1A1A; border-radius: 10px; padding: 14px; }"
        )
        disc_layout = QHBoxLayout(disclaimer_frame)
        disc_icon = QLabel("⚖️")
        disc_icon.setStyleSheet("font-size: 18px;")
        disc_text = QLabel(
            "<b style='color:#FF7B72;'>Medical Disclaimer:</b> "
            "<span style='color:#8B949E;'>This AI report is for educational and triage purposes only. "
            "It does not constitute a medical diagnosis. Always consult a licensed radiologist or physician. "
            "In emergencies, call emergency services immediately.</span>"
        )
        disc_text.setWordWrap(True)
        disc_text.setTextFormat(Qt.TextFormat.RichText)
        disc_text.setStyleSheet("font-size: 11px;")
        disc_layout.addWidget(disc_icon, alignment=Qt.AlignmentFlag.AlignTop)
        disc_layout.addWidget(disc_text)
        report_layout.addWidget(disclaimer_frame)

        layout.addWidget(self.report_widget)
        layout.addStretch()

    def display_report(self, result, report):
        self._current_result = result
        self._current_report = report

        self.empty_label.setVisible(False)
        self.report_widget.setVisible(True)

        # Urgency color
        s = result.severity
        if "Urgent" in s or "High" in s:
            find_color = "#FF7B72"
            sev_color = "#FF7B72"
            urgency_obj = "badge_urgent"
        elif result.primary_finding == "Normal":
            find_color = "#3FB950"
            sev_color = "#3FB950"
            urgency_obj = "badge_normal"
        else:
            find_color = "#E3B341"
            sev_color = "#E3B341"
            urgency_obj = "badge_moderate"

        self.block_finding.set_value(result.primary_finding, find_color)
        self.block_confidence.set_value(f"{result.confidence}%")
        self.block_severity.set_value(result.severity, sev_color)
        self.block_region.set_value(result.anatomical_region)
        self.block_provider.set_value(report.provider)
        self.block_date.set_value(datetime.now().strftime("%d %b %Y, %H:%M"))

        # Summary tab
        self.summary_text.setPlainText(report.patient_summary)
        self.explanation_text.setPlainText(report.finding_explanation)

        # Urgency badge
        self.urgency_text.setText(f"🔔  {report.urgency_recommendation}")
        self.urgency_frame.setObjectName(urgency_obj)
        self.urgency_frame.style().unpolish(self.urgency_frame)
        self.urgency_frame.style().polish(self.urgency_frame)
        self.urgency_text.style().unpolish(self.urgency_text)
        self.urgency_text.style().polish(self.urgency_text)

        # Symptoms
        while self.symptoms_container.count():
            item = self.symptoms_container.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for s in report.common_symptoms:
            lbl = QLabel(f"  •  {s}")
            lbl.setStyleSheet("color: #C9D1D9; font-size: 13px; padding: 4px 0;")
            lbl.setWordWrap(True)
            self.symptoms_container.addWidget(lbl)

        # Doctor questions
        while self.questions_container.count():
            item = self.questions_container.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for q in report.questions_for_doctor:
            self.questions_container.addWidget(SymptomCheckItem(q))

        # Full report
        self.full_report_text.setPlainText(report.full_markdown)

    def _export_txt(self):
        if not self._current_report:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Report", "MedVision_Report.txt", "Text Files (*.txt)"
        )
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self._current_report.full_markdown)

    def _copy_to_clipboard(self):
        if not self._current_report:
            return
        from PyQt6.QtWidgets import QApplication
        QApplication.clipboard().setText(self._current_report.full_markdown)
        self.export_md_btn.setText("✅  Copied!")
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(2000, lambda: self.export_md_btn.setText("📋  Copy to Clipboard"))

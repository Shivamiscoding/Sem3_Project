"""
MedVision AI Desktop Application
Professional Dark-Themed Medical Imaging Anomaly Detector
Main Entry Point
"""

import sys
import os

# Ensure the project root is on the Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QIcon, QFont, QFontDatabase

from ui.main_window import MedVisionMainWindow


def main():
    # Enable high DPI
    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "1"
    
    app = QApplication(sys.argv)
    app.setApplicationName("MedVision AI")
    app.setApplicationVersion("2.0.0")
    app.setOrganizationName("MedVision")

    # Apply global dark stylesheet
    with open(os.path.join(os.path.dirname(__file__), "ui", "dark_theme.qss"), "r") as f:
        app.setStyleSheet(f.read())

    window = MedVisionMainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

"""Thème sombre moderne (couleurs, police, feuille de style Qt)."""

BG = "#0f1117"
BG_SIDEBAR = "#0b0d12"
SURFACE = "#171a23"
SURFACE_2 = "#1f2330"
BORDER = "#2a2f3d"
TEXT = "#e8eaf2"
TEXT_DIM = "#8b91a5"
ACCENT = "#7c5cff"
ACCENT_HOVER = "#937aff"
ACCENT_2 = "#4cc9f0"
DANGER = "#ff5c7a"
SUCCESS = "#3ddc97"
WARNING = "#ffb547"

QSS = f"""
* {{
    font-family: "Segoe UI", "Inter", "Noto Sans", "DejaVu Sans", sans-serif;
    font-size: 10pt;
    color: {TEXT};
}}
QMainWindow, QWidget#Root {{ background: {BG}; }}
QWidget#Page {{ background: {BG}; }}
QWidget#Sidebar {{ background: {BG_SIDEBAR}; border-right: 1px solid {BORDER}; }}
QLabel#Logo {{ font-size: 17pt; font-weight: 700; color: {TEXT}; padding: 4px 0 0 4px; }}
QLabel#LogoSub {{ color: {TEXT_DIM}; font-size: 8.5pt; padding-left: 5px; }}
QPushButton#Nav {{
    text-align: left; padding: 10px 14px; border: none; border-radius: 10px;
    background: transparent; color: {TEXT_DIM}; font-size: 10.5pt;
}}
QPushButton#Nav:hover {{ background: {SURFACE}; color: {TEXT}; }}
QPushButton#Nav:checked {{ background: {SURFACE_2}; color: {TEXT}; font-weight: 600; }}
QPushButton#Nav:disabled {{ color: #4a5065; }}

QLabel#H1 {{ font-size: 20pt; font-weight: 700; }}
QLabel#H2 {{ font-size: 13pt; font-weight: 600; }}
QLabel#Dim {{ color: {TEXT_DIM}; }}
QLabel#Small {{ color: {TEXT_DIM}; font-size: 8.5pt; }}
QLabel#Stat {{ font-size: 22pt; font-weight: 700; }}

QFrame#Card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 14px; }}
QFrame#TrackRow {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; }}
QFrame#TrackRow[selected="true"] {{ border: 1px solid {ACCENT}; }}
QFrame#DropZone {{ background: {SURFACE}; border: 2px dashed {BORDER}; border-radius: 16px; }}
QFrame#DropZone[hover="true"] {{ border-color: {ACCENT}; background: #1a1830; }}

QPushButton {{
    background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 9px;
    padding: 7px 14px;
}}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:pressed {{ background: {BORDER}; }}
QPushButton:disabled {{ color: #555b6e; border-color: #23273280; }}
QPushButton#Primary {{
    background: {ACCENT}; border: none; color: white; font-weight: 600; padding: 10px 22px;
}}
QPushButton#Primary:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#Primary:disabled {{ background: #3b3466; color: #9a95b8; }}
QPushButton#Flag {{ color: {WARNING}; }}
QPushButton#Flag:hover {{ border-color: {WARNING}; }}
QPushButton#Flag:disabled {{ color: #6b5a3a; }}
QPushButton#Danger {{ color: {DANGER}; }}
QPushButton#Segment {{ padding: 6px 14px; }}
QPushButton#Tool {{ padding: 5px 10px; }}
QPushButton#Tool:checked {{ background: {ACCENT}; color: white; border-color: {ACCENT}; }}
QPushButton#Segment:checked {{ background: {ACCENT}; color: white; border-color: {ACCENT}; }}
QPushButton#Toggle {{ padding: 4px 0; min-width: 28px; max-width: 28px; font-weight: 700; border-radius: 7px; }}
QPushButton#Toggle:checked {{ background: {ACCENT}; color: white; border: none; }}
QPushButton#ToggleSolo:checked {{ background: {WARNING}; color: #1a1300; border: none; }}
QPushButton#Play {{
    background: {ACCENT}; border: none; border-radius: 22px; min-width: 44px; max-width: 44px;
    min-height: 44px; max-height: 44px; font-size: 15pt; color: white; padding: 0;
}}
QPushButton#Play:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#Segment {{ padding: 12px 16px; border-radius: 12px; text-align: left; }}
QPushButton#Segment:checked {{ border: 2px solid {ACCENT}; background: #1d1a33; }}

QLineEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 9px; padding: 8px 10px;
    selection-background-color: {ACCENT};
}}
QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QLineEdit#Big {{ font-size: 12pt; padding: 12px 14px; border-radius: 12px; }}
QComboBox QAbstractItemView {{ background: {SURFACE_2}; border: 1px solid {BORDER}; selection-background-color: {ACCENT}; }}

QRadioButton, QCheckBox {{ spacing: 8px; padding: 4px 0; }}
QRadioButton::indicator {{ width: 14px; height: 14px; border-radius: 9px; border: 2px solid {TEXT_DIM}; background: transparent; }}
QRadioButton::indicator:checked {{ border: 2px solid {ACCENT}; background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5, stop:0 {ACCENT}, stop:0.55 {ACCENT}, stop:0.65 transparent); }}
QCheckBox::indicator {{ width: 14px; height: 14px; border-radius: 4px; border: 2px solid {TEXT_DIM}; background: transparent; }}
QCheckBox::indicator:checked {{ border: 2px solid {ACCENT}; background: {ACCENT}; }}

QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: white; width: 12px; height: 12px; margin: -4px 0; border-radius: 6px; }}

QProgressBar {{
    background: {SURFACE_2}; border: none; border-radius: 4px; height: 8px; text-align: center;
    color: transparent;
}}
QProgressBar::chunk {{
    border-radius: 4px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {ACCENT}, stop:1 {ACCENT_2});
}}

QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 30px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {BORDER}; border-radius: 4px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}

QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 12px; background: {SURFACE}; top: -1px; }}
QTabBar::tab {{ background: transparent; padding: 8px 16px; color: {TEXT_DIM}; border: none; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}

QListWidget {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; padding: 6px; outline: none; }}
QListWidget::item {{ padding: 10px; border-radius: 8px; margin: 2px 0; }}
QListWidget::item:selected {{ background: {SURFACE_2}; color: {TEXT}; }}
QListWidget::item:hover {{ background: #1b1f2b; }}

QTableWidget {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; gridline-color: {BORDER}; }}
QHeaderView::section {{ background: {SURFACE_2}; color: {TEXT_DIM}; border: none; padding: 6px; }}
QTableWidget::item {{ padding: 4px; }}

QDialog {{ background: {BG}; }}
QToolTip {{ background: {SURFACE_2}; color: {TEXT}; border: 1px solid {BORDER}; padding: 6px; border-radius: 6px; }}
QMessageBox {{ background: {BG}; }}
"""

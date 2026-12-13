"""Small vector symbols for modelling tools and the project tree."""

from functools import lru_cache

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QPixmap, QPainter
from PySide6.QtSvg import QSvgRenderer

# One view box throughout, in logical pixels.
_SYMBOLS = {
    "new": "M5 2h9l5 5v15H5z M14 2v6h5 M8 15h8 M12 11v8",
    "open": "M2 19V5h7l2 3h10v3 M2 20l3-9h18l-3 9z",
    "save": "M3 3h15l3 3v15H3z M7 3v7h10V3 M7 21v-7h10v7",
    "python": "M8 6 2 12l6 6 M16 6l6 6-6 6 M14 3 10 21",
    "undo": "M8 5 2 11l6 6 M3 11h10q8 0 8 8",
    "redo": "M16 5l6 6-6 6 M21 11H11q-8 0-8 8",
    "brick": "M2 7l10-5 10 5v11l-10 5-10-5z M2 7l10 5 10-5 M12 12v11",
    "drawbrick": "M3 8h16v13H3z M18 2v12 M12 8h11",
    "drawcylinder": "M2 13a8 8 0 1 0 16 0a8 8 0 1 0-16 0 M17 2v12 M11 8h12",
    "cylinder": "M4 6a8 3.5 0 1 0 16 0a8 3.5 0 1 0-16 0v12a8 3.5 0 0 0 16 0V6",
    "sphere": "M2 12a10 10 0 1 0 20 0a10 10 0 1 0-20 0 M10 2Q1 17 14 22 M3 9Q12 18 21 10",
    "material": "M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5",
    "unite": "M2 3h13v6h7v12H9v-6H2z M7 9h5 M9.5 6.5v5",
    "subtract": "M2 3h13v6H9v6H2z M9 9h13v12H9z M12 15h7",
    "intersect": "M2 3h13v12H2z M9 9h13v12H9z M9 12l3-3 M10 15l5-5 M13 15l2-2",
    "translate": "M2 14h8v8H2z M14 2h8v8h-8z M4 11V5h7 M8 2l3 3-3 3",
    "rotate": "M5 17a9 9 0 1 1 13 2 M4 11v6h6 M12 7l5 5-5 5-5-5z",
    "edit": "M3 16 17 2l5 5L8 21l-6 1z M14 5l5 5 M3 16l5 5",
    "delete": "M3 6h18 M9 6V3h6v3 M5 6l1 15h12l1-15 M10 10v7 M14 10v7",
    "domain": "M2 8V3h6 M16 3h6v5 M2 16v5h6 M16 21h6v-5 M6 8l6-3 6 3v8l-6 3-6-3z M6 8l6 3 6-3 M12 11v8",
    "pml": "M2 3h20v18H2z M6 7v10h12V7z M2 3l4 4 M22 3l-4 4 M2 21l4-4 M22 21l-4-4",
    "monitor": "M3 5h18v14H3z M8 9h8v6H8z M12 5V2 M12 19v3 M3 12H1 M21 12h2",
    "plane": "M2 16l5-9h15l-5 9z M12 21V3 M9 6l3-3 3 3",
    "sheet": "M2 12l10-5 10 5-10 5z M12 10V2 M9 5l3-3 3 3 M12 14v8 M9 19l3 3 3-3",
    "rectangle": "M3 5h18v14H3z M1 3h4v4H1z M19 17h4v4h-4z",
    "circle": "M3 12a9 9 0 1 0 18 0a9 9 0 1 0-18 0 M10 12h4 M12 10v4 M12 12l7-6",
    "polygon": "M3 7l10-4 9 7-4 10H6z M1 5h4v4H1z M16 18h4v4h-4z",
    "extrude": "M2 11l7-4h12l-7 4z M2 11v9h12l7-4V7 M14 11v9 M9 13V2 M6 5l3-3 3 3",
    "layer": "M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5",
    "faces": "M2 7l10-5 10 5v11l-10 5-10-5z M2 7l10 5 10-5 M12 12v11 M12 17l10-6 M14 21l8-5",
    "boundary": "M3 4h18v16H3z M3 12h4l2-4 3 8 3-8 2 4h4",
    "lumped": "M2 3h20V6H2z M2 18h20v3H2z M12 6v12 M8 10l4-4 4 4",
    "sweep": "M3 3v18h18 M4 7l5 1 2 4 2 6 2-7 3-5 4-1 M7 3v2 M13 3v2 M19 3v2",
    "port": "M3 6l11-4v16L3 22z M7 12h15 M18 8l4 4-4 4",
    "mesh": "M2 4h20v16H2z M2 4l6 8-6 8 M22 4l-6 8 6 8 M12 4 8 12l4 8 4-8-4-8 M2 12h20",
    "settings": "M3 5h5m4 0h9 M3 12h11m4 0h3 M3 19h5m4 0h9 M8 3h4v4H8z M14 10h4v4h-4z M8 17h4v4H8z",
    "solver": "M3 4h18v16H3z M5 12q3-12 7 0t7 0",
    "solve": "M6 3l15 9-15 9z",
    "stop": "M4 4h16v16H4z",
    "result": "M3 3v18h18 M6 15l4-7 5 8 6-12",
    "farfield": "M12 2a8 10 0 1 0 .01 0 M4 12a8 3 0 1 0 16 0 8 3 0 1 0-16 0 M12 2a3 10 0 1 0 .01 0",
    "polar": "M12 2a10 10 0 1 0 .01 0 M12 2v20 M2 12h20 M12 12c-11-10 11-10 0 0s11 10 0 0",
    "fit": "M2 9V3h7 M15 3h7v6 M2 15v6h7 M15 21h7v-6 M7 12h10 M12 7v10",
    "parameter": "M3 20h18 M4 12h5l5-8h4 M8 8l5 8h5",
    "section": "M3 3h18v18H3z M1 15l22-6 M6 12V6h12",
    "copy": "M8 8h13v13H8z M4 16H2V2h14v2",
    "x": "M5 4l14 16 M19 4 5 20",
    "y": "M4 4l8 8 8-8 M12 12v8",
    "z": "M5 4h14L5 20h14",
    "history": "M3 10a9 9 0 1 1 1 7 M2 4v6h6 M12 7v6l4 2",
}


@lru_cache
def icon(key):
    if key in {"solve", "stop"}:
        stroke = fill = "#13855c" if key == "solve" else "#c4423b"
    elif key in {"material", "port", "subtract", "x", "faces", "boundary", "lumped", "sheet"}:
        stroke, fill = "#aa5524", "#ffe2c2"
    elif key in {
        "brick",
        "sphere",
        "cylinder",
        "unite",
        "intersect",
        "mesh",
        "y",
        "rectangle",
        "circle",
        "polygon",
        "extrude",
        "layer",
        "monitor",
    }:
        stroke, fill = "#067470", "#bcf0e6"
    else:
        stroke, fill = "#235b91", "#e2f0ff"
    data = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">
    <path d="{_SYMBOLS[key]}" fill="{fill}" stroke="{stroke}" stroke-width="1.6"
       stroke-linecap="round" stroke-linejoin="round"/></svg>"""
    renderer = QSvgRenderer(data.encode())
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    with QPainter(pixmap) as painter:
        renderer.render(painter)
    return QIcon(pixmap)


STYLE = """
QMainWindow, QDialog, QWidget#workspace { background: #eef3f8; color: #183047; }
QWidget { font-family: 'Segoe UI', 'Noto Sans', sans-serif; font-size: 13px; color: #20364a; }
QFrame#header { background:#133b60; }
QLabel#brand { color:white; font-size:16px; font-weight:700; padding:0 16px; }
QLabel#subtitle {color:#d7e8f6; padding:0 14px;}
QToolButton#file {color:white; padding:6px 16px; border:0;}
QToolButton#file:hover { background:#23567f; }
QToolButton#file::menu-indicator {image:none;}
QTabBar::tab { padding:6px 13px; background:#e8eef5; border-bottom:2px solid transparent; }
QTabBar::tab:selected { background:white; color:#075e8c; border-bottom:2px solid #087ca9; }
QTabBar::tab:hover {background:#f3faff;}
QTabBar::tab:disabled {color:#929eaa;}
QTabBar#ribbon::tab {color:#e9f4ff; background:transparent; padding:8px 14px;}
QTabBar#ribbon::tab:hover {background:#20537d;}
QTabBar#ribbon::tab:selected {color:#123c60; background:#f8fbfe; border-color:#f8fbfe;}
QTabWidget::pane {border:0; background:white;}
QToolBar {background:#f8fbfe; padding:3px; border:0; border-bottom:1px solid #c3d1de; spacing:1px;}
QToolBar::separator { background:#cdd9e4; width:1px; margin:6px 5px; }
QToolButton {border:1px solid transparent; border-radius:3px; padding:4px 6px;}
QToolButton:hover, QPushButton:hover {background:#e2effb; border-color:#b2cee7;}
QToolButton:pressed {background:#d2e6f8;}
QToolButton:checked {background:#fce9ce; border-color:#e38f34;}
QToolButton:disabled {color:#91a1ac;}
QFrame#panel, QTreeWidget, QTableWidget, QPlainTextEdit {background:white; border:0;}
QTableWidget, QTreeWidget {alternate-background-color:#f5f8fc; outline:0; selection-background-color:#d6eaf9; selection-color:#123d5b; }
QTreeWidget::item {height:25px;}
QTreeWidget::item:hover {background:#eef6fb;}
QTreeWidget::item:selected {background:#d6eaf9; color:#0f486e;}
QTreeWidget::item:disabled {color:#657486;}
QLabel#panelTitle {font-weight:600; padding:7px 10px; background:#edf3f9; color:#294b68; }
QLabel#editorTitle {font-size:16px; font-weight:600; color:#18537e; padding-bottom:3px;}
QLabel#sectionTitle {font-weight:600; color:#1a5580; padding:8px 0 4px 0; border-bottom:1px solid #d7e4ef;}
QFrame#graphicsBar {background:#edf3f9;}
QFrame#graphicsBar QToolButton {padding:3px;}
QScrollArea#properties {background:white; border:0;}
QScrollArea#properties QPushButton {min-width:0; padding:5px 8px;}
QScrollArea#properties QLineEdit, QScrollArea#properties QComboBox {padding:4px;}
QScrollArea#properties QToolButton {padding:6px 4px;}
QLabel#hint {color:#516b83;}
QLabel#error {color:#a2332d;}
QHeaderView::section {border:0; border-bottom:1px solid #d6e2ec; border-right:1px solid #e1e8ef; padding:5px; background:#f4f8fb; color:#465d72; }
QLineEdit, QComboBox, QSpinBox, QPushButton {border:1px solid #c4d2df; background:white; padding:5px; border-radius:3px;}
QPushButton {min-width:65px; padding:5px 9px;}
QPushButton:default, QPushButton#primary {background:#126392; color:white; border-color:#126392;}
QPushButton#primary:hover {background:#0a517b;}
QPushButton:disabled, QPushButton#primary:disabled {background:#f1f5fa; border-color:#e3eaf1; color:#94a5b4;}
QLineEdit:focus,QComboBox:focus,QSpinBox:focus {border:1px solid #1684ad;}
QTableWidget QLineEdit {padding:0; border-radius:0;}
QSplitter::handle {background:#ccd8e3;}
QSplitter::handle:hover {background:#6599b6;}
QPlainTextEdit#code {font-family: Consolas, monospace; font-size:14px; padding:8px; background:#f8fbff;}
QPlainTextEdit#log {padding:5px; color:#385265;}
QStatusBar {background:#e6edf6; border-top:1px solid #cad7e3;}
QStatusBar::item {border:0;}
QStatusBar QLabel {padding:3px 9px;}
QMenu {background:white; border:1px solid #c8d3de; padding:4px;}
QMenu::item {padding:6px 32px 6px 22px;}
QMenu::item:selected {background:#ddecfa;}
QMenu::item:disabled {color:#8695a3;}
"""

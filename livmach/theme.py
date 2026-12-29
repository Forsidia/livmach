"""Look of the desktop viewer: a dark Fusion palette and one Qt style sheet (no extra dependencies).

Structure (anatomy) is drawn in blue, function (physiology) in coral: the two panes of the side panel."""
import os
import tempfile

BG = "#14161b"          # window
PANEL = "#1a1d23"       # side panel
CARD = "#21252d"        # group cards
FIELD = "#2a2f39"       # inputs
BORDER = "#323845"
TEXT = "#e7e9ee"
MUTED = "#9aa3b5"
ANATOMY = "#5b9dff"
PHYSIOLOGY = "#ff7a6b"
VIEWPORT = ("#191c22", "#343b4a")      # 3D background, bottom and top

_SVG = {
    "chevron_down": '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 10 10">'
                    '<path d="M2 3.5 L5 6.5 L8 3.5" fill="none" stroke="{c}" stroke-width="1.6" '
                    'stroke-linecap="round" stroke-linejoin="round"/></svg>',
    "chevron_up": '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 10 10">'
                  '<path d="M2 6.5 L5 3.5 L8 6.5" fill="none" stroke="{c}" stroke-width="1.6" '
                  'stroke-linecap="round" stroke-linejoin="round"/></svg>',
    "check": '<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 12 12">'
             '<path d="M2.5 6.2 L5 8.6 L9.5 3.6" fill="none" stroke="#ffffff" stroke-width="1.8" '
             'stroke-linecap="round" stroke-linejoin="round"/></svg>',
    "branch_closed": '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 10 10">'
                     '<path d="M3.5 2 L6.5 5 L3.5 8" fill="none" stroke="{c}" stroke-width="1.6" '
                     'stroke-linecap="round" stroke-linejoin="round"/></svg>',
    "branch_open": '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 10 10">'
                   '<path d="M2 3.5 L5 6.5 L8 3.5" fill="none" stroke="{c}" stroke-width="1.6" '
                   'stroke-linecap="round" stroke-linejoin="round"/></svg>',
}


def _icons():
    """Small SVG icons the style sheet refers to (written once per session to a temp folder)."""
    d = os.path.join(tempfile.gettempdir(), f"livmach-ui-{os.getuid() if hasattr(os, 'getuid') else 0}")
    os.makedirs(d, exist_ok=True)
    out = {}
    for name, svg in _SVG.items():
        p = os.path.join(d, name + ".svg")
        txt = svg.format(c=MUTED)
        if not os.path.exists(p) or open(p).read() != txt:
            with open(p, "w") as f:
                f.write(txt)
        out[name] = p.replace("\\", "/")
    return out


def style_sheet():
    i = _icons()
    return f"""
QMainWindow, QDialog {{ background: {BG}; }}
QWidget {{ color: {TEXT}; }}
QToolTip {{ background: {CARD}; color: {TEXT}; border: 1px solid {BORDER}; padding: 5px 7px; border-radius: 6px; }}

/* side panel */
#SidePanel, #SidePanel QScrollArea, #SidePanel QScrollArea > QWidget > QWidget {{ background: {PANEL}; }}
#Brand {{ font-size: 15pt; font-weight: 600; letter-spacing: 0.5px; }}
#BrandSub {{ color: {MUTED}; font-size: 9pt; }}
#Hint {{ color: {MUTED}; font-size: 9pt; }}
#Readout {{ font-family: "DejaVu Sans Mono", "Menlo", "Consolas", monospace; font-size: 9pt; color: {TEXT};
            background: {FIELD}; border-radius: 6px; padding: 6px 8px; }}

/* Anatomy | Physiology switch */
#PaneSwitch {{ background: {FIELD}; border-radius: 9px; }}
#PaneSwitch QPushButton {{ background: transparent; border: none; border-radius: 7px; padding: 7px 10px;
                           color: {MUTED}; font-weight: 600; }}
#PaneSwitch QPushButton:hover {{ color: {TEXT}; }}
#PaneSwitch QPushButton#AnatomyBtn:checked {{ background: {ANATOMY}; color: #0d1320; }}
#PaneSwitch QPushButton#PhysiologyBtn:checked {{ background: {PHYSIOLOGY}; color: #22100d; }}

/* sub-sections of a pane */
QTabWidget::pane {{ border: none; }}
QTabBar {{ qproperty-drawBase: 0; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 6px 12px; margin-right: 4px; border: none;
                border-bottom: 2px solid transparent; font-weight: 600; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
#AnatomyTabs QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ANATOMY}; }}
#PhysiologyTabs QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {PHYSIOLOGY}; }}
QTabBar::tab:disabled {{ color: #5d6575; }}

/* cards */
QGroupBox {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px; margin-top: 14px;
             padding: 12px 10px 10px 10px; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 10px; top: 2px; padding: 0 2px;
                    color: {MUTED}; font-size: 9pt; text-transform: uppercase; letter-spacing: 1px; }}
QGroupBox QLabel {{ font-weight: normal; }}

/* buttons */
QPushButton, QToolButton {{ background: {FIELD}; border: 1px solid {BORDER}; border-radius: 7px; padding: 5px 12px; }}
QPushButton:hover, QToolButton:hover {{ background: #343a46; }}
QPushButton:pressed, QToolButton:pressed {{ background: #2a2f39; }}
QPushButton:disabled {{ color: #5d6575; }}
QPushButton:checked, QToolButton:checked {{ background: #2f3d57; border-color: {ANATOMY}; }}
QPushButton#Primary {{ background: {ANATOMY}; border: none; color: #0d1320; font-weight: 600; padding: 7px 12px; }}
QPushButton#Primary:hover {{ background: #78afff; }}
QPushButton#Primary:disabled {{ background: #3a4659; color: #8b96aa; }}
QPushButton#PrimaryPhys {{ background: {PHYSIOLOGY}; border: none; color: #22100d; font-weight: 600; padding: 7px 12px; }}
QPushButton#PrimaryPhys:hover {{ background: #ff978b; }}

/* inputs */
QComboBox, QAbstractSpinBox, QLineEdit {{ background: {FIELD}; border: 1px solid {BORDER}; border-radius: 6px;
                                          padding: 4px 8px; min-height: 20px; selection-background-color: {ANATOMY}; }}
QComboBox:hover, QAbstractSpinBox:hover, QLineEdit:hover {{ border-color: #46506a; }}
QComboBox:focus, QAbstractSpinBox:focus, QLineEdit:focus {{ border-color: {ANATOMY}; }}
QComboBox:disabled, QAbstractSpinBox:disabled {{ color: #5d6575; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{ image: url({i['chevron_down']}); width: 10px; height: 10px; }}
QComboBox QAbstractItemView {{ background: {CARD}; border: 1px solid {BORDER}; selection-background-color: #2f3d57;
                               outline: none; padding: 4px; }}
QAbstractSpinBox {{ padding-right: 20px; }}
QAbstractSpinBox[buttonSymbols="2"] {{ padding-right: 8px; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ subcontrol-origin: border; width: 18px; border: none;
                                                               background: transparent; }}
QAbstractSpinBox::up-button {{ subcontrol-position: top right; }}
QAbstractSpinBox::down-button {{ subcontrol-position: bottom right; }}
QAbstractSpinBox::up-arrow {{ image: url({i['chevron_up']}); width: 9px; height: 9px; }}
QAbstractSpinBox::down-arrow {{ image: url({i['chevron_down']}); width: 9px; height: 9px; }}

QCheckBox {{ spacing: 7px; }}
QCheckBox::indicator, QTreeView::indicator {{ width: 15px; height: 15px; border-radius: 4px; border: 1px solid #4a5366;
                                              background: {FIELD}; }}
QCheckBox::indicator:checked, QTreeView::indicator:checked {{ background: {ANATOMY}; border-color: {ANATOMY};
                                                              image: url({i['check']}); }}
QTreeView::indicator:indeterminate {{ background: #3a4a66; border-color: {ANATOMY}; }}
QCheckBox::indicator:disabled {{ background: #262a32; border-color: #353b47; }}
#PhysiologyPane QCheckBox::indicator:checked {{ background: {PHYSIOLOGY}; border-color: {PHYSIOLOGY}; }}

QSlider::groove:horizontal {{ height: 4px; background: {FIELD}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ANATOMY}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {TEXT}; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }}
QSlider::handle:horizontal:hover {{ background: #ffffff; }}
QSlider::sub-page:horizontal:disabled {{ background: #3a4252; }}
QSlider::handle:horizontal:disabled {{ background: #5d6575; }}
#PhysiologyPane QSlider::sub-page:horizontal {{ background: {PHYSIOLOGY}; }}
QSlider#OrganSlider::groove:horizontal {{ height: 3px; }}
QSlider#OrganSlider::sub-page:horizontal {{ background: #4a78c2; }}
QSlider#OrganSlider::handle:horizontal {{ width: 11px; height: 11px; margin: -4px 0; border-radius: 5px;
                                         background: #c9cfdb; }}

/* organ tree */
QTreeWidget {{ background: {CARD}; border: none; alternate-background-color: #242831; outline: none; }}
QTreeWidget::item {{ padding: 3px 0; border-radius: 4px; }}
QTreeWidget::item:hover {{ background: #2a2f39; }}
QTreeWidget::item:selected {{ background: #2f3d57; color: {TEXT}; }}
QTreeView::branch:has-children:closed {{ image: url({i['branch_closed']}); }}
QTreeView::branch:has-children:open {{ image: url({i['branch_open']}); }}
QHeaderView::section {{ background: {CARD}; color: {MUTED}; border: none; border-bottom: 1px solid {BORDER};
                        padding: 4px 6px; font-size: 9pt; }}

/* scroll bars */
QScrollBar:vertical {{ background: transparent; width: 9px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #3a4150; border-radius: 3px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: #4a5366; }}
QScrollBar:horizontal {{ background: transparent; height: 9px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: #3a4150; border-radius: 3px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}

/* viewport toolbar, console, status bar */
#ViewBar {{ background: {PANEL}; border-bottom: 1px solid {BORDER}; }}
#ViewBar QToolButton {{ background: transparent; border: 1px solid transparent; padding: 4px 10px; color: {MUTED}; }}
#ViewBar QToolButton:hover {{ background: {FIELD}; color: {TEXT}; }}
#ViewBar QToolButton:checked {{ background: #2f3d57; border-color: {ANATOMY}; color: {TEXT}; }}
#ViewBar QLabel {{ color: {MUTED}; }}
#ViewTitle {{ color: {TEXT}; font-weight: 600; }}
#ModeChip {{ border-radius: 9px; padding: 2px 9px; font-size: 9pt; font-weight: 600; }}
QPlainTextEdit {{ background: #111318; border: 1px solid {BORDER}; border-radius: 8px; padding: 4px;
                  font-family: "DejaVu Sans Mono", "Menlo", "Consolas", monospace; font-size: 9pt; color: #c3c9d6; }}
#ConsoleToggle {{ background: transparent; border: none; color: {MUTED}; text-align: left; padding: 4px 2px;
                  font-weight: 600; }}
#ConsoleToggle:hover {{ color: {TEXT}; }}
QStatusBar {{ background: {PANEL}; color: {MUTED}; border-top: 1px solid {BORDER}; }}
QStatusBar QLabel {{ color: {MUTED}; padding: 0 6px; }}
QSplitter::handle {{ background: {BORDER}; }}
"""


def apply(app):
    """Fusion style, a dark palette (for whatever the style sheet does not cover) and the style sheet."""
    from PySide6 import QtGui, QtWidgets
    app.setStyle(QtWidgets.QStyleFactory.create("Fusion"))
    p = QtGui.QPalette()
    C = QtGui.QColor
    for role, col in ((QtGui.QPalette.Window, BG), (QtGui.QPalette.WindowText, TEXT), (QtGui.QPalette.Base, FIELD),
                      (QtGui.QPalette.AlternateBase, CARD), (QtGui.QPalette.Text, TEXT),
                      (QtGui.QPalette.Button, FIELD), (QtGui.QPalette.ButtonText, TEXT),
                      (QtGui.QPalette.Highlight, ANATOMY), (QtGui.QPalette.HighlightedText, "#0d1320"),
                      (QtGui.QPalette.ToolTipBase, CARD), (QtGui.QPalette.ToolTipText, TEXT),
                      (QtGui.QPalette.PlaceholderText, MUTED), (QtGui.QPalette.Link, ANATOMY)):
        p.setColor(role, C(col))
    for role in (QtGui.QPalette.Text, QtGui.QPalette.ButtonText, QtGui.QPalette.WindowText):
        p.setColor(QtGui.QPalette.Disabled, role, C("#5d6575"))
    app.setPalette(p)
    f = app.font()                     # app font, not a style-sheet rule: widgets that set their own font keep it
    f.setPointSizeF(10)
    app.setFont(f)
    app.setStyleSheet(style_sheet())

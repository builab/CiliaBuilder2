"""Layout helpers for the main tool window; do not style other ChimeraX tools."""

from Qt.QtCore import QRectF, QSize, Qt
from Qt.QtGui import QPainter, QPalette, QPen
from Qt.QtWidgets import (QComboBox, QFrame, QHBoxLayout, QLabel, QScrollArea, QSizePolicy,
                          QStackedWidget, QTabBar, QTabWidget, QWidget)


class _WorkspacePages(QStackedWidget):
    def paintEvent(self, event):
        super().paintEvent(event)
        # Draw outside the page margins, independently of the active tab or scrollbar.
        color = self.palette().color(QPalette.WindowText)
        color.setAlpha(68)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(color, 1.0))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(.5, .5, -.5, -.5), 4, 4)
        painter.end()


def workspace(parent):
    host = QWidget(parent)
    layout = QHBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(6)
    rail = QTabBar(host)
    rail.setShape(QTabBar.RoundedWest)
    rail.setExpanding(False)
    rail.setDrawBase(False)
    rail.setAccessibleName("Sections")
    layout.addWidget(rail, 0, Qt.AlignVCenter)
    pages = _WorkspacePages(host)
    pages.setObjectName("cbWorkspace")
    pages.setContentsMargins(8, 8, 8, 8)
    layout.addWidget(pages, 1)
    rail.currentChanged.connect(pages.setCurrentIndex)
    return host, rail, pages


def section_tabs(parent):
    tabs = QTabWidget(parent)
    tabs.setObjectName("cbSectionTabs")
    tabs.tabBar().setDrawBase(False)
    tabs.setStyleSheet("QTabWidget#cbSectionTabs::pane { border: 0; }")
    return tabs


def scroll_page(page):
    scroll = QScrollArea()
    scroll.setFrameShape(QFrame.NoFrame)
    scroll.setWidgetResizable(True)
    page.layout().setContentsMargins(8, 8, 8, 8)
    scroll.setWidget(page)
    return scroll


class _FieldLabel(QLabel):
    def __init__(self, text, column, parent):
        super().__init__(text, parent)
        self.column = column
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)

    def sizeHint(self):
        hint = super().sizeHint()
        fm = self.fontMetrics()
        return QSize(max((fm.horizontalAdvance(t) for t in self.column), default=hint.width()), hint.height())

    def minimumSizeHint(self):
        return self.sizeHint()


class FieldColumn:
    """Align independent rows, including rows that must still hide as a unit."""
    def __init__(self):
        self.labels = []

    def add(self, layout, text, field):
        row = QWidget()
        line = QHBoxLayout(row)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(10)
        self.labels.append(text)
        label = _FieldLabel(text, self.labels, row)
        label.setBuddy(field)
        if isinstance(field, QComboBox):
            # Long model names should widen the popup, not force the whole page to scroll sideways.
            policy = field.sizePolicy()
            policy.setHorizontalPolicy(QSizePolicy.Ignored)
            field.setSizePolicy(policy)
            field.setMinimumWidth(80)
        line.addWidget(label)
        line.addWidget(field, 1)
        layout.addWidget(row)
        return row

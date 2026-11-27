"""ChimeraX GUI: runscript tests/verify_main_layout.py"""

import os
from pathlib import Path
import sys
import traceback

from Qt.QtCore import QPoint
from Qt.QtWidgets import QApplication, QStackedWidget, QTabBar, QTabWidget

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.tool import CiliaBuilder2Tool


def verify(session):
    tool = CiliaBuilder2Tool(session, "CiliaBuilder2")
    try:
        area = tool.tool_window.ui_area
        frame = area.findChild(QStackedWidget, "cbWorkspace")
        rail, = [bar for bar in area.findChildren(QTabBar) if bar.accessibleName() == "Sections"]
        assert [rail.tabText(i) for i in range(rail.count())] == ["Build", "Attach", "Save/Load"]
        build, attach = (frame.widget(i).findChild(QTabWidget) for i in (0, 1))

        def aligned(*controls):
            x = [w.mapTo(frame, QPoint(0, 0)).x() for w in controls]
            assert max(x)-min(x) <= 4, x  # Native checkbox/combo chrome can inset a few pixels.

        for width, height in ((600, 450), (784, 620)):
            tool.tool_window._dock_widget.resize(width, height)
            rail.setCurrentIndex(0)
            for i in range(build.count()):
                build.setCurrentIndex(i)
                QApplication.processEvents()
                assert frame.currentIndex() == 0
                assert rail.mapTo(area, QPoint(rail.width(), 0)).x() < frame.mapTo(area, QPoint(0, 0)).x()
                scroll = build.currentWidget()
                p = scroll.viewport().mapTo(frame, QPoint(0, 0))
                assert p.x() > 0 and p.x()+scroll.viewport().width() < frame.width()
                assert scroll.horizontalScrollBar().maximum() == 0, (width, i)
                if i == 0:
                    img = frame.grab().toImage()
                    scale = img.width() / frame.width()
                    for fraction in (.15, .5, .85):  # Above, beside and below the selected west tab.
                        y = int(img.height()*fraction)
                        edge, inside = (img.pixelColor(int(x*scale), y).lightness() for x in (.5, 4))
                        assert abs(edge-inside) >= 12, (width, fraction, edge, inside)
                    aligned(tool.length, tool.n_doublet, tool.radius, tool.random_enable, tool.continue_outer_star_model)
                    if width == 784 and os.environ.get("CB_LAYOUT_SNAPSHOT"):
                        area.grab().save(os.environ["CB_LAYOUT_SNAPSHOT"])
                elif i == 1:
                    aligned(tool.central_pair_length, tool.central_pair_mode, tool.central_pair_c1c2_distance)
                elif i == 2:
                    aligned(tool.membrane_length, tool.membrane_distortion, tool.membrane_tip_dome)
                    assert not tool.membrane_particle_lipids_pct.isVisible()
                else:
                    aligned(tool.ift_mode, tool.ift_train_star_model, tool.ift_train_repeat)
                    assert tool.ift_anterograde_angle.isVisible() and not tool.ift_retrograde_angle.isVisible()
            rail.setCurrentIndex(1)
            attach.setCurrentIndex(0)
            QApplication.processEvents()
            assert frame.currentIndex() == 1
            assert attach.currentWidget().horizontalScrollBar().maximum() == 0
            aligned(tool.sel_star_model, tool.sel_map_model, tool.attach_line_rotation, tool.attach_y_rotation)
            attach.setCurrentIndex(1)
            QApplication.processEvents()
            assert attach.currentWidget().horizontalScrollBar().maximum() == 0
            aligned(tool.marker_target_model, tool.marker_path_radius, tool.geometric_draw_model)
            rail.setCurrentIndex(2)
            QApplication.processEvents()
            assert frame.currentIndex() == 2 and tool.export_star_model.isVisible() and not tool.pixel_size.isVisible()
        print("PASS: sidebar/frame, page scrolling, form columns and conditional rows", file=sys.__stderr__)
    finally:
        tool.delete()


try:
    verify(session)
except Exception:
    traceback.print_exc(file=sys.__stderr__)
    raise

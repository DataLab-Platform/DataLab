# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
Custom curve and image stats tool unit test.

PlotPy's statistics tools (`plotpy.tools.XCurveStatsTool`,
`plotpy.tools.YCurveStatsTool`, and `plotpy.tools.ImageStatsTool`
are customized in `datalab.gui.docks` module).
"""

# pylint: disable=invalid-name  # Allows short reference names like x, y, ...
# guitest: show

from __future__ import annotations

import numpy as np
import plotpy
from guidata.qthelpers import exec_dialog, qt_app_context
from packaging.version import Version
from plotpy.constants import PlotType
from plotpy.items import DataInfoLabel, RangeInfoLabel, XRangeSelection
from plotpy.tests.unit.utils import drag_mouse
from plotpy.tools import CurveStatsTool, ImageStatsTool, YRangeCursorTool
from qtpy import QtWidgets as QW
from sigima.objects import ImageObj, SignalObj, create_signal
from sigima.tests.data import create_multigaussian_image, create_paracetamol_signal

from datalab.adapters_plotpy import create_adapter_from_object
from datalab.gui.docks import DataLabPlotWidget


def simulate_stats_tool(
    plot_type: PlotType,
    obj: SignalObj | ImageObj,
    x_path: np.ndarray,
    y_path: np.ndarray,
) -> None:
    """Simulate stats tool with a custom signal or image."""
    widget = DataLabPlotWidget(plot_type)
    plot = widget.get_plot()
    item = create_adapter_from_object(obj).make_item()
    plot.add_item(item)
    plot.set_active_item(item)
    item.unselect()
    if plot_type == PlotType.CURVE:
        classes = [CurveStatsTool, YRangeCursorTool]
    else:
        classes = [ImageStatsTool]
    for klass in classes:
        stattool = widget.get_manager().get_tool(klass)
        stattool.activate()
        if Version(plotpy.__version__) < Version("2.4"):
            qapp = QW.QApplication.instance()
            drag_mouse(widget, qapp, x_path, y_path)
        else:
            drag_mouse(widget, x_path, y_path)
    return widget


def test_stats_tool() -> None:
    """Test `XCurveStatsTool` with a custom signal."""
    sig = create_paracetamol_signal()
    ima = create_multigaussian_image()
    with qt_app_context():
        dlg = QW.QDialog()
        dlg.setWindowTitle("Stats Tool Test")
        dlg.resize(1200, 600)
        swidget = simulate_stats_tool(PlotType.CURVE, sig, [0.01, 0.02], [0.7, 0.9])
        iwidget = simulate_stats_tool(PlotType.IMAGE, ima, [0.2, 0.8], [0.9, 0.95])
        hlayout = QW.QHBoxLayout()
        hlayout.addWidget(swidget)
        hlayout.addWidget(iwidget)
        dlg.setLayout(hlayout)
    exec_dialog(dlg)


def test_stats_tool_cursor_distance() -> None:
    """Test the distance between the cursors of the signal statistics tool.

    The cursors are placed between two signals covering different X ranges: the
    "X-range" label shows the distance between the cursors, whereas the statistics
    label of the reference signal says that it has no sample in range, instead of
    showing NaN values and error symbols (issue #622).
    """
    x1, x2 = np.linspace(0.0, 5.0, 51), np.linspace(8.0, 15.0, 71)
    signals = [
        create_signal("Step 1", x1, (x1 >= 3.0).astype(float)),
        create_signal("Step 2", x2, (x2 >= 10.0).astype(float)),
    ]
    with qt_app_context(exec_loop=False):
        widget = DataLabPlotWidget(PlotType.CURVE)
        plot = widget.get_plot()
        for sig in signals:
            item = create_adapter_from_object(sig).make_item()
            plot.add_item(item)
            plot.set_active_item(item)
            item.unselect()
        widget.get_manager().get_tool(CurveStatsTool).activate()
        drag_mouse(widget, np.array([0.4, 0.6]), np.array([0.5, 0.5]))
        items = plot.get_items()
        xrange = [it for it in items if isinstance(it, XRangeSelection)][-1]
        labels = [it for it in items if isinstance(it, DataInfoLabel)]
        cursor_label = [lbl for lbl in labels if isinstance(lbl, RangeInfoLabel)][-1]
        stats_label = [lbl for lbl in labels if lbl is not cursor_label][-1]
        xrange.set_range(5.5, 7.5)
        lines = {}
        for label in (cursor_label, stats_label):
            label.update_text()
            lines[label] = label.get_plain_text().splitlines()[1:]
        assert lines[cursor_label] == ["5.5 < x < 7.5", "∆x=2"]
        assert lines[stats_label] == ["No sample in range"]


if __name__ == "__main__":
    test_stats_tool()
    test_stats_tool_cursor_distance()

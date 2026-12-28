# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
Docks
=====

The :mod:`datalab.gui.docks` module provides the dockable widgets for the
DataLab main window.

Plot widget
-----------

.. autoclass:: DataLabPlotWidget

Dockable plot widget
--------------------

.. autoclass:: DockablePlotWidget
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from guidata.configtools import get_icon
from guidata.qthelpers import create_action
from plotpy.constants import X_BOTTOM, PlotType
from plotpy.items import CurveItem
from plotpy.panels import XCrossSection, YCrossSection
from plotpy.plot import BasePlot, PlotManager, PlotOptions, SubplotWidget
from plotpy.tools import DisplayCoordsTool, DoAutoscaleTool, RectZoomTool, SelectTool
from qtpy import QtCore as QC
from qtpy import QtGui as QG
from qtpy import QtWidgets as QW
from qtpy.QtPrintSupport import QPrinter
from qtpy.QtWidgets import QApplication, QMainWindow
from qwt import QwtPlotRenderer
from sigima.objects import create_signal
from sigimax.widgets import plotdock as sgmx_plotdock

from datalab.config import APP_NAME, _
from datalab.gui.plothandler import apply_scale_settings, update_scale_settings
from datalab.objectmodel import get_uuid
from datalab.utils.qthelpers import block_signals

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sigima.objects import ImageObj, SignalObj


def profile_to_signal(plot: BasePlot, panel: XCrossSection | YCrossSection) -> None:
    """Send cross section curve to DataLab's signal list

    Args:
        panel: Cross section panel
    """
    win = None
    for win in QApplication.topLevelWidgets():
        if isinstance(win, QMainWindow):
            break
    if win is None or win.objectName() != APP_NAME:
        # pylint: disable=import-outside-toplevel
        # pylint: disable=cyclic-import
        from datalab.gui import main

        # Note : this is the only way to retrieve the DataLab main window instance
        # when the CrossSectionItem object is embedded into an image widget
        # parented to another main window.
        win = main.DLMainWindow.get_instance()
        assert win is not None  # Should never happen

    for item in panel.cs_plot.get_items():
        if not isinstance(item, CurveItem):
            continue
        x, y, _dx, _dy = item.get_data()
        if x is None or y is None or x.size == 0 or y.size == 0:
            continue
        signal = create_signal(item.param.label)
        if isinstance(panel, YCrossSection):
            signal.set_xydata(y, x)
            xaxis_name = "left"
            xunit = plot.get_axis_unit("bottom")
            if xunit:
                signal.title += " " + xunit
        else:
            signal.set_xydata(x, y)
            xaxis_name = "bottom"
            yunit = plot.get_axis_unit("left")
            if yunit:
                signal.title += " " + yunit
        signal.ylabel = plot.get_axis_title("right")
        signal.yunit = plot.get_axis_unit("right")
        signal.xlabel = plot.get_axis_title(xaxis_name)
        signal.xunit = plot.get_axis_unit(xaxis_name)
        win.signalpanel.add_object(signal)

    # Show DataLab main window on top, if not already visible
    win.show()
    win.raise_()


class DataLabPlot(BasePlot):
    """Plot whose export commands use the displayed multi-object view when active."""

    def __init__(self, parent: QW.QWidget, options: PlotOptions) -> None:
        super().__init__(parent=parent, options=options)
        self.export_stack: QW.QStackedWidget | None = None

    def _multi_view(self) -> MultiPlotView | None:
        """Return the active split view, if any."""
        if self.export_stack is not None:
            view = self.export_stack.currentWidget()
            if isinstance(view, MultiPlotView):
                return view
        return None

    def copy_to_clipboard(self) -> None:
        view = self._multi_view()
        if view is None:
            super().copy_to_clipboard()
        else:
            QW.QApplication.clipboard().setPixmap(view.grab_plots())

    def save_widget(self, fname: str) -> None:
        view = self._multi_view()
        if view is None:
            super().save_widget(fname)
        elif str(fname).lower().endswith(".png"):
            if not view.grab_plots().save(str(fname), "PNG"):
                raise OSError(f"Could not save plot to {fname}")
        elif str(fname).lower().endswith(".pdf"):
            printer = QPrinter()
            printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
            printer.setPageOrientation(QG.QPageLayout.Landscape)
            printer.setOutputFileName(str(fname))
            printer.setCreator("plotpy")
            view.print_(printer)
        else:
            super().save_widget(fname)

    def print_(self, printer: QG.QPaintDevice) -> None:
        view = self._multi_view()
        if view is None:
            super().print_(printer)
        else:
            view.print_(printer)


class DataLabPlotWidget(sgmx_plotdock.SigimaXPlotWidget):
    """DataLab PlotWidget

    Extends the SigimaX plot widget with the "Process signal" action, which
    sends a profile to the DataLab signal panel.

    Args:
        plot_type: Plot type
    """

    def create_plot(self) -> DataLabPlot:
        """Create a plot that exports the active multi-object view."""
        return DataLabPlot(self, self.options)

    def _customize_image_panels(self) -> None:
        """Add the "Process signal" action to the cross section panel toolbars"""
        mgr = self.manager
        plot = mgr.get_plot()
        for panel in (mgr.get_xcs_panel(), mgr.get_ycs_panel()):
            to_signal_action = create_action(
                panel,
                _("Process signal"),
                icon=get_icon("to_signal.svg"),
                triggered=lambda panel=panel: profile_to_signal(plot, panel),
            )
            tb = panel.toolbar
            tb.insertSeparator(tb.actions()[0])
            tb.insertAction(tb.actions()[0], to_signal_action)


class MultiPlotView(QW.QWidget):
    """Read-only grid of plots for displaying multiple selected objects."""

    def __init__(self, plot_type: PlotType, parent: QW.QWidget) -> None:
        super().__init__(parent)
        self.plot_type = plot_type
        self._content: QW.QWidget | None = None
        self._plots: list[BasePlot] = []
        self._plot_objects: list[Sequence[SignalObj | ImageObj]] = []
        self._pending_limits: dict[
            frozenset[str], tuple[tuple[float, float], tuple[float, float]]
        ] = {}
        self._layout = QW.QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self.scroll_area = QW.QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self._layout.addWidget(self.scroll_area)

    @property
    def plots(self) -> list[BasePlot]:
        """Return the plots currently displayed."""
        return self._plots

    def set_plots(
        self,
        placements: Sequence[tuple[int, int, str, BasePlot]],
        plot_objects: Sequence[Sequence[SignalObj | ImageObj]],
        sync_x_groups: Sequence[Sequence[str]] = (),
    ) -> None:
        """Replace the current grid with plots and optionally synchronize X axes.

        Args:
            placements: Row, column, plot ID and plot for each cell.
            plot_objects: Objects displayed in each plot.
            sync_x_groups: Plot IDs whose X axes should share the same scale.
        """
        previous_limits = {
            frozenset(get_uuid(obj) for obj in objects): (
                plot.get_axis_limits("bottom"),
                plot.get_axis_limits("left"),
            )
            for plot, objects in zip(self._plots, self._plot_objects)
        }
        previous_limits.update(self._pending_limits)
        self._pending_limits = previous_limits
        horizontal_position = self.scroll_area.horizontalScrollBar().value()
        vertical_position = self.scroll_area.verticalScrollBar().value()
        if self._content is not None:
            self._content.deleteLater()
        previous_subplot = self.scroll_area.takeWidget()
        if previous_subplot is not None:
            previous_subplot.deleteLater()

        # Own each manager's actions separately so they are deleted on refresh.
        content = QW.QWidget(self)
        manager = PlotManager(content)
        options = PlotOptions(
            type=self.plot_type,
            show_contrast=False,
            show_itemlist=False,
            show_xsection=False,
            show_ysection=False,
        )
        subplot = SubplotWidget(manager, options=options)
        plots = []
        for row, col, plot_id, plot in placements:
            subplot.add_plot(plot, row, col, plot_id)
            plots.append(plot)
        subplot.add_panels_to_manager()

        for plot_ids in sync_x_groups:
            if len(plot_ids) > 1:
                manager.synchronize_axis(X_BOTTOM, list(plot_ids))

        select_tool = manager.add_tool(SelectTool)
        manager.set_default_tool(select_tool)
        manager.add_tool(RectZoomTool)
        manager.add_tool(DoAutoscaleTool)
        manager.add_tool(DisplayCoordsTool)

        self.scroll_area.setWidget(subplot)
        self._content = content
        self._plots = plots
        self._plot_objects = list(plot_objects)
        objects_by_id = {
            placement[2]: objects
            for placement, objects in zip(placements, plot_objects)
        }

        def finish_update() -> None:
            if self.scroll_area.widget() is subplot:
                self._pending_limits = {}
                self.scroll_area.horizontalScrollBar().setValue(horizontal_position)
                self.scroll_area.verticalScrollBar().setValue(vertical_position)
                for plot, objects in zip(plots, plot_objects):
                    scales: dict[str, float | bool] = {}
                    for obj in objects:
                        update_scale_settings(obj, scales)
                    autoscale = any(obj.autoscale for obj in objects)
                    with block_signals(plot):
                        plot.do_autoscale(replot=False)
                        key = frozenset(get_uuid(obj) for obj in objects)
                        if not autoscale and key in previous_limits:
                            xlimits, ylimits = previous_limits[key]
                            plot.set_axis_limits("bottom", *xlimits)
                            plot.set_axis_limits("left", *ylimits)
                        apply_scale_settings(plot, autoscale, scales)
                        plot.replot()
                for plot_ids in sync_x_groups:
                    if len(plot_ids) < 2:
                        continue
                    group_plots = [manager.get_plot(plot_id) for plot_id in plot_ids]
                    group_objects = [
                        obj for plot_id in plot_ids for obj in objects_by_id[plot_id]
                    ]
                    xscale = (
                        "log" if any(obj.xscalelog for obj in group_objects) else "lin"
                    )
                    for plot in group_plots:
                        plot.set_axis_scale(X_BOTTOM, xscale, autoscale=False)
                    if any(obj.autoscale for obj in group_objects):
                        for plot in group_plots:
                            with block_signals(plot):
                                plot.do_autoscale(replot=False, axis_id=X_BOTTOM)
                    limits = [plot.get_axis_limits(X_BOTTOM) for plot in group_plots]
                    lower = min(min(bounds) for bounds in limits)
                    upper = max(max(bounds) for bounds in limits)
                    for plot in group_plots:
                        plot.set_axis_limits(X_BOTTOM, lower, upper)
                        plot.replot()

        QC.QTimer.singleShot(0, finish_update)

    def grab_plots(self) -> QG.QPixmap:
        """Capture the full grid, including plots outside the scroll viewport."""
        subplot = self.scroll_area.widget()
        assert subplot is not None
        pixmap = subplot.grab()
        if pixmap.isNull():
            raise RuntimeError("Could not capture plots")
        return pixmap

    def print_(self, device: QG.QPaintDevice) -> None:
        """Render every plot on the page in its displayed grid position."""
        subplot = self.scroll_area.widget()
        assert subplot is not None
        painter = QG.QPainter(device)
        if not painter.isActive():
            raise RuntimeError("Could not start plot printing")
        try:
            page = painter.viewport()
            scale = min(
                page.width() / subplot.width(), page.height() / subplot.height()
            )
            xoffset = (page.width() - subplot.width() * scale) / 2
            yoffset = (page.height() - subplot.height() * scale) / 2
            renderer = QwtPlotRenderer()
            for plot in self._plots:
                pos = plot.mapTo(subplot, QC.QPoint(0, 0))
                rect = QC.QRectF(
                    xoffset + pos.x() * scale,
                    yoffset + pos.y() * scale,
                    plot.width() * scale,
                    plot.height() * scale,
                )
                renderer.render(plot, painter, rect)
        finally:
            painter.end()


class DockablePlotWidget(sgmx_plotdock.DockablePlotWidget):
    """Docked plotting widget

    Args:
        parent: Parent widget
        plot_type: Plot type
    """

    PLOTWIDGET_CLASS = DataLabPlotWidget

    def __init__(self, parent: QW.QWidget, plot_type: PlotType) -> None:
        super().__init__(parent, plot_type)
        self.view_stack = QW.QStackedWidget(self)
        view_container = QW.QWidget(self)
        self.view_layout = QW.QVBoxLayout(view_container)
        self.view_layout.setContentsMargins(0, 0, 0, 0)
        self.view_layout.setSpacing(0)
        self.view_layout.addWidget(self.view_stack)
        self.layout().removeWidget(self.plotwidget)
        self.layout().addWidget(view_container, 1, 1)
        self.view_stack.addWidget(self.plotwidget)
        self.multi_plot_view = MultiPlotView(plot_type, self)
        self.view_stack.addWidget(self.multi_plot_view)
        self.view_stack.setCurrentWidget(self.plotwidget)
        plot = self.plotwidget.get_plot()
        assert isinstance(plot, DataLabPlot)
        plot.export_stack = self.view_stack

    def show_multi_plot_view(
        self,
        placements: Sequence[tuple[int, int, str, BasePlot]],
        plot_objects: Sequence[Sequence[SignalObj | ImageObj]],
        sync_x_groups: Sequence[Sequence[str]] = (),
    ) -> None:
        """Display multiple plots in the docked view."""
        self.multi_plot_view.set_plots(placements, plot_objects, sync_x_groups)
        self.view_stack.setCurrentWidget(self.multi_plot_view)

    def show_main_plot_view(self) -> None:
        """Restore the standard single-plot view."""
        self.view_stack.setCurrentWidget(self.plotwidget)
        self.toolbar.show()

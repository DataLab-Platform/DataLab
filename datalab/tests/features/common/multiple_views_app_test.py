# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""Tests for docked multi-signal and multi-image views."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from plotpy.builder import make
from plotpy.interfaces import IImageItemType
from plotpy.items import AnnotatedRectangle, AnnotatedXRange, CurveItem, LegendBoxItem
from plotpy.plot import BasePlot
from plotpy.tools import CopyToClipboardTool, PrintTool, SaveAsTool
from qtpy import QtCore as QC
from qtpy import QtGui as QG
from qtpy import QtWidgets as QW
from qtpy.QtPrintSupport import QPrinter
from qwt import QwtPlotRenderer
from sigima.objects import (
    RectangleAnnotation,
    annotation_to_dict,
    create_image,
    create_image_roi,
    create_signal,
    create_signal_roi,
)
from sigima.objects.base import ROI_KEY

from datalab.adapters_plotpy import create_adapter_from_object
from datalab.config import _
from datalab.gui.multiplot import SignalAxisGroupsDialog
from datalab.gui.panel import base as panelbase
from datalab.gui.panel.signal import SignalPanel
from datalab.objectmodel import get_uuid
from datalab.tests import datalab_test_app_context


@pytest.mark.parametrize("kind", ["signal", "image"])
def test_layout_bar_tracks_selection_and_view(monkeypatch, kind) -> None:
    """Layout buttons and the displayed plot follow the selection."""
    organized = []
    monkeypatch.setattr(
        SignalPanel, "organize_signal_axes", lambda self: organized.append(self)
    )
    with datalab_test_app_context(exec_loop=False) as win:
        win.set_current_panel(kind)
        if kind == "signal":
            panel = win.signalpanel
            x = np.linspace(0.0, 1.0, 20)
            objects = [create_signal(f"Signal {i}", x, x + i) for i in range(2)]
            bar = panel.signal_layout_bar
            default_button = panel.signal_layout_buttons["overlay"]
            split_buttons = [
                panel.signal_layout_buttons["vertical"],
                panel.signal_layout_buttons["horizontal"],
            ]
        else:
            panel = win.imagepanel
            objects = [create_image(f"Image {i}", np.ones((8, 8))) for i in range(2)]
            bar = panel.image_layout_bar
            default_button = panel.spatial_layout_button
            split_buttons = [panel.grid_layout_button]
        for obj in objects:
            panel.add_object(obj)

        assert bar.isHidden()
        panel.objview.select_objects([1, 2])
        QW.QApplication.processEvents()
        assert bar.isVisible()
        assert default_button.isChecked()

        for button in split_buttons:
            button.click()
            dock = panel.dockableplotwidget
            QW.QApplication.processEvents()
            assert button.isChecked()
            assert dock.toolbar.isVisible()
            assert dock.view_stack.currentWidget() is dock.multi_plot_view
            assert len(dock.multi_plot_view.plots) == 2
            assert not any(
                toolbar.isVisible()
                for toolbar in dock.multi_plot_view.findChildren(QW.QToolBar)
            )
        if kind == "signal":
            panel.organize_axes_button.click()
            assert organized == [panel]
        panel.objview.select_objects([1])
        assert bar.isHidden()
        assert dock.view_stack.currentWidget() is dock.plotwidget
        panel.objview.select_objects([1, 2])
        assert not bar.isHidden()
        assert dock.view_stack.currentWidget() is dock.multi_plot_view
        default_button.click()
        assert default_button.isChecked()
        assert dock.view_stack.currentWidget() is dock.plotwidget
        if kind == "image":
            panel.set_image_plot_layout("grid")
            assert panel.grid_layout_button.isChecked()

        win.toggle_auto_refresh(False)
        plots = dock.multi_plot_view.plots[:]
        if kind == "signal":
            objects[0].set_xydata(x, np.full_like(x, 5))
        else:
            objects[0].data = np.full((8, 8), 5)
        panel.refresh_plot("selected", update_items=True)
        panel.objview.select_objects([1])
        assert bar.isHidden()
        panel.objview.select_objects([1, 2])
        assert not bar.isHidden()
        assert dock.multi_plot_view.plots == plots

        def displayed_value():
            plot = next(
                plot
                for plot in dock.multi_plot_view.plots
                if plot.get_title() == objects[0].title
            )
            if kind == "signal":
                item = next(
                    item for item in plot.get_items() if isinstance(item, CurveItem)
                )
                return item.get_data()[1][0]
            item = next(
                item for item in plot.get_items() if IImageItemType in item.types()
            )
            return item.data[0, 0]

        default_button.click()
        split_buttons[0].click()
        assert displayed_value() == 5
        if kind == "signal":
            objects[0].set_xydata(x, np.full_like(x, 9))
        else:
            objects[0].data = np.full((8, 8), 9)
        win.toggle_auto_refresh(True)
        assert displayed_value() == 9


@pytest.mark.parametrize("kind", ["signal", "image"])
def test_multiple_views_use_object_scales(kind):
    """Split views respect fixed scales and retain unbounded manual axes."""
    with datalab_test_app_context(exec_loop=False) as win:
        win.set_current_panel(kind)
        panel = win.signalpanel if kind == "signal" else win.imagepanel
        x = np.arange(1.0, 11.0)
        objects = [
            create_signal(f"Signal {i}", x, x)
            if kind == "signal"
            else create_image(f"Image {i}", np.ones((10, 10)))
            for i in range(2)
        ]
        for obj in objects:
            obj.autoscale = False
            obj.xscalemin, obj.xscalemax = 2.0, 8.0
            obj.xscalelog = True
            panel.add_object(obj)
        panel.objview.select_objects([1, 2])
        if kind == "signal":
            panel.set_signal_plot_layout("vertical")
        else:
            panel.set_image_plot_layout("grid")
        QW.QApplication.processEvents()
        view = panel.dockableplotwidget.multi_plot_view
        assert all(
            np.allclose(plot.get_axis_limits("bottom"), (2, 8))
            and plot.get_axis_scale("bottom") == "log"
            for plot in view.plots
        )
        panel.refresh_plot("selected")
        QW.QApplication.processEvents()
        assert all(
            np.allclose(plot.get_axis_limits("bottom"), (2, 8)) for plot in view.plots
        )
        for obj in objects:
            obj.xscalemin = obj.xscalemax = None
        for plot in view.plots:
            plot.set_axis_limits("bottom", 3, 6)
            plot.replot()
        panel.refresh_plot("selected")
        panel.refresh_plot("selected")
        QW.QApplication.processEvents()
        assert all(
            np.allclose(plot.get_axis_limits("bottom"), (3, 6)) for plot in view.plots
        )
        for obj in objects:
            obj.autoscale = True
            obj.xscalelog = False
        panel.refresh_plot("selected")
        QW.QApplication.processEvents()
        assert all(
            plot.get_axis_limits("bottom")[0] <= 1
            and plot.get_axis_limits("bottom")[1] >= 9
            for plot in view.plots
        )


def test_synchronized_signal_scales_combine_fixed_bounds():
    """Synchronized X axes combine the bounds of their signals."""
    with datalab_test_app_context(exec_loop=False) as win:
        panel = win.signalpanel
        x = np.arange(1.0, 21.0)
        signals = [create_signal(f"Signal {i}", x, x) for i in range(2)]
        for signal, bounds in zip(signals, [(2, 8), (4, 12)]):
            signal.autoscale = False
            signal.xunit = "s"
            signal.xscalemin, signal.xscalemax = bounds
            panel.add_object(signal)
        signals[0].xscalelog = True
        panel.objview.select_objects([1, 2])
        panel.set_signal_plot_layout("vertical")
        QW.QApplication.processEvents()
        view = panel.dockableplotwidget.multi_plot_view
        assert all(
            np.allclose(plot.get_axis_limits("bottom"), (2, 12))
            and plot.get_axis_scale("bottom") == "log"
            for plot in view.plots
        )
        view.plots[0].set_axis_limits("bottom", 3, 6)
        view.plots[0].replot()
        view.plots[0].SIG_PLOT_AXIS_CHANGED.emit(view.plots[0])
        assert np.allclose(view.plots[1].get_axis_limits("bottom"), (3, 6))
        panel.signal_axis_groups = {get_uuid(signal): 0 for signal in signals}
        panel.refresh_plot("selected")
        QW.QApplication.processEvents()
        assert len(view.plots) == 1
        assert np.allclose(view.plots[0].get_axis_limits("bottom"), (2, 12))
        panel.signal_axis_groups = {
            get_uuid(signal): index for index, signal in enumerate(signals)
        }
        signals[0].autoscale = True
        panel.refresh_plot("selected")
        QW.QApplication.processEvents()
        assert all(plot.get_axis_limits("bottom")[1] >= 20 for plot in view.plots)


@pytest.mark.parametrize("layout", ["vertical", "grid"])
def test_multiple_views_show_only_each_objects_annotations(layout: str) -> None:
    """Split plots display their objects' annotations without duplicating ROIs."""
    with datalab_test_app_context(exec_loop=False) as win:
        if layout == "grid":
            panel = win.imagepanel
            objects = [create_image(f"Image {i}", np.ones((20, 20))) for i in range(2)]
        else:
            panel = win.signalpanel
            x = np.arange(20.0)
            objects = [create_signal(f"Signal {i}", x, x + i) for i in range(2)]
        for index, obj in enumerate(objects):
            obj.set_annotations(
                [
                    annotation_to_dict(
                        RectangleAnnotation(
                            x=2, y=2, width=3, height=3, title=f"Annotation {index}"
                        )
                    )
                ]
            )
            if index == 0:
                obj.roi = (
                    create_image_roi("rectangle", [1, 1, 3, 3])
                    if layout == "grid"
                    else create_signal_roi([1, 3])
                )
            panel.add_object(obj)
        panel.objview.select_objects([1, 2])
        if layout == "grid":
            panel.set_image_plot_layout("grid")
        else:
            panel.set_signal_plot_layout(layout)

        plots = panel.dockableplotwidget.multi_plot_view.plots
        titles = []
        for plot in plots:
            annotations = [
                item
                for item in plot.get_items()
                if isinstance(item, AnnotatedRectangle)
                and str(item.title().text()).startswith("Annotation")
            ]
            assert len(annotations) == 1
            assert annotations[0].is_readonly()
            title = str(annotations[0].title().text())
            expected_obj = objects[int(title[-1])]
            assert plot.get_title() == win.render_object_title(expected_obj.title)
            roi_type = AnnotatedRectangle if layout == "grid" else AnnotatedXRange
            roi_count = sum(isinstance(item, roi_type) for item in plot.get_items()) - (
                1 if layout == "grid" else 0
            )
            assert roi_count == (1 if expected_obj is objects[0] else 0)
            titles.append(title)
        assert sorted(titles) == ["Annotation 0", "Annotation 1"]


@pytest.mark.parametrize("layout", ["overlay", "vertical", "horizontal"])
def test_separate_signal_views_keep_roi_and_annotations(layout: str) -> None:
    """Separate signal views display each signal's ROI and annotations."""
    with datalab_test_app_context(exec_loop=False) as win:
        panel = win.signalpanel
        x = np.arange(20.0)
        for index in range(2):
            obj = create_signal(f"Signal {index}", x, x + index)
            obj.roi = create_signal_roi([2, 5])
            obj.set_annotations(
                [annotation_to_dict(RectangleAnnotation(x=1, y=1, width=2, height=2))]
            )
            panel.add_object(obj)
        panel.objview.select_objects([1, 2])
        dialog = panel.create_signals_layout_dialog(layout)
        assert dialog is not None
        plots = dialog.get_plots()
        assert len(plots) == (1 if layout == "overlay" else 2)
        for plot in plots:
            for item_type in (CurveItem, AnnotatedXRange, AnnotatedRectangle):
                items = [
                    item for item in plot.get_items() if isinstance(item, item_type)
                ]
                assert len(items) == (2 if layout == "overlay" else 1)
                assert all(item.is_readonly() for item in items)
        dialog.close()


@pytest.mark.parametrize("kind", ["signal", "image"])
def test_new_annotations_are_added_to_selected_objects_only(kind: str) -> None:
    """Only newly created annotations propagate to the original selection."""
    with datalab_test_app_context(exec_loop=False) as win:
        if kind == "signal":
            panel = win.signalpanel
            x = np.arange(20.0)
            objects = [create_signal(f"Signal {i}", x, x + i) for i in range(3)]
        else:
            panel = win.imagepanel
            objects = [create_image(f"Image {i}", np.ones((20, 20))) for i in range(3)]
        for index, obj in enumerate(objects):
            obj.set_annotations(
                [
                    annotation_to_dict(
                        RectangleAnnotation(
                            x=2, y=2, width=3, height=3, title=f"Existing {index}"
                        )
                    )
                ]
            )
            panel.add_object(obj)
        originals = [copy.deepcopy(obj.get_annotations()) for obj in objects]
        panel.objview.select_objects([1, 2])
        if kind == "signal":
            panel.set_signal_plot_layout("vertical")
        else:
            panel.set_image_plot_layout("grid")
        selected = panel.objview.get_sel_objects(include_groups=True)
        reference = selected[-1]
        other = selected[0]
        dialog = panel.open_separate_view(edit_annotations=True)
        assert dialog is not None
        assert any(
            label.text()
            == _("Reference: %s") % win.render_object_title(reference.title)
            for label in dialog.findChildren(QW.QLabel)
        )
        annotations = [
            item
            for item in dialog.get_plot().get_items()
            if isinstance(item, AnnotatedRectangle)
        ]
        assert len(annotations) == 2
        other_item = next(
            item for item in annotations if str(item.title().text()) == "Existing 0"
        )
        assert other_item.is_readonly()
        reference_item = next(item for item in annotations if item is not other_item)
        reference_item.shape.move_shape([0, 0], [1, 1])
        dialog.get_plot().add_item(
            make.annotated_rectangle(7, 7, 9, 9, title="New annotation")
        )
        panel.objview.select_objects([3])
        dialog.done(QW.QDialog.DialogCode.Accepted)

        assert len(reference.get_annotations()) == 2
        assert len(other.get_annotations()) == 2
        assert reference.get_annotations()[0] != originals[objects.index(reference)][0]
        assert other.get_annotations()[0] == originals[objects.index(other)][0]
        assert objects[2].get_annotations() == originals[2]
        assert reference.get_graphical_annotations()[-1].title == "New annotation"
        assert other.get_graphical_annotations()[-1].title == "New annotation"

        panel.objview.select_objects([1, 2])
        before = [copy.deepcopy(obj.get_annotations()) for obj in objects]
        dialog = panel.open_separate_view(edit_annotations=True)
        assert dialog is not None
        dialog.get_plot().add_item(make.annotated_rectangle(10, 10, 12, 12))
        dialog.done(QW.QDialog.DialogCode.Rejected)
        assert [obj.get_annotations() for obj in objects] == before

        panel.objview.select_objects([2])
        dialog = panel.open_separate_view(edit_annotations=True)
        assert dialog is not None
        item = next(
            item
            for item in dialog.get_plot().get_items()
            if isinstance(item, AnnotatedRectangle)
            and str(item.title().text()) == "New annotation"
        )
        dialog.get_plot().del_item(item)
        dialog.done(QW.QDialog.DialogCode.Accepted)
        assert len(reference.get_annotations()) == 1
        assert other.get_annotations() == before[0]


def test_removing_an_object_closes_its_multi_annotation_editor() -> None:
    """A dialog must not save annotations to an object removed while it is open."""
    with datalab_test_app_context(exec_loop=False) as win:
        panel = win.signalpanel
        x = np.arange(20.0)
        objects = [create_signal(f"Signal {i}", x, x + i) for i in range(2)]
        for obj in objects:
            panel.add_object(obj)
        panel.objview.select_objects([1, 2])
        dialog = panel.open_separate_view(edit_annotations=True)
        assert dialog is not None
        dialog.get_plot().add_item(make.annotated_rectangle(1, 1, 3, 3))
        panel.objview.select_objects([1])
        panel.remove_object(force=True)
        assert dialog.result() == QW.QDialog.DialogCode.Rejected
        assert not dialog.isVisible()
        assert not objects[1].get_annotations()


def test_canceling_plot_creation_does_not_open_annotation_editor(monkeypatch) -> None:
    """Canceling plot creation must not allow edits to partially displayed objects."""

    class CanceledProgress:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def setValue(self, _value):
            pass

        def wasCanceled(self):
            return True

    with datalab_test_app_context(exec_loop=False) as win:
        panel = win.signalpanel
        x = np.arange(20.0)
        objects = [create_signal(f"Signal {i}", x, x + i) for i in range(2)]
        for obj in objects:
            panel.add_object(obj)
        panel.objview.select_objects([1, 2])
        monkeypatch.setattr(
            panelbase, "create_progress_bar", lambda *args, **kwargs: CanceledProgress()
        )
        assert panel.open_separate_view(edit_annotations=True) is None
        assert all(not obj.get_annotations() for obj in objects)


def test_grouped_signal_plot_shows_annotations_of_all_group_members() -> None:
    """Signals sharing an axis keep their annotations and show a legend."""
    with datalab_test_app_context(exec_loop=False) as win:
        panel = win.signalpanel
        x = np.arange(20.0)
        objects = [create_signal(f"Signal {i}", x, x + i) for i in range(3)]
        for index, obj in enumerate(objects):
            obj.set_annotations(
                [
                    annotation_to_dict(
                        RectangleAnnotation(
                            x=2, y=2, width=3, height=3, title=f"Annotation {index}"
                        )
                    )
                ]
            )
            panel.add_object(obj)
        panel.objview.select_objects([1, 2, 3])
        panel.signal_axis_groups = {
            get_uuid(obj): 0 if index < 2 else 1 for index, obj in enumerate(objects)
        }
        panel.set_signal_plot_layout("vertical")
        plots = panel.dockableplotwidget.multi_plot_view.plots
        assert len(plots) == 2
        plot = next(
            plot
            for plot in plots
            if sum(isinstance(item, CurveItem) for item in plot.get_items()) == 2
        )
        assert any(isinstance(item, LegendBoxItem) for item in plot.get_items())
        items = [
            item for item in plot.get_items() if isinstance(item, AnnotatedRectangle)
        ]
        assert sorted(str(item.title().text()) for item in items) == [
            "Annotation 0",
            "Annotation 1",
        ]
        assert all(item.is_readonly() for item in items)


@pytest.mark.parametrize("kind", ["signal", "image"])
def test_roi_edits_remain_local_to_selected_objects(monkeypatch, kind) -> None:
    """Editing an object's ROI must not change another object's cached ROI."""
    starts = iter((2, 7, 12, 16))

    def add_roi(dialog):
        start = next(starts)
        if kind == "signal":
            roi = create_signal_roi([start, start + 2])
        else:
            roi = create_image_roi("rectangle", [start, start, 2, 2])
        item = next(
            create_adapter_from_object(roi).iterate_roi_items(
                dialog.obj, "%.3f", True, True
            )
        )
        dialog.get_plot().add_item(item)
        dialog.accept()
        return True

    monkeypatch.setattr(panelbase, "exec_dialog", add_roi)
    with datalab_test_app_context(exec_loop=False) as win:
        if kind == "signal":
            panel = win.signalpanel
            x = np.arange(20.0)
            objects = [create_signal(f"Signal {i}", x, x + i) for i in range(3)]
        else:
            panel = win.imagepanel
            objects = [create_image(f"Image {i}", np.ones((20, 20))) for i in range(3)]
        for obj in objects:
            panel.add_object(obj)

        panel.objview.select_objects([1])
        panel.processor.edit_roi_graphically()
        assert objects[0].roi is not None
        assert objects[1].roi is None and objects[2].roi is None
        if kind == "signal":
            panel.objview.select_objects([1, 2, 3])
            panel.set_signal_plot_layout("vertical")
            for plot in panel.dockableplotwidget.multi_plot_view.plots:
                curve = next(
                    item for item in plot.get_items() if isinstance(item, CurveItem)
                )
                index = int(curve.get_data()[1][0])
                assert sum(
                    isinstance(item, AnnotatedXRange) for item in plot.get_items()
                ) == (1 if index == 0 else 0)

        panel.objview.select_objects([1, 2])
        if kind == "image":
            panel.set_image_plot_layout("grid")
        panel.processor.edit_roi_graphically()
        assert objects[0].roi is not None and objects[1].roi is not None
        before = copy.deepcopy(objects[1].roi.to_dict())
        assert objects[0].roi is not objects[1].roi
        roi_type = AnnotatedXRange if kind == "signal" else AnnotatedRectangle
        plots = panel.dockableplotwidget.multi_plot_view.plots
        assert len(plots) == 2
        for plot in plots:
            roi_items = [
                item for item in plot.get_items() if isinstance(item, roi_type)
            ]
            assert roi_items and all(item.is_readonly() for item in roi_items)

        panel.objview.select_objects([1])
        panel.processor.edit_roi_graphically()
        np.testing.assert_equal(objects[1].roi.to_dict(), before)
        assert objects[2].roi is None
        assert len(objects[0].roi) == len(objects[1].roi) + 1

        # A session may already contain ROIs shared before the fix.
        objects[1].roi = objects[0].roi
        before = copy.deepcopy(objects[1].roi.to_dict())
        panel.processor.edit_roi_graphically()
        np.testing.assert_equal(objects[1].roi.to_dict(), before)

        objects[1].roi = objects[0].roi
        before = copy.deepcopy(objects[1].roi.to_dict())
        panel.processor.delete_single_roi(0)
        np.testing.assert_equal(objects[1].roi.to_dict(), before)
        np.testing.assert_equal(objects[0].metadata[ROI_KEY], objects[0].roi.to_dict())
        assert len(objects[0].roi) == len(objects[1].roi) - 1


@pytest.mark.parametrize("layout", ["overlay", "vertical"])
def test_signal_roi_editor_displays_selected_signals(monkeypatch, layout) -> None:
    """The ROI editor overlays only selected signals, independently of the layout."""
    captured = []

    def inspect_dialog(dialog):
        plot = dialog.get_plot()
        curves = [item for item in plot.get_items() if isinstance(item, CurveItem)]
        captured.append(
            (
                [item.get_data()[1].copy() for item in curves],
                [item.is_readonly() for item in curves],
                plot.get_axis_limits("left"),
                dialog.obj,
            )
        )
        dialog.close()
        return False

    monkeypatch.setattr(panelbase, "exec_dialog", inspect_dialog)
    with datalab_test_app_context(exec_loop=False) as win:
        panel = win.signalpanel
        x = np.arange(20.0)
        objects = [
            create_signal(f"Signal {index}", x, x + 100 * index) for index in range(3)
        ]
        for obj in objects:
            panel.add_object(obj)
        panel.objview.select_objects([1, 2])
        panel.set_signal_plot_layout(layout)
        reference = panel.objview.get_sel_objects(include_groups=True)[-1]
        assert panel.get_roi_editor_output("apply") is None

        data, readonly, limits, obj = captured.pop()
        assert len(data) == 2
        assert all(
            any(np.array_equal(y, selected.y) for y in data) for selected in objects[:2]
        )
        assert all(readonly)
        assert limits[0] <= 0 and limits[1] >= 119
        assert obj is reference

        panel.objview.select_objects([1])
        assert panel.get_roi_editor_output("apply") is None
        data, _, _, obj = captured.pop()
        assert len(data) == 1
        np.testing.assert_array_equal(data[0], objects[0].y)
        assert obj is objects[0]


@pytest.mark.parametrize("layout", ["vertical", "horizontal"])
def test_many_signal_plots_remain_accessible_without_window_growth(layout) -> None:
    """Adding selected plots keeps the window size and allows reaching the last plot."""
    with datalab_test_app_context(size=(1000, 700), exec_loop=False) as win:
        panel = win.signalpanel
        win.set_current_panel("signal")
        x = np.linspace(0.0, 1.0, 20)
        for index in range(13):
            panel.add_object(create_signal(f"Signal {index}", x, x + index))
        panel.objview.select_objects([1, 2])
        panel.set_signal_plot_layout(layout)
        QW.QApplication.processEvents()
        original_size = win.size()

        for count in (3, 12):
            panel.objview.select_objects(list(range(1, count + 1)))
            QW.QApplication.processEvents()

        assert win.size() == original_size
        view = panel.dockableplotwidget.multi_plot_view
        assert len(view.plots) == 12
        scroll = view.scroll_area
        scrollbar = (
            scroll.verticalScrollBar()
            if layout == "vertical"
            else scroll.horizontalScrollBar()
        )
        assert scrollbar.maximum() > 0
        scrollbar.setValue(scrollbar.maximum())
        QW.QApplication.processEvents()
        last_plot = view.plots[-1]
        center = last_plot.mapTo(scroll.viewport(), last_plot.rect().center())
        assert scroll.viewport().rect().contains(center)
        position = scrollbar.value()
        panel.objview.select_objects(list(range(1, 14)))
        QW.QApplication.processEvents()
        assert scrollbar.value() == position
        assert win.size() == original_size


@pytest.mark.parametrize("layout", ["vertical", "horizontal", "grid"])
def test_export_uses_full_multiple_view(monkeypatch, tmp_path, layout) -> None:
    """Save, copy and print every selected plot, including off-screen plots."""
    with datalab_test_app_context(size=(1000, 700), exec_loop=False) as win:
        if layout == "grid":
            panel = win.imagepanel
            win.set_current_panel("image")
            data = np.arange(64.0).reshape(8, 8)
            objects = [create_image(f"Image {i}", data + i) for i in range(17)]
            count = 16
        else:
            panel = win.signalpanel
            x = np.arange(20.0)
            objects = [create_signal(f"Signal {i}", x, x + i) for i in range(8)]
            count = 7
        for obj in objects:
            panel.add_object(obj)
        panel.objview.select_objects(list(range(1, count + 1)))
        if layout == "grid":
            panel.set_image_plot_layout("grid")
        else:
            panel.signal_axis_groups = {
                get_uuid(obj): max(0, i - 1) for i, obj in enumerate(objects)
            }
            panel.set_signal_plot_layout(layout)
        QW.QApplication.processEvents()
        dock = panel.dockableplotwidget
        view = dock.multi_plot_view
        subplot = view.scroll_area.widget()
        assert len(view.plots) == (16 if layout == "grid" else 6)
        labels = {
            item.param.label
            for plot in view.plots
            for item in plot.get_items()
            if (
                IImageItemType in item.types()
                if layout == "grid"
                else isinstance(item, CurveItem)
            )
        }
        assert labels == {obj.title for obj in objects[:count]}
        assert (
            subplot.width() > view.scroll_area.viewport().width()
            if layout == "horizontal"
            else subplot.height() > view.scroll_area.viewport().height()
        )
        png_path = tmp_path / "plots.png"
        filename = [png_path]
        filters = []

        def save_dialog(_parent, _title, _name, formats):
            filters.append(formats)
            return str(filename[0]), ""

        monkeypatch.setattr(QW.QFileDialog, "getSaveFileName", save_dialog)
        manager = dock.plotwidget.get_manager()
        manager.get_tool(SaveAsTool).action.trigger()
        if layout == "grid":
            assert "*.png" in filters[0] and "*.pdf" not in filters[0]
        image = QG.QImage(str(png_path))
        assert not image.isNull()
        assert image.size() == subplot.grab().size()
        ratio = image.width() / subplot.width()
        for plot in view.plots:
            pos = plot.mapTo(subplot, QC.QPoint(0, 0))
            colors = {
                image.pixelColor(
                    int((pos.x() + x) * ratio), int((pos.y() + y) * ratio)
                ).rgba()
                for x in range(0, plot.width(), 8)
                for y in range(0, plot.height(), 8)
            }
            assert len(colors) > 4

        class Clipboard:
            pixmap = None

            def setPixmap(self, pixmap):
                self.pixmap = pixmap

        clipboard = Clipboard()
        monkeypatch.setattr(QW.QApplication, "clipboard", lambda: clipboard)
        manager.get_tool(CopyToClipboardTool).action.trigger()
        assert clipboard.pixmap is not None
        assert clipboard.pixmap.size() == image.size()
        assert clipboard.pixmap.toImage() == image

        rendered = []
        render = QwtPlotRenderer.render

        def capture_render(renderer, plot, painter, rect):
            rendered.append((plot, QC.QRectF(rect)))
            return render(renderer, plot, painter, rect)

        monkeypatch.setattr(QwtPlotRenderer, "render", capture_render)
        if layout != "grid":
            filename[0] = tmp_path / "plots.pdf"
            manager.get_tool(SaveAsTool).action.trigger()
            assert filename[0].exists() and filename[0].stat().st_size > 1000
            assert [plot for plot, _rect in rendered] == view.plots
            rendered.clear()

        pdf_path = tmp_path / "print.pdf"
        printer = QPrinter()
        printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
        printer.setOutputFileName(str(pdf_path))
        monkeypatch.setattr("plotpy.tools.misc.QPrinter", lambda: printer)

        class PrintDialog:
            def __init__(self, _printer, _parent):
                pass

            def exec(self):
                return QW.QDialog.DialogCode.Accepted

        monkeypatch.setattr("plotpy.tools.misc.QPrintDialog", PrintDialog)
        manager.get_tool(PrintTool).action.trigger()
        assert pdf_path.exists() and pdf_path.stat().st_size > 1000
        assert [plot for plot, _rect in rendered] == view.plots
        assert len({rect.y() for _plot, rect in rendered}) == (
            1 if layout == "horizontal" else 4 if layout == "grid" else 6
        )
        if layout == "grid":
            assert len({rect.x() for _plot, rect in rendered}) == 4


@pytest.mark.parametrize("kind", ["signal", "image"])
def test_export_keeps_original_single_plot(monkeypatch, tmp_path, kind) -> None:
    """Returning to one object retains the standard plot export."""
    with datalab_test_app_context(exec_loop=False) as win:
        if kind == "signal":
            panel = win.signalpanel
            x = np.arange(20.0)
            objects = [create_signal(f"Signal {i}", x, x + i) for i in range(2)]
        else:
            panel = win.imagepanel
            win.set_current_panel("image")
            objects = [
                create_image(f"Image {i}", np.arange(64.0).reshape(8, 8))
                for i in range(2)
            ]
        for obj in objects:
            panel.add_object(obj)
        panel.objview.select_objects([1, 2])
        if kind == "signal":
            panel.set_signal_plot_layout("vertical")
        else:
            panel.set_image_plot_layout("grid")
        panel.objview.select_objects([1])
        QW.QApplication.processEvents()
        dock = panel.dockableplotwidget
        assert dock.view_stack.currentWidget() is dock.plotwidget
        png_path = tmp_path / "single.png"
        monkeypatch.setattr(
            QW.QFileDialog, "getSaveFileName", lambda *args: (str(png_path), "")
        )
        dock.plotwidget.get_manager().get_tool(SaveAsTool).action.trigger()
        image = QG.QImage(str(png_path))
        assert not image.isNull()
        assert image.size() == dock.get_plot().grab().size()
        original_calls = []
        monkeypatch.setattr(
            BasePlot, "copy_to_clipboard", lambda plot: original_calls.append(plot)
        )
        monkeypatch.setattr(
            BasePlot, "print_", lambda plot, _printer: original_calls.append(plot)
        )

        class PrintDialog:
            def __init__(self, _printer, _parent):
                pass

            def exec(self):
                return QW.QDialog.DialogCode.Accepted

        monkeypatch.setattr("plotpy.tools.misc.QPrintDialog", PrintDialog)
        manager = dock.plotwidget.get_manager()
        manager.get_tool(CopyToClipboardTool).action.trigger()
        manager.get_tool(PrintTool).action.trigger()
        assert original_calls == [dock.get_plot(), dock.get_plot()]


def test_signal_export_reports_png_save_failure(monkeypatch, tmp_path) -> None:
    """A failed PNG write must not be reported as a successful export."""
    with datalab_test_app_context(exec_loop=False) as win:
        panel = win.signalpanel
        x = np.arange(20.0)
        for i in range(2):
            panel.add_object(create_signal(f"Signal {i}", x, x + i))
        panel.objview.select_objects([1, 2])
        panel.set_signal_plot_layout("vertical")
        QW.QApplication.processEvents()
        missing_path = tmp_path / "missing" / "plots.png"
        with pytest.raises(OSError, match="Could not save plot"):
            panel.dockableplotwidget.get_plot().save_widget(str(missing_path))


def test_signal_axis_dialog_assignments_and_warning() -> None:
    """Dialog presets assign axes and warn about incompatible X metadata."""
    with datalab_test_app_context(exec_loop=False) as win:
        signals = [
            create_signal("Seconds", np.arange(10.0), np.arange(10.0)),
            create_signal("Milliseconds", np.arange(10.0), np.arange(10.0)),
        ]
        signals[0].xunit = "s"
        signals[1].xunit = "ms"
        groups = {get_uuid(signal): index for index, signal in enumerate(signals)}
        dialog = SignalAxisGroupsDialog(win, signals, groups)

        assert len(set(dialog.get_assignments().values())) == 2
        compatible_warning = dialog.warning_label.text()
        dialog._assign_all_to_one_axis()
        assert len(set(dialog.get_assignments().values())) == 1
        assert dialog.warning_label.text() != compatible_warning

        dialog._assign_one_axis_per_signal()
        assert len(set(dialog.get_assignments().values())) == 2


def test_organize_axes_keeps_other_signal_assignments(monkeypatch) -> None:
    """Organizing a subset must not assign it to another signal's axis by accident."""
    with datalab_test_app_context(exec_loop=False) as win:
        panel = win.signalpanel
        x = np.arange(10.0)
        signals = [create_signal(f"Signal {i}", x, x + i) for i in range(4)]
        for signal in signals:
            panel.add_object(signal)
        oids = [get_uuid(signal) for signal in signals]
        panel.signal_axis_groups = dict(zip(oids, [0, 0, 1, 2]))
        panel.objview.select_objects([1, 2, 3])

        def accept(dialog):
            dialog._assign_one_axis_per_signal()
            return QW.QDialog.DialogCode.Accepted

        monkeypatch.setattr(SignalAxisGroupsDialog, "exec", accept)
        panel.organize_signal_axes()
        assigned = [panel.signal_axis_groups[oid] for oid in oids]
        assert len(set(assigned[:3])) == 3
        assert assigned[3] == 2 and assigned[3] not in assigned[:3]


@pytest.mark.parametrize(
    ("layout", "accepted", "auto_refresh"),
    [
        ("overlay", True, True),
        ("overlay", False, True),
        ("vertical", False, True),
        ("horizontal", True, True),
        ("vertical", True, False),
    ],
)
def test_organize_axes_previews_changes_during_dialog(
    monkeypatch, layout, accepted, auto_refresh
):
    """Preview selections before closing, then commit or restore the original state."""
    with datalab_test_app_context(exec_loop=False) as win:
        panel = win.signalpanel
        x = np.arange(10.0)
        signals = [create_signal(f"Signal {i}", x, x + i) for i in range(4)]
        for signal in signals:
            panel.add_object(signal)
        panel.objview.select_objects([1, 2, 3])
        panel.set_signal_plot_layout(layout)
        oids = panel.objview.get_sel_object_uuids(include_groups=True)
        panel._ensure_signal_axis_groups(oids)
        panel.signal_axis_groups[get_uuid(signals[3])] = 123
        before = panel.signal_axis_groups.copy()
        observed = []
        expected_preview = "vertical" if layout == "overlay" else layout
        if not auto_refresh:
            win.toggle_auto_refresh(False)
            signals[0].set_xydata(x, np.full_like(x, 42.0))
            panel.refresh_plot("selected", update_items=True)

        def finish(dialog):
            combo = dialog._axis_combos[1]
            combo.setCurrentIndex(combo.findData(dialog._axis_combos[0].currentData()))
            dock = panel.dockableplotwidget
            assert panel.signal_plot_layout == expected_preview
            assert dock.view_stack.currentWidget() is dock.multi_plot_view
            assert sorted(
                sum(isinstance(item, CurveItem) for item in plot.get_items())
                for plot in dock.multi_plot_view.plots
            ) == [1, 2]
            if not auto_refresh:
                assert any(
                    np.all(item.get_data()[1] == 42)
                    for plot in dock.multi_plot_view.plots
                    for item in plot.get_items()
                    if isinstance(item, CurveItem)
                )
            observed.append(panel.signal_axis_groups.copy())
            return (
                QW.QDialog.DialogCode.Accepted
                if accepted
                else QW.QDialog.DialogCode.Rejected
            )

        monkeypatch.setattr(SignalAxisGroupsDialog, "exec", finish)
        panel.organize_signal_axes()
        [groups] = observed
        assert groups != before
        assert groups[get_uuid(signals[3])] == 123
        assert panel.signal_plot_layout == (expected_preview if accepted else layout)
        assert panel.signal_layout_buttons[panel.signal_plot_layout].isChecked()
        if accepted:
            assert panel.signal_axis_groups == groups
        else:
            assert panel.signal_axis_groups == before
            dock = panel.dockableplotwidget
            assert dock.view_stack.currentWidget() is (
                dock.plotwidget if layout == "overlay" else dock.multi_plot_view
            )
            if layout != "overlay":
                assert len(dock.multi_plot_view.plots) == 3


def test_cancel_axis_preview_restores_absent_assignments(monkeypatch) -> None:
    """Cancel also removes assignments first created when opening the dialog."""
    with datalab_test_app_context(exec_loop=False) as win:
        panel = win.signalpanel
        x = np.arange(10.0)
        for i in range(2):
            panel.add_object(create_signal(f"Signal {i}", x, x + i))
        panel.objview.select_objects([1, 2])
        panel.signal_axis_groups.clear()

        def cancel(dialog):
            dialog._assign_all_to_one_axis()
            return QW.QDialog.DialogCode.Rejected

        monkeypatch.setattr(SignalAxisGroupsDialog, "exec", cancel)
        panel.organize_signal_axes()
        assert not panel.signal_axis_groups
        assert panel.signal_plot_layout == "overlay"


def test_many_image_plots_can_be_scrolled() -> None:
    """Image grids remain inside the window and can reach their last image."""
    with datalab_test_app_context(size=(1000, 700), exec_loop=False) as win:
        panel = win.imagepanel
        win.set_current_panel("image")
        for index in range(16):
            panel.add_object(
                create_image(f"Image {index}", np.full((8, 8), float(index)))
            )
        panel.objview.select_objects([1, 2])
        panel.set_image_plot_layout("grid")
        QW.QApplication.processEvents()
        original_size = win.size()

        panel.objview.select_objects(list(range(1, 17)))
        QW.QApplication.processEvents()
        view = panel.dockableplotwidget.multi_plot_view
        scroll = view.scroll_area
        scrollbar = scroll.verticalScrollBar()
        assert win.size() == original_size
        assert len(view.plots) == 16
        assert scrollbar.maximum() > 0
        scrollbar.setValue(scrollbar.maximum())
        scroll.horizontalScrollBar().setValue(scroll.horizontalScrollBar().maximum())
        QW.QApplication.processEvents()
        center = view.plots[-1].mapTo(scroll.viewport(), view.plots[-1].rect().center())
        assert scroll.viewport().rect().contains(center)

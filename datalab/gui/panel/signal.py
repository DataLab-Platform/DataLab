# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
.. Signal panel (see parent package :mod:`datalab.gui.panel`)
"""

# pylint: disable=invalid-name  # Allows short reference names like x, y, ...

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Type

import guidata.dataset as gds
from guidata.config import ValidationMode, temporary_validation_mode
from guidata.qthelpers import exec_dialog
from plotpy.builder import make
from plotpy.plot import BasePlot, BasePlotOptions, SyncPlotDialog
from plotpy.tools import (
    AnnotatedRectangleTool,
    AnnotatedSegmentTool,
    HCursorTool,
    HRangeTool,
    LabelTool,
    VCursorTool,
    XCursorTool,
)
from qtpy import QtWidgets as QW
from sigima.io.signal import SignalIORegistry
from sigima.objects import SignalObj, SignalROI

from datalab.adapters_plotpy import (
    CURVESTYLES,
    LINE_STYLE_KEYS,
    LINE_WIDTH_KEY,
    create_adapter_from_object,
)
from datalab.config import Conf, _
from datalab.gui import roieditor
from datalab.gui.actionhandler import SignalActionHandler
from datalab.gui.multiplot import SignalAxisGroupsDialog
from datalab.gui.newobject import NewSignalParam, create_signal_gui
from datalab.gui.panel.base import BaseDataPanel
from datalab.gui.plothandler import SignalPlotHandler
from datalab.gui.processor.signal import SignalProcessor
from datalab.objectmodel import get_uuid

if TYPE_CHECKING:
    from plotpy.items import AnnotatedSegment

    from datalab.gui.docks import DockablePlotWidget
    from datalab.h5.native import NativeH5Reader

#: Line width stored by DataLab 1.3 or earlier for curves drawn with the default
#: line width, or with a line width clamped for curves with many points
LEGACY_AUTOMATIC_LINE_WIDTH = 1.0


class SignalAnnotatedSegmentTool(AnnotatedSegmentTool):
    """Annotated segment tool for signals

    The length and the angle of a segment combine its X and Y extents, whose units
    generally differ on a signal: unlike on images, they are not displayed.
    """

    def create_shape(self) -> tuple[AnnotatedSegment, int, int]:
        """Create an annotated segment without computations

        Returns:
            Annotated segment and the indices of its handles
        """
        annotation, handle0, handle1 = super().create_shape()
        annotation.area_computations_visible = False
        return annotation, handle0, handle1


class SignalPanel(BaseDataPanel[SignalObj, SignalROI, roieditor.SignalROIEditor]):
    """Object handling the item list, the selected item properties and plot,
    specialized for Signal objects"""

    PANEL_STR = _("Signal Panel")
    PANEL_STR_ID = "signal"
    PARAMCLASS = SignalObj

    # The following tools are used to create annotations on signals. The annotation
    # items are created using PlotPy's default settings. Those appearance settings
    # may be modified in the configuration (see `datalab.config`).
    # Each tool must create items that can be stored as portable annotations (hence
    # the annotated variants of the rectangle and segment tools), otherwise they are
    # discarded when the annotation editor is validated.
    ANNOTATION_TOOLS = (
        LabelTool,
        VCursorTool,
        HCursorTool,
        XCursorTool,
        SignalAnnotatedSegmentTool,
        AnnotatedRectangleTool,
        HRangeTool,
    )

    IO_REGISTRY = SignalIORegistry
    H5_PREFIX = "DataLab_Sig"

    # pylint: disable=duplicate-code

    @staticmethod
    def get_roi_class() -> Type[SignalROI]:
        """Return ROI class"""
        return SignalROI

    @staticmethod
    def get_roieditor_class() -> Type[roieditor.SignalROIEditor]:
        """Return ROI editor class"""
        return roieditor.SignalROIEditor

    def __init__(
        self,
        parent: QW.QWidget,
        dockableplotwidget: DockablePlotWidget,
        panel_toolbar: QW.QToolBar,
    ) -> None:
        super().__init__(parent)
        self.dockableplotwidget = dockableplotwidget
        self.signal_plot_layout: Literal["overlay", "vertical", "horizontal"] = (
            "overlay"
        )
        self.signal_layout_bar = QW.QWidget(dockableplotwidget)
        bar_layout = QW.QHBoxLayout(self.signal_layout_bar)
        bar_layout.setContentsMargins(0, 0, 0, 0)
        self.signal_layout_group = QW.QButtonGroup(self.signal_layout_bar)
        self.signal_layout_buttons: dict[
            Literal["overlay", "vertical", "horizontal"], QW.QPushButton
        ] = {}
        layouts: list[tuple[Literal["overlay", "vertical", "horizontal"], str, str]] = [
            ("overlay", _("Overlay"), _("Display selected signals on the same plot")),
            (
                "vertical",
                _("Vertical"),
                _("Display selected signals in vertically stacked plots"),
            ),
            (
                "horizontal",
                _("Horizontal"),
                _("Display selected signals in horizontally arranged plots"),
            ),
        ]
        for layout, label, tip in layouts:
            button = QW.QPushButton(label, self.signal_layout_bar)
            button.setCheckable(True)
            button.setToolTip(tip)
            button.clicked.connect(
                lambda _checked=False, mode=layout: self.set_signal_plot_layout(mode)
            )
            self.signal_layout_group.addButton(button)
            self.signal_layout_buttons[layout] = button
            bar_layout.addWidget(button)
        self.signal_layout_buttons["overlay"].setChecked(True)
        self.organize_axes_button = QW.QPushButton(
            _("Organize axes..."), self.signal_layout_bar
        )
        self.organize_axes_button.setToolTip(
            _("Assign selected signals to shared axes")
        )
        self.organize_axes_button.clicked.connect(self.organize_signal_axes)
        bar_layout.addWidget(self.organize_axes_button)
        bar_layout.addStretch()
        self.signal_layout_bar.hide()
        dockableplotwidget.view_layout.insertWidget(0, self.signal_layout_bar)
        self.signal_axis_groups: dict[str, int] = {}
        self.plothandler = SignalPlotHandler(self, dockableplotwidget.plotwidget)
        self.processor = SignalProcessor(self, dockableplotwidget.plotwidget)
        view_toolbar = dockableplotwidget.toolbar
        self.acthandler = SignalActionHandler(self, panel_toolbar, view_toolbar)

    def setup_panel(self) -> None:
        """Setup the signal panel and synchronize the multi-plot view."""
        super().setup_panel()
        self.SIG_REFRESH_PLOT.connect(self._refresh_signal_plot_layout)

    def set_signal_plot_layout(
        self, layout: Literal["overlay", "vertical", "horizontal"]
    ) -> None:
        """Set the layout used to display multiple selected signals."""
        self.signal_plot_layout = layout
        self.signal_layout_buttons[layout].setChecked(True)
        self.refresh_plot("selected", force=True)

    def organize_signal_axes(self) -> None:
        """Assign selected signals to shared axes."""
        oids = self.objview.get_sel_object_uuids(include_groups=True)
        if len(oids) < 2:
            return
        current_obj = self.objview.get_current_object()
        if current_obj is not None:
            current_oid = get_uuid(current_obj)
            if current_oid in oids:
                oids = [current_oid, *(oid for oid in oids if oid != current_oid)]
        objects = self.objmodel.get_objects(oids)
        initial_groups = self.signal_axis_groups.copy()
        initial_layout = self.signal_plot_layout
        self._ensure_signal_axis_groups(oids)
        dialog = SignalAxisGroupsDialog(self, objects, self.signal_axis_groups)
        previewed = False

        def preview() -> None:
            nonlocal previewed
            previewed = True
            self.signal_axis_groups.update(dialog.get_assignments())
            layout = (
                "vertical"
                if self.signal_plot_layout == "overlay"
                else self.signal_plot_layout
            )
            self.set_signal_plot_layout(layout)

        dialog.SIG_ASSIGNMENTS_CHANGED.connect(preview)
        if dialog.exec():
            if not previewed:
                preview()
        else:
            self.signal_axis_groups.clear()
            self.signal_axis_groups.update(initial_groups)
            if previewed:
                self.set_signal_plot_layout(initial_layout)
                self.signal_axis_groups.clear()
                self.signal_axis_groups.update(initial_groups)

    def _ensure_signal_axis_groups(self, oids: list[str]) -> dict[str, int]:
        """Return axis assignments, creating a separate group for new signals."""
        next_group = max(self.signal_axis_groups.values(), default=-1) + 1
        for oid in oids:
            if oid not in self.signal_axis_groups:
                self.signal_axis_groups[oid] = next_group
                next_group += 1
        return {oid: self.signal_axis_groups[oid] for oid in oids}

    def _refresh_signal_plot_layout(
        self,
        _what: str,
        _update_items: bool,
        force: bool,
        _only_visible: bool,
        _only_existing: bool,
    ) -> None:
        """Update the docked multi-signal view after plot or selection changes."""
        oids = self.objview.get_sel_object_uuids(include_groups=True)
        self.signal_layout_bar.setVisible(len(oids) >= 2)
        if not self.plothandler.auto_refresh_enabled and not force:
            return
        if self.signal_plot_layout == "overlay":
            self.dockableplotwidget.show_main_plot_view()
            return

        current_obj = self.objview.get_current_object()
        if current_obj is not None:
            current_oid = get_uuid(current_obj)
            if current_oid in oids:
                oids = [current_oid, *(oid for oid in oids if oid != current_oid)]
        if len(oids) < 2:
            self.dockableplotwidget.show_main_plot_view()
            return

        objects = self.objmodel.get_objects(oids)
        assignments = self._ensure_signal_axis_groups(oids)
        objects_by_group: dict[int, list[SignalObj]] = {}
        for oid, obj in zip(oids, objects):
            objects_by_group.setdefault(assignments[oid], []).append(obj)

        placements = []
        sync_groups: dict[tuple[str, str], list[str]] = {}
        for index, group_objects in enumerate(objects_by_group.values()):
            first_obj = group_objects[0]
            title = (
                self.mainwindow.render_object_title(first_obj.title)
                if len(group_objects) == 1
                else _("Axis group %d") % (index + 1)
            )
            xlabel = first_obj.xlabel or "X"
            ylabel = first_obj.ylabel or "Y"
            if first_obj.xunit:
                xlabel = f"{xlabel} ({first_obj.xunit})"
            if first_obj.yunit:
                ylabel = f"{ylabel} ({first_obj.yunit})"
            plot = BasePlot(
                options=BasePlotOptions(
                    title=title,
                    xlabel=xlabel,
                    ylabel=ylabel,
                    type="curve",
                )
            )
            group_sync_keys = set()
            for obj in group_objects:
                rendered_title = self.mainwindow.render_object_title(obj.title)
                adapter = create_adapter_from_object(obj)
                item = adapter.make_item()
                item.param.label = rendered_title
                item.param.update_item(item)
                item.set_readonly(True)
                plot.add_item(item)
                if obj.roi is not None:
                    roi_adapter = create_adapter_from_object(obj.roi)
                    for roi_item in roi_adapter.iterate_roi_items(
                        obj,
                        fmt=adapter.get_obj_option("format"),
                        lbl=adapter.get_obj_option("showlabel"),
                        editable=False,
                    ):
                        plot.add_item(roi_item)
                self.add_readonly_annotations_to_plot(obj, plot)
                xunit = (obj.xunit or "").strip()
                xlabel_key = (obj.xlabel or "").strip().casefold()
                if xunit:
                    group_sync_keys.add(("unit", xunit))
                elif xlabel_key:
                    group_sync_keys.add(("label", xlabel_key))
                else:
                    group_sync_keys.add(None)
            if len(group_objects) > 1:
                plot.add_item(make.legend("TR"))
            plot_id = str(index + 1)
            if self.signal_plot_layout == "vertical":
                row, col = index, 0
            else:
                row, col = 0, index
            placements.append((row, col, plot_id, plot))
            if len(group_sync_keys) == 1:
                sync_key = next(iter(group_sync_keys))
                if sync_key is not None:
                    sync_groups.setdefault(sync_key, []).append(plot_id)

        self.dockableplotwidget.show_multi_plot_view(
            placements, list(objects_by_group.values()), list(sync_groups.values())
        )

    def create_signals_layout_dialog(
        self,
        layout: Literal["overlay", "vertical", "horizontal"],
        oids: list[str] | None = None,
    ) -> SyncPlotDialog | None:
        """Create a dialog displaying multiple signals in the requested layout.

        Args:
            layout: Overlay all signals on one plot, or arrange plots vertically
             or horizontally.
            oids: Object IDs. If None, use the current selection.

        Returns:
            Configured dialog, or None if fewer than two signals are selected.
        """
        if oids is None:
            oids = self.objview.get_sel_object_uuids(include_groups=True)
        if len(oids) < 2:
            return None

        objects = self.objmodel.get_objects(oids)
        titles = {
            "overlay": _("View signals overlaid"),
            "vertical": _("View signals vertically"),
            "horizontal": _("View signals horizontally"),
        }
        dlg = SyncPlotDialog(title=titles[layout], toolbar=False)
        dlg.setObjectName(f"{self.PANEL_STR_ID}_multi_signal_{layout}")

        if layout == "overlay":
            plot = BasePlot(options=BasePlotOptions(title=titles[layout], type="curve"))
            for obj in objects:
                adapter = create_adapter_from_object(obj)
                item = adapter.make_item()
                item.param.label = self.mainwindow.render_object_title(obj.title)
                item.param.update_item(item)
                item.set_readonly(True)
                plot.add_item(item)
                if obj.roi is not None:
                    roi_adapter = create_adapter_from_object(obj.roi)
                    for roi_item in roi_adapter.iterate_roi_items(
                        obj,
                        fmt=adapter.get_obj_option("format"),
                        lbl=adapter.get_obj_option("showlabel"),
                        editable=False,
                    ):
                        plot.add_item(roi_item)
                self.add_readonly_annotations_to_plot(obj, plot)
            dlg.add_plot(0, 0, plot, sync=True)
        else:
            for index, obj in enumerate(objects):
                rendered_title = self.mainwindow.render_object_title(obj.title)
                plot = BasePlot(
                    options=BasePlotOptions(title=rendered_title, type="curve")
                )
                adapter = create_adapter_from_object(obj)
                item = adapter.make_item()
                item.param.label = rendered_title
                item.param.update_item(item)
                item.set_readonly(True)
                plot.add_item(item)
                if obj.roi is not None:
                    roi_adapter = create_adapter_from_object(obj.roi)
                    for roi_item in roi_adapter.iterate_roi_items(
                        obj,
                        fmt=adapter.get_obj_option("format"),
                        lbl=adapter.get_obj_option("showlabel"),
                        editable=False,
                    ):
                        plot.add_item(roi_item)
                self.add_readonly_annotations_to_plot(obj, plot)
                if layout == "vertical":
                    row, col = index, 0
                else:
                    row, col = 0, index
                dlg.add_plot(row, col, plot, sync=True)

        dlg.finalize_configuration()
        num_rows = 1 if layout == "horizontal" else len(objects)
        num_cols = len(objects) if layout == "horizontal" else 1
        if layout == "overlay":
            num_rows = num_cols = 1
        dlg.resize(
            20 + 440 * num_cols,
            20 + 400 * num_rows,
        )
        return dlg

    def view_signals_layout(
        self,
        layout: Literal["overlay", "vertical", "horizontal"],
        oids: list[str] | None = None,
    ) -> None:
        """View selected signals in an overlay, vertical or horizontal layout."""
        dlg = self.create_signals_layout_dialog(layout, oids)
        if dlg is not None:
            exec_dialog(dlg)

    def deserialize_object_from_hdf5(
        self, reader: NativeH5Reader, name: str, reset_all: bool = False
    ) -> SignalObj:
        """Deserialize object from a HDF5 file

        DataLab 1.3 and earlier stored automatic curve styles in signal metadata:
        when loading a file saved by these versions, the colors and line styles of
        their automatic style cycle are removed, so that curves are given the
        current automatic styles. Other stored styles are kept. These versions
        also stored the line width of every curve: a line width of 1.0 (the
        default width, also used for curves with many points) is removed, so that
        curves are given the configured line width; other widths were chosen by
        the user and are kept.

        Args:
            reader: HDF5 reader
            name: Object name in HDF5 file
            reset_all: If True, preserve original UUIDs (workspace reload).
             If False, regenerate only UUIDs that conflict with existing
             objects (object import).
        """
        obj = super().deserialize_object_from_hdf5(reader, name, reset_all)
        metadata = obj.metadata
        if reader.has_legacy_curve_styles:
            if CURVESTYLES.is_legacy_automatic(
                *(metadata.get(key) for key in LINE_STYLE_KEYS)
            ):
                for key in LINE_STYLE_KEYS:
                    metadata.pop(key, None)
            if metadata.get(LINE_WIDTH_KEY) == LEGACY_AUTOMATIC_LINE_WIDTH:
                metadata.pop(LINE_WIDTH_KEY)
        return obj

    # ------Creating, adding, removing objects------------------------------------------
    def get_newparam_from_current(
        self, newparam: NewSignalParam | None = None, title: str | None = None
    ) -> NewSignalParam | None:
        """Get new object parameters from the current object.

        Args:
            newparam (guidata.dataset.DataSet): new object parameters.
             If None, create a new one.
            title: new object title. If None, use the current object title, or the
             default title.

        Returns:
            New object parameters
        """
        curobj: SignalObj = self.objview.get_current_object()
        if newparam is None:
            newparam = NewSignalParam()
        if title is not None:
            newparam.title = title
        if curobj is not None and Conf.use_signal_bounds.get(False):
            # Use current signal bounds for new signal:
            newparam.size = len(curobj.data)
            # try to set xmin/xmax from current signal data range
            with temporary_validation_mode(ValidationMode.STRICT):
                try:
                    newparam.xmin = curobj.x.min()
                except gds.DataItemValidationError:
                    pass
                try:
                    newparam.xmax = curobj.x.max()
                except gds.DataItemValidationError:
                    pass
        return newparam

    def new_object(
        self,
        param: NewSignalParam | None = None,
        edit: bool = False,
        add_to_panel: bool = True,
    ) -> SignalObj | None:
        """Create a new object (signal).

        Args:
            param (guidata.dataset.DataSet): new object parameters
            edit (bool): Open a dialog box to edit parameters (default: False).
             When False, the object is created with default parameters and creation
             parameters are stored in metadata for interactive editing.
            add_to_panel (bool): Add the new object to the panel (default: True)

        Returns:
            New object
        """
        if not self.mainwindow.confirm_memory_state():
            return None
        param = self.get_newparam_from_current(param)
        signal = create_signal_gui(param, edit=edit, parent=self.parentWidget())
        if signal is None:
            return None
        action = self.mainwindow.historypanel.add_ui_entry(
            _("New signal"),
            target="signalpanel",
            method_name="new_object",
            save_state=False,
            param=param,
            add_to_panel=add_to_panel,
        )
        if add_to_panel:
            self.add_object(signal)
            if action is not None:
                self.mainwindow.historypanel.register_action_outputs(
                    action, [get_uuid(signal)]
                )
        return signal

    # ------Plotting--------------------------------------------------------------------
    def toggle_anti_aliasing(self, state: bool) -> None:
        """Toggle anti-aliasing on/off

        Args:
            state: state of the anti-aliasing
        """
        self.plothandler.toggle_anti_aliasing(state)

    def reset_curve_styles(self) -> None:
        """Reset the curve styles of the selected signals

        Colors and line styles chosen by the user are removed from the metadata of
        the selected signals, whose curves are given automatic styles again.
        """
        CURVESTYLES.reset_styles()
        modified = False
        for obj in self.objview.get_sel_objects(include_groups=True):
            for key in LINE_STYLE_KEYS:
                if obj.metadata.pop(key, None) is not None:
                    modified = True
            item = self.plothandler.get(get_uuid(obj))
            if item is not None and not CURVESTYLES.has_automatic_style(item):
                CURVESTYLES.restore_automatic_style(item)
                item.param.update_item(item)
                modified = True
        self.refresh_plot("selected", update_items=False)
        if modified:
            self.SIG_OBJECT_MODIFIED.emit()

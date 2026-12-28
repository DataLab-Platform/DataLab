# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
Plot handler
============

The :mod:`datalab.gui.plothandler` module provides plot handlers for signal
and image panels, that is, classes handling `PlotPy` plot items for representing
signals and images.

Signal plot handler
-------------------

.. autoclass:: SignalPlotHandler
    :members:
    :inherited-members:

Image plot handler
------------------

.. autoclass:: ImagePlotHandler
    :members:
    :inherited-members:
"""

# pylint: disable=invalid-name  # Allows short reference names like x, y, ...

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Generic
from weakref import WeakKeyDictionary, WeakSet

import numpy as np
from plotpy.constants import PlotType
from plotpy.items import CurveItem, GridItem, LegendBoxItem, MaskedXYImageItem
from plotpy.plot import BasePlot, PlotOptions
from qtpy import QtWidgets as QW
from qwt import QwtDateTimeScaleDraw, QwtScaleDraw
from sigima.objects import ImageObj, SignalObj, TypeObj

from datalab.adapters_metadata import GeometryAdapter, TableAdapter
from datalab.adapters_plotpy import (
    CURVESTYLES,
    CurveStyles,
    TypePlotItem,
    create_adapter_from_object,
)
from datalab.adapters_plotpy.objects.scalar import MergedResultPlotPyAdapter
from datalab.config import Conf, _
from datalab.utils.qthelpers import block_signals, create_progress_bar

if TYPE_CHECKING:
    from plotpy.items import LabelItem
    from plotpy.plot import PlotWidget

    from datalab.gui.panel.base import BaseDataPanel


def calc_data_hash(obj: SignalObj | ImageObj) -> str:
    """Calculate a hash for a SignalObj | ImageObj object's data

    For signals, this includes both X and Y data to detect axis changes.
    For images, this includes only the Z data.
    """
    if isinstance(obj, SignalObj):
        # For signals, hash both X and Y data to detect axis changes
        # (e.g., when xmin/xmax is modified without changing Y values)
        return hashlib.sha1(np.ascontiguousarray(obj.xydata)).hexdigest()
    # For images, hash only the image data
    return hashlib.sha1(np.ascontiguousarray(obj.data)).hexdigest()


def update_scale_settings(
    obj: SignalObj | ImageObj, scales: dict[str, float | bool]
) -> None:
    """Combine the scale settings of objects sharing a plot."""
    for key in (
        "xscalelog",
        "xscalemin",
        "xscalemax",
        "yscalelog",
        "yscalemin",
        "yscalemax",
    ):
        value = getattr(obj, key)
        if value is not None:
            combine = min if "min" in key else max
            scales[key] = combine(scales.get(key, value), value)


def apply_scale_settings(
    plot: BasePlot, autoscale: bool, scales: dict[str, float | bool]
) -> None:
    """Apply the scale settings of objects sharing a plot."""
    for axis_name, axis in (("bottom", "x"), ("left", "y")):
        axis_id = plot.get_axis_id(axis_name)
        scalelog = scales.get(f"{axis}scalelog")
        if scalelog is not None:
            plot.set_axis_scale(axis_id, "log" if scalelog else "lin", autoscale=False)
    if autoscale:
        plot.do_autoscale(replot=False)
    else:
        for axis_name, axis in (("bottom", "x"), ("left", "y")):
            axis_id = plot.get_axis_id(axis_name)
            new_vmin = scales.get(f"{axis}scalemin")
            new_vmax = scales.get(f"{axis}scalemax")
            if new_vmin is not None or new_vmax is not None:
                plot.do_autoscale(replot=False, axis_id=axis_id)
                vmin, vmax = plot.get_axis_limits(axis_id)
                plot.set_axis_limits(
                    axis_id,
                    new_vmin if new_vmin is not None else vmin,
                    new_vmax if new_vmax is not None else vmax,
                )


class BasePlotHandler(Generic[TypeObj, TypePlotItem]):  # type: ignore
    """Object handling plot items associated to objects (signals/images)"""

    PLOT_TYPE: PlotType | None = None  # Replaced in subclasses

    def __init__(
        self,
        panel: BaseDataPanel,
        plotwidget: PlotWidget,
    ) -> None:
        self.panel = panel
        self.plotwidget = plotwidget
        self.plot = plotwidget.get_plot()

        # Plot items: key = object uuid, value = plot item
        self.__plotitems: dict[str, TypePlotItem] = {}
        self.__plotitem_oids: dict[int, str] = {}

        self.__shapeitems = []
        self.__cached_hashes: WeakKeyDictionary[TypeObj, list[int]] = (
            WeakKeyDictionary()
        )
        self.__auto_refresh = False
        self.__show_first_only = False
        # Mapping from object UUID to merged result adapter
        # The merged adapter consolidates all result labels for an object
        self.__merged_result_adapters: dict[str, MergedResultPlotPyAdapter] = {}

    def __len__(self) -> int:
        """Return number of items"""
        return len(self.__plotitems)

    def __getitem__(self, oid: str) -> TypePlotItem:
        """Return item associated to object uuid"""
        try:
            return self.__plotitems[oid]
        except KeyError as exc:
            # Item does not exist: this may happen when "auto refresh" is disabled
            # (object has been added to model but the corresponding plot item has not
            # been created yet)
            if not self.__auto_refresh:
                self.refresh_plot(oid, True, force=True, only_visible=False)
                return self.__plotitems[oid]
            # Item does not exist and auto refresh is enabled: this should not happen
            raise exc

    def get(self, key: str, default: TypePlotItem | None = None) -> TypePlotItem | None:
        """Return item associated to object uuid.
        If the key is not found, default is returned if given,
        otherwise None is returned."""
        return self.__plotitems.get(key, default)

    def get_obj_from_item(self, item: TypePlotItem) -> TypeObj | None:
        """Return object associated to plot item

        Args:
            item: plot item

        Returns:
            Object associated to plot item
        """
        oid = self.__plotitem_oids.get(id(item))
        if oid is None:
            return None
        try:
            return self.panel.objmodel[oid]
        except KeyError:
            return None

    def __setitem__(self, oid: str, item: TypePlotItem) -> None:
        """Set item associated to object uuid"""
        previous_item = self.__plotitems.get(oid)
        if previous_item is not None:
            self.__plotitem_oids.pop(id(previous_item), None)
        self.__plotitems[oid] = item
        self.__plotitem_oids[id(item)] = oid

    def __iter__(self) -> Iterator[TypePlotItem]:
        """Return an iterator over plothandler values (plot items)"""
        return iter(self.__plotitems.values())

    def remove_item(self, oid: str) -> None:
        """Remove plot item associated to object uuid"""
        try:
            item = self.__plotitems.pop(oid)
        except KeyError:
            # Item does not exist: this may happen when "auto refresh" is disabled
            # (object has been added to model but the corresponding plot item has not
            # been created yet).
            # This may also happen after opening a project, then immediately selecting
            # a group containing more than one object: plot item would have been created
            # only for the first object in group, and this exception would be raised
            # for the second one (which does not have a plot item yet).
            return
        self.__plotitem_oids.pop(id(item), None)
        self.plot.del_item(item)

    def remove_items(self, oids: Iterable[str]) -> None:
        """Remove the plot items associated to objects, at once

        Removing the items one by one would refresh the plot observers (e.g. the
        item list panel) once per item: removing many items would take a long time.

        Args:
            oids: Object uuids (objects without plot item are ignored, see
             :meth:`remove_item`)
        """
        items: list[TypePlotItem] = []
        for oid in oids:
            item = self.__plotitems.pop(oid, None)
            if item is not None:
                self.__plotitem_oids.pop(id(item), None)
                items.append(item)
        self.__delete_plot_items(items)

    def __delete_plot_items(self, items: list[TypePlotItem]) -> None:
        """Delete items from the plot, notifying the plot observers once

        Args:
            items: Plot items (items which are not in the plot are ignored)
        """
        in_plot = set(self.plot.items)
        items = [item for item in items if item in in_plot]
        if not items:
            return
        try:
            self.plot.del_items(items)
        except ValueError:
            # An item was removed meanwhile (e.g. by the detach method of another
            # item): the remaining items are removed one by one
            for item in items:
                if item in self.plot.items:
                    self.plot.del_item(item)
            self.plot.SIG_ITEMS_CHANGED.emit(self.plot)

    def clear(self) -> None:
        """Clear plot items"""
        self.__plotitems = {}
        self.__plotitem_oids = {}
        self.__merged_result_adapters = {}
        self.cleanup_dataview()
        self.remove_all_shape_items()
        self.plot.replot()

    def add_shapes(self, oid: str, do_autoscale: bool = False) -> None:
        """Add geometric shape items associated to computed results and annotations,
        for the object with the given uuid"""
        obj = self.panel.objmodel[oid]
        if obj.metadata:
            obj_adapter = create_adapter_from_object(obj)
            items = list(obj_adapter.iterate_shape_items(editable=False))

            # Collect all result adapters
            results = list(TableAdapter.iterate_from_obj(obj)) + list(
                GeometryAdapter.iterate_from_obj(obj)
            )

            # Create or update merged result adapter
            if results:
                merged_adapter = MergedResultPlotPyAdapter(results, obj)
                self.__merged_result_adapters[oid] = merged_adapter

                # Get the merged label
                merged_label = merged_adapter.get_merged_label()
                if merged_label is not None:
                    # Set initial visibility based on configuration
                    merged_label.setVisible(Conf.show_result_label.get())
                    items.append(merged_label)

                # Add other items from the merged adapter (e.g., geometric shapes)
                items.extend(merged_adapter.get_other_items())
            else:
                # No results, remove any existing adapter
                self.__merged_result_adapters.pop(oid, None)

            if items:
                if do_autoscale:
                    self.plot.do_autoscale()
                # Performance optimization: block `plotpy.plot.BasePlot` signals, add
                # all items except the last one, unblock signals, then add the last one
                # (this avoids some unnecessary refresh process by PlotPy)
                with block_signals(self.plot):
                    with create_progress_bar(
                        self.panel, _("Creating geometric shapes"), max_=len(items) - 1
                    ) as progress:
                        for i_item, item in enumerate(items[:-1]):
                            progress.setValue(i_item + 1)
                            if progress.wasCanceled():
                                break
                            self.plot.add_item(item)
                            self.__shapeitems.append(item)
                            # Only process events every 10 items to keep UI responsive
                            # without killing performance
                            if (i_item + 1) % 10 == 0:
                                QW.QApplication.processEvents()
                self.plot.add_item(items[-1])
                self.__shapeitems.append(items[-1])

    def update_resultproperty_from_plot_item(self, item: LabelItem) -> None:
        """Update result properties from merged label plot item.

        When the merged results label is moved, update the stored position
        in the merged result adapter.

        Args:
            item: Merged results label item
        """
        # Find the merged adapter that owns this label
        for merged_adapter in self.__merged_result_adapters.values():
            if merged_adapter.get_cached_label() is item:
                # Update the adapter's metadata with the new position
                merged_adapter.update_obj_metadata_from_item(item)
                break

    def remove_all_shape_items(self) -> None:
        """Remove all geometric shapes associated to result items"""
        if self.__shapeitems and set(self.__shapeitems).issubset(set(self.plot.items)):
            self.plot.del_items(self.__shapeitems)
        self.__shapeitems = []
        # Clear cached labels in merged result adapters since they were removed
        for merged_adapter in self.__merged_result_adapters.values():
            merged_adapter.invalidate_cached_label()

    def refresh_all_shape_items(self) -> None:
        """Refresh all geometric shapes to apply new style parameters.

        This method is called when shape/marker visualization settings
        are changed in the Settings dialog. It removes and recreates all shape
        items to apply the new parameters.
        """
        # Get all object IDs that have shape items
        oids_with_shapes = list(self.__merged_result_adapters.keys())

        if not oids_with_shapes:
            return

        # Remove all existing shape items
        self.remove_all_shape_items()

        # Recreate shape items for all objects with the new settings
        for oid in oids_with_shapes:
            self.add_shapes(oid, do_autoscale=False)

        self.plot.replot()

    def toggle_result_label_visibility(self, show: bool) -> None:
        """Toggle the visibility of all merged result labels on the plot.

        Args:
            show: True to show the labels, False to hide them
        """
        for merged_adapter in self.__merged_result_adapters.values():
            label = merged_adapter.get_cached_label()
            if label is not None:
                label.setVisible(show)
        self.plot.replot()

    def __add_item_to_plot(self, oid: str) -> TypePlotItem:
        """Make plot item and add it to plot.

        Args:
            oid: object uuid

        Returns:
            Plot item
        """
        obj = self.panel.objmodel[oid]
        self.__cached_hashes[obj] = calc_data_hash(obj)
        # Automatic curve styles are given by `update_automatic_styles`, according
        # to the position of the curves on the plot: the style cycle is not used
        with CURVESTYLES.suspend():
            item: TypePlotItem = create_adapter_from_object(obj).make_item()
        item.param.label = self.panel.mainwindow.render_object_title(obj.title)
        item.param.update_item(item)
        item.set_readonly(True)
        self[oid] = item
        self.plot.add_item(item)
        return item

    def update_item_on_plot(self, oid: str, just_show: bool = False) -> None:
        """Update plot item.

        Args:
            oid: object uuid
            just_show: if True, only show the item (do not update it).
             Defaults to False.
        """
        if not just_show:
            obj = self.panel.objmodel[oid]
            cached_hash = self.__cached_hashes.get(obj)
            new_hash = calc_data_hash(obj)
            data_changed = cached_hash is None or cached_hash != new_hash
            self.__cached_hashes[obj] = new_hash
            adapter = create_adapter_from_object(obj)
            adapter.update_item(self[oid], data_changed=data_changed)
            item = self[oid]
            item.param.label = self.panel.mainwindow.render_object_title(obj.title)
            item.param.update_item(item)

    def update_existing_items(self) -> None:
        """Update all existing plot items from their objects and current settings

        Unlike :py:meth:`refresh_plot`, the visibility of the plot items and the
        shape items are left unchanged. This applies a change of display settings
        (e.g. signal auto downsampling or line width) to the plot items of all
        objects, and not only to those of the selected objects.
        """
        auto_replot = self.plot.autoReplot()
        self.plot.setAutoReplot(False)
        try:
            with block_signals(self.plot):
                for oid in self.get_existing_oids():
                    self.update_item_on_plot(oid)
        finally:
            self.plot.setAutoReplot(auto_replot)
            self.plot.replot()

    @property
    def auto_refresh_enabled(self) -> bool:
        """Return whether automatic plot refresh is enabled."""
        return self.__auto_refresh

    def set_auto_refresh(self, auto_refresh: bool) -> None:
        """Set auto refresh mode.

        Args:
            auto_refresh: if True, refresh plot items automatically
        """
        self.__auto_refresh = auto_refresh
        if auto_refresh:
            self.panel.refresh_plot("selected")

    def set_show_first_only(self, show_first_only: bool) -> None:
        """Set show first only mode.

        Args:
            show_first_only: if True, show only the first selected item
        """
        self.__show_first_only = show_first_only
        if self.__auto_refresh:
            self.refresh_plot("selected")

    def get_existing_oids(self) -> list[str]:
        """Get existing object uuids.

        Returns:
            List of object uuids that have a plot item associated to them.
        """
        return list(self.__plotitems.keys())

    def reduce_shown_oids(self, oids: list[str]) -> list[str]:
        """Reduce the number of shown objects to visible items only. The base
        implementation is to show only the first selected item if the option
        "Show first only" is enabled.

        Args:
            oids: list of object uuids

        Returns:
            Reduced list of object uuids
        """
        if self.__show_first_only:
            return oids[:1]
        return oids

    def refresh_plot(
        self,
        what: str,
        update_items: bool = True,
        force: bool = False,
        only_visible: bool = True,
        only_existing: bool = False,
    ) -> None:
        """Refresh plot.

        Args:
            what: string describing the objects to refresh.
             Valid values are "selected" (refresh the selected objects),
             "all" (refresh all objects), "existing" (refresh existing plot items),
             or an object uuid.
            update_items: if True, update the items.
             If False, only show the items (do not update them).
             Defaults to True.
            force: if True, force refresh even if auto refresh is disabled.
             Defaults to False.
            only_visible: if True, only refresh visible items. Defaults to True.
             Visible items are the ones that are not hidden by other items or the items
             except the first one if the option "Show first only" is enabled.
             This is useful for images, where the last image is the one that is shown.
             If False, all items are refreshed.
            only_existing: if True, only refresh existing items. Defaults to False.
             Existing items are the ones that have already been created and are
             associated to the object uuid. If False, create new items for the
             objects that do not have an item yet.

        Raises:
            ValueError: if `what` is not a valid value
        """
        if not self.__auto_refresh and not force:
            return
        auto_replot = self.plot.autoReplot()
        self.plot.setAutoReplot(False)
        try:
            self.__refresh_plot(
                what,
                update_items=update_items,
                only_visible=only_visible,
                only_existing=only_existing,
            )
            self.update_automatic_styles()
        finally:
            self.plot.setAutoReplot(auto_replot)
            self.plot.replot()

    def update_automatic_styles(self) -> None:
        """Update the automatic styles of the visible plot items

        This base implementation does nothing.
        """

    def __refresh_plot(
        self,
        what: str,
        update_items: bool,
        only_visible: bool,
        only_existing: bool,
    ) -> None:
        """Refresh plot items while automatic replots are suspended.

        Raises:
            ValueError: if `what` is not a valid value
        """
        if what == "selected":
            # Refresh selected objects
            oids = self.panel.objview.get_sel_object_uuids(include_groups=True)
            with block_signals(self.plot):
                if len(oids) <= 1:
                    # Cleanup data view when there is 0 or 1 selected object.
                    # This removes stray plot items (like XRangeSelection,
                    # DataInfoLabel) that were created by PlotPy tools but are not
                    # managed by DataLab.
                    self.cleanup_dataview()
                self.remove_all_shape_items()
                for item in self:
                    if item is not None:
                        item.hide()
        elif what == "existing":
            # Refresh existing objects
            oids = self.get_existing_oids()
        elif what == "all":
            # Refresh all objects
            oids = self.panel.objmodel.get_object_ids()
        else:
            # Refresh a single object defined by its uuid
            oids = [what]
            try:
                # Check if this is a valid object uuid
                self.panel.objmodel.get_objects(oids)
            except KeyError as exc:
                raise ValueError(f"Invalid value for `what`: {what}") from exc

        # Initialize titles and scales dictionaries
        title_keys = ("title", "xlabel", "ylabel", "zlabel", "xunit", "yunit", "zunit")
        titles_dict = {}
        autoscale = False
        scales_dict: dict[str, float | bool] = {}

        if oids:
            if what != "existing" and only_visible:
                # Remove hidden items from the list of objects to refresh
                oids = self.reduce_shown_oids(oids)
            active_item = None
            plot_signals_blocked = self.plot.blockSignals(True)
            try:
                with create_progress_bar(
                    self.panel, _("Creating plot items"), max_=len(oids)
                ) as progress:
                    # Iterate over objects
                    for i_obj, oid in enumerate(oids):
                        progress_step = i_obj + 1
                        if progress_step % 10 == 0 or progress_step == len(oids):
                            progress.setValue(progress_step)
                            if progress.wasCanceled():
                                break
                        obj = self.panel.objmodel[oid]

                        # Collecting titles information
                        for key in title_keys:
                            title = getattr(obj, key, "")
                            if key == "title":
                                title = self.panel.mainwindow.render_object_title(title)
                            value = titles_dict.get(key)
                            if value is None:
                                titles_dict[key] = title
                            elif value != title:
                                titles_dict[key] = ""

                        # Collecting scales information
                        autoscale = autoscale or obj.autoscale
                        update_scale_settings(obj, scales_dict)

                        # Update or add item to plot
                        item = self.get(oid)
                        if item is None:
                            if only_existing:
                                continue
                            item = self.__add_item_to_plot(oid)
                        else:
                            self.update_item_on_plot(oid, just_show=not update_items)
                        if what != "existing" or item.isVisible():
                            self.plot.set_item_visible(item, True, replot=False)
                            active_item = item

                        # Add geometric shapes
                        self.add_shapes(oid, do_autoscale=autoscale)
                        self.plot.blockSignals(True)
            finally:
                self.plot.blockSignals(plot_signals_blocked)

            self.plot.SIG_ITEMS_CHANGED.emit(self.plot)
            if active_item is not None:
                self.plot.set_active_item(active_item)
                active_item.unselect()

        else:
            # No object to refresh: clean up titles
            for key in title_keys:
                titles_dict[key] = ""

        # Set titles
        tdict = titles_dict
        tdict["ylabel"] = (tdict["ylabel"], tdict.pop("zlabel"))
        tdict["yunit"] = (tdict["yunit"], tdict.pop("zunit"))
        self.plot.set_titles(**titles_dict)

        # Set scales
        apply_scale_settings(self.plot, autoscale, scales_dict)

    def cleanup_dataview(self) -> None:
        """Clean up data view"""
        # Find items to remove (items that are not in the handler and not special items)
        # Skip shape items since they're managed separately; membership is checked
        # in sets, since a plot may hold an item for each of many objects
        shape_items_set = set(self.__shapeitems)
        handled_items = set(self)
        items_to_remove = [
            item
            for item in self.plot.items[:]
            if item not in shape_items_set
            and item not in handled_items
            and not isinstance(item, (LegendBoxItem, GridItem))
        ]
        self.__delete_plot_items(items_to_remove)

    def get_plot_options(self) -> PlotOptions:
        """Return standard signal/image plot options"""
        return PlotOptions(
            type=self.PLOT_TYPE,
            xlabel=self.plot.get_axis_title("bottom"),
            ylabel=self.plot.get_axis_title("left"),
            xunit=self.plot.get_axis_unit("bottom"),
            yunit=self.plot.get_axis_unit("left"),
            show_axes_tab=False,
        )


class SignalPlotHandler(BasePlotHandler[SignalObj, CurveItem]):
    """Object handling signal plot items, plot dialogs, plot options"""

    PLOT_TYPE = PlotType.CURVE

    def toggle_anti_aliasing(self, state: bool) -> None:
        """Toggle anti-aliasing

        Args:
            state: if True, enable anti-aliasing
        """
        self.plot.set_antialiasing(state)
        self.plot.replot()

    def get_plot_options(self) -> PlotOptions:
        """Return standard signal/image plot options"""
        options = super().get_plot_options()
        options.curve_antialiasing = self.plot.antialiased
        return options

    def update_automatic_styles(self) -> None:
        """Give the visible curves the automatic style of their position

        Visible curves are numbered in the order of their signals in the panel.
        Each curve whose color and line style were not chosen by the user is given
        the automatic style of its position (see :py:meth:`CurveStyles.style_at`),
        so that the first curves shown are always given the first styles.
        """
        index = 0
        for oid in self.panel.objmodel.get_object_ids():
            item = self.get(oid)
            if item is None or not item.isVisible():
                continue
            style = CurveStyles.style_at(index)
            index += 1
            if (
                CURVESTYLES.has_automatic_style(item)
                and CURVESTYLES.get_automatic_style(item) != style
            ):
                CURVESTYLES.set_automatic_style(item, *style)
                item.param.update_item(item)
                if item.selected:
                    item.select()

    def refresh_plot(
        self,
        what: str,
        update_items: bool = True,
        force: bool = False,
        only_visible: bool = True,
        only_existing: bool = False,
    ) -> None:
        """Refresh plot and configure datetime axis if needed.

        This override adds automatic datetime axis configuration when at least one
        of the displayed signals has a datetime X-axis.

        Args:
            what: string describing the objects to refresh
            update_items: if True, update the items
            force: if True, force refresh even if auto refresh is disabled
            only_visible: if True, only refresh visible items
            only_existing: if True, only refresh existing items
        """
        # Call parent implementation
        super().refresh_plot(what, update_items, force, only_visible, only_existing)

        # Check if any visible signal has datetime X-axis
        has_datetime = False
        datetime_format = None
        for item in self:
            if item is not None and item.isVisible():
                obj = self.get_obj_from_item(item)
                if obj is not None and obj.is_x_datetime():
                    has_datetime = True
                    # Get format from signal metadata, or use configured default
                    datetime_format = obj.metadata.get("x_datetime_format")
                    if datetime_format is None:
                        # Use configured format based on time unit
                        unit = obj.xunit if obj.xunit else "s"
                        if unit in ("ns", "us", "ms"):
                            datetime_format = Conf.sig_datetime_format_ms.get(
                                "%H:%M:%S.%f"
                            )
                        else:
                            datetime_format = Conf.sig_datetime_format_s.get("%H:%M:%S")
                    break

        # Configure X-axis for datetime or restore default
        if has_datetime and datetime_format is not None:
            self.plot.set_axis_datetime("bottom", format=datetime_format)
        else:
            # Restore default scale draw only when leaving the datetime mode:
            # replacing it on every refresh could misalign the axis ticks with
            # the grid and the curves (see Issue #457)
            axis_id = self.plot.get_axis_id("bottom")
            if isinstance(self.plot.axisScaleDraw(axis_id), QwtDateTimeScaleDraw):
                self.plot.setAxisScaleDraw(axis_id, QwtScaleDraw())


class ImagePlotHandler(BasePlotHandler[ImageObj, MaskedXYImageItem]):
    """Object handling image plot items, plot dialogs, plot options"""

    PLOT_TYPE = PlotType.IMAGE

    def __init__(self, panel: BaseDataPanel, plotwidget: PlotWidget) -> None:
        super().__init__(panel, plotwidget)
        self._pending_updates: WeakSet[MaskedXYImageItem] = WeakSet()

    def is_update_pending(self, item: MaskedXYImageItem) -> bool:
        """Return whether an image update was requested but not drawn yet."""
        return item in self._pending_updates

    def update_item_on_plot(self, oid: str, just_show: bool = False) -> None:
        """Clear a pending update only after the image has actually been updated."""
        super().update_item_on_plot(oid, just_show)
        if not just_show:
            self._pending_updates.discard(self[oid])

    def reduce_shown_oids(self, oids: list[str]) -> list[str]:
        """Reduce the number of shown objects to visible items only. The base
        implementation is to show only the first selected item if the option
        "Show first only" is enabled.

        Args:
            oids: list of object uuids

        Returns:
            Reduced list of object uuids
        """
        oids = super().reduce_shown_oids(oids)

        # For Image View, we show only the last image (which is the highest z-order
        # plot item) if more than one image is selected, if last image has no
        # transparency and if the other images are all completely covered by the last
        # image.
        # TODO: [P4] Enhance this algorithm to handle more complex cases
        # (not sure it's worth it)
        if len(oids) > 1:
            # Get objects associated to the oids
            objs = self.panel.objmodel.get_objects(oids)
            # First condition is about the image transparency
            last_obj = objs[-1]
            alpha_cond = (
                last_obj.get_metadata_option("alpha", 1.0) == 1.0
                and last_obj.get_metadata_option("alpha_function", 0) == 0
            )
            if alpha_cond:
                # Second condition is about the image size and position
                geom_cond = True
                for obj in objs[:-1]:
                    # Handle both uniform and non-uniform coordinates
                    if last_obj.is_uniform_coords and obj.is_uniform_coords:
                        # Both have uniform coordinates, use old logic
                        geom_cond = (
                            geom_cond
                            and last_obj.x0 <= obj.x0
                            and last_obj.y0 <= obj.y0
                            and last_obj.x0 + last_obj.width >= obj.x0 + obj.width
                            and last_obj.y0 + last_obj.height >= obj.y0 + obj.height
                        )
                    else:
                        # At least one has non-uniform coordinates,
                        # use extent comparison
                        last_x0 = (
                            last_obj.x0
                            if last_obj.is_uniform_coords
                            else last_obj.xcoords[0]
                        )
                        last_y0 = (
                            last_obj.y0
                            if last_obj.is_uniform_coords
                            else last_obj.ycoords[0]
                        )
                        last_x1 = (
                            last_obj.x0 + last_obj.width
                            if last_obj.is_uniform_coords
                            else last_obj.xcoords[-1]
                        )
                        last_y1 = (
                            last_obj.y0 + last_obj.height
                            if last_obj.is_uniform_coords
                            else last_obj.ycoords[-1]
                        )

                        obj_x0 = obj.x0 if obj.is_uniform_coords else obj.xcoords[0]
                        obj_y0 = obj.y0 if obj.is_uniform_coords else obj.ycoords[0]
                        obj_x1 = (
                            obj.x0 + obj.width
                            if obj.is_uniform_coords
                            else obj.xcoords[-1]
                        )
                        obj_y1 = (
                            obj.y0 + obj.height
                            if obj.is_uniform_coords
                            else obj.ycoords[-1]
                        )

                        geom_cond = (
                            geom_cond
                            and last_x0 <= obj_x0
                            and last_y0 <= obj_y0
                            and last_x1 >= obj_x1
                            and last_y1 >= obj_y1
                        )
                    if not geom_cond:
                        break
                if geom_cond:
                    oids = oids[-1:]
        return oids

    def refresh_plot(
        self,
        what: str,
        update_items: bool = True,
        force: bool = False,
        only_visible: bool = True,
        only_existing: bool = False,
    ) -> None:
        """Refresh plot.

        Args:
            what: string describing the objects to refresh.
             Valid values are "selected" (refresh the selected objects),
             "all" (refresh all objects), "existing" (refresh existing plot items),
             or an object uuid.
            update_items: if True, update the items.
             If False, only show the items (do not update them).
             Defaults to True.
            force: if True, force refresh even if auto refresh is disabled.
             Defaults to False.
            only_visible: if True, only refresh visible items. Defaults to True.
             Visible items are the ones that are not hidden by other items or the items
             except the first one if the option "Show first only" is enabled.
             This is useful for images, where the last image is the one that is shown.
             If False, all items are refreshed.
            only_existing: if True, only refresh existing items. Defaults to False.
             Existing items are the ones that have already been created and are
             associated to the object uuid. If False, create new items for the
             objects that do not have an item yet.

        Raises:
            ValueError: if `what` is not a valid value
        """
        if what == "selected":
            oids = self.panel.objview.get_sel_object_uuids(include_groups=True)
        elif what == "existing":
            oids = self.get_existing_oids()
        elif what == "all":
            oids = self.panel.objmodel.get_object_ids()
        else:
            oids = [what]
        if update_items:
            # Manual refresh mode and occlusion may defer updates to existing items.
            self._pending_updates.update(
                item for oid in oids if (item := self.get(oid)) is not None
            )
        super().refresh_plot(
            what=what,
            update_items=update_items,
            force=force,
            only_visible=only_visible,
            only_existing=only_existing,
        )
        self.plotwidget.contrast.setVisible(Conf.show_contrast.get(True))
        plot = self.plotwidget.get_plot()
        new_aspect_ratio = current_aspect_ratio = plot.get_aspect_ratio()
        new_lock = current_lock = plot.lock_aspect_ratio
        if Conf.ima_aspect_ratio_1_1.get():
            # Lock aspect ratio to 1:1
            new_aspect_ratio = 1.0
            new_lock = True
        else:
            # Use physical pixel size to set aspect ratio
            # Reduce to visible items and check aspect ratio
            for oid in reversed(self.reduce_shown_oids(oids)):
                if oid in self.get_existing_oids() and self.get(oid).isVisible():
                    obj: ImageObj = self.panel.objmodel[oid]
                    if obj.is_uniform_coords:
                        new_aspect_ratio = obj.dx / obj.dy
                        new_lock = True
                    else:
                        new_lock = False
                    break
        if new_aspect_ratio != current_aspect_ratio or new_lock != current_lock:
            # Update aspect ratio only if it has changed
            plot.set_aspect_ratio(new_aspect_ratio, lock=new_lock)
            plot.do_autoscale()

    def cleanup_dataview(self) -> None:
        """Clean up data view"""
        for widget in (self.plotwidget.xcsw, self.plotwidget.ycsw):
            widget.hide()
        super().cleanup_dataview()

    def get_plot_options(self) -> PlotOptions:
        """Return standard signal/image plot options"""
        options = super().get_plot_options()
        options.zlabel = self.plot.get_axis_title("right")
        options.zunit = self.plot.get_axis_unit("right")
        # Include aspect ratio configuration so that separate plot dialogs
        # (e.g. "View in a new window", ROI editors, profile dialogs) use the same
        # settings as the integrated plot handler:
        options.aspect_ratio = self.plot.get_aspect_ratio()
        options.lock_aspect_ratio = self.plot.lock_aspect_ratio
        return options

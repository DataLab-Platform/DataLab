# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
DataLab remote control
----------------------

This module provides utilities to control DataLab from a Python script (e.g. with
Spyder) or from a Jupyter notebook.

The :class:`RemoteClient` class provides the main interface to DataLab XML-RPC server.
"""

from __future__ import annotations

import functools
import sys
import threading
import time
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING
from xmlrpc.client import Binary, ServerProxy
from xmlrpc.server import SimpleXMLRPCServer

import guidata.dataset as gds
import numpy as np
from packaging.version import Version
from qtpy import QtCore as QC
from sigima.client import utils
from sigima.objects import ImageObj, SignalObj, create_image, create_signal

import datalab
from datalab.adapters_plotpy import items_to_json, json_to_items
from datalab.config import Conf, ensure_initialized
from datalab.control.baseproxy import AbstractDLControl, BaseProxy
from datalab.env import execenv

if TYPE_CHECKING:
    from datalab.gui.main import DLMainWindow

# pylint: disable=invalid-name  # Allows short reference names like x, y, ...
# pylint: disable=duplicate-code


def remote_call(func: Callable) -> object:
    """Decorator for method calling DataLab main window remotely"""

    @functools.wraps(func)
    def method_wrapper(*args, **kwargs):
        """Decorator wrapper function"""
        self: RemoteServer = args[0]  # extracting 'self' from method arguments
        self.is_ready = False
        self.exception = None
        self.result = None
        output = func(*args, **kwargs)
        while not self.is_ready:
            QC.QCoreApplication.processEvents()
            time.sleep(0.05)
        # Check if an exception was raised and stored by the slot
        if self.exception is not None:
            exc = self.exception
            self.exception = None  # Clear the exception
            raise exc
        # For methods that use signal/slot pattern (like call_method),
        # they return self.result which is set by the slot. The function
        # itself returns this value, but it's set asynchronously, so we
        # need to return the value AFTER waiting, not the initial return value.
        # Since we wait above, self.result should now be set by the slot.
        # If the function returned self.result, use the updated value.
        if output is None:
            # Return self.result which should be set by now
            return self.result
        return output

    return method_wrapper


# Note: RemoteServer can't inherit from AbstractDLControl because it is a QThread
# and most of the methods are not returning expected data types


class RemoteServer(QC.QThread):
    """XML-RPC server QThread"""

    SIG_SERVER_PORT = QC.Signal(int)
    SIG_CLOSE_APP = QC.Signal()
    SIG_RAISE_WINDOW = QC.Signal()
    SIG_ADD_OBJECT = QC.Signal(object, str, bool)
    SIG_SET_OBJECT = QC.Signal(object)
    SIG_ADD_GROUP = QC.Signal(str, str, bool)
    SIG_LOAD_FROM_FILES = QC.Signal(list, object)
    SIG_LOAD_FROM_DIRECTORY = QC.Signal(str, object)
    SIG_SELECT_OBJECTS = QC.Signal(list, str)
    SIG_SELECT_GROUPS = QC.Signal(list, str)
    SIG_SELECT_ALL_GROUPS = QC.Signal(str)
    SIG_DELETE_METADATA = QC.Signal(bool, bool)
    SIG_SWITCH_TO_PANEL = QC.Signal(str)
    SIG_TOGGLE_AUTO_REFRESH = QC.Signal(bool)
    SIG_TOGGLE_SHOW_TITLES = QC.Signal(bool)
    SIG_RESET_ALL = QC.Signal()
    SIG_REMOVE_OBJECT = QC.Signal(bool)
    SIG_SAVE_TO_H5 = QC.Signal(str)
    SIG_OPEN_H5 = QC.Signal(list, bool, bool)
    SIG_IMPORT_H5 = QC.Signal(str, bool)
    SIG_LOAD_H5_WORKSPACE = QC.Signal(list, bool)
    SIG_SAVE_H5_WORKSPACE = QC.Signal(str)
    SIG_CALC = QC.Signal(str, object)
    SIG_RUN_MACRO = QC.Signal(str)
    SIG_STOP_MACRO = QC.Signal(str)
    SIG_IMPORT_MACRO_FROM_FILE = QC.Signal(str)
    SIG_CALL_METHOD = QC.Signal(str, list, object, dict)

    def __init__(self, win: DLMainWindow) -> None:
        QC.QThread.__init__(self)
        self.port: int = None
        self.is_ready = True
        self.server: SimpleXMLRPCServer | None = None
        self.win = win
        self.result = None
        self.exception = None
        self.__window_ready = threading.Event()
        win.SIG_READY.connect(self.datalab_is_ready)
        win.SIG_CLOSING.connect(self.shutdown_server)
        self.SIG_CLOSE_APP.connect(win.close)
        self.SIG_RAISE_WINDOW.connect(win.raise_window)
        for signal, command in (
            (self.SIG_ADD_OBJECT, win.add_object),
            (self.SIG_SET_OBJECT, win.set_object),
            (self.SIG_LOAD_FROM_FILES, win.load_from_files),
            (self.SIG_LOAD_FROM_DIRECTORY, win.load_from_directory),
            (self.SIG_SELECT_OBJECTS, win.select_objects),
            (self.SIG_SELECT_GROUPS, win.select_groups),
            (self.SIG_SELECT_ALL_GROUPS, functools.partial(win.select_groups, None)),
            (self.SIG_DELETE_METADATA, win.delete_metadata),
            (self.SIG_SWITCH_TO_PANEL, win.set_current_panel),
            (self.SIG_TOGGLE_AUTO_REFRESH, win.toggle_auto_refresh),
            (self.SIG_TOGGLE_SHOW_TITLES, win.toggle_show_titles),
            (self.SIG_RESET_ALL, win.reset_all),
            (self.SIG_REMOVE_OBJECT, win.remove_object),
            (self.SIG_SAVE_TO_H5, win.save_to_h5_file),
            (self.SIG_OPEN_H5, win.open_h5_files),
            (self.SIG_IMPORT_H5, win.import_h5_file),
            (self.SIG_LOAD_H5_WORKSPACE, win.load_h5_workspace),
            (self.SIG_SAVE_H5_WORKSPACE, win.save_h5_workspace),
            (self.SIG_CALC, win.calc),
            (self.SIG_RUN_MACRO, win.run_macro),
            (self.SIG_STOP_MACRO, win.stop_macro),
            (self.SIG_IMPORT_MACRO_FROM_FILE, win.import_macro_from_file),
        ):
            signal.connect(functools.partial(win.run_remote_command, command))
        self.SIG_ADD_GROUP.connect(
            functools.partial(win.run_remote_command, win.add_group, return_result=True)
        )
        self.SIG_CALL_METHOD.connect(win.call_method_slot)

    def serve(self) -> None:
        """Start server and serve forever"""
        with SimpleXMLRPCServer(
            ("127.0.0.1", execenv.xmlrpcport or 0),
            logRequests=False,
            allow_none=True,
        ) as server:
            self.server = server
            server.register_introspection_functions()
            self.register_functions(server)
            self.port = server.server_address[1]
            self.notify_port(self.port)
            # Clients may already connect: their requests wait for the main window
            self.__window_ready.wait()
            with execenv.context(xmlrpcport=self.port):
                server.serve_forever()

    def notify_window_ready(self) -> None:
        """Notify that the main window is fully set up.

        Requests are processed from then on: processing them earlier would run
        commands on a partially built main window.
        """
        self.__window_ready.set()

    def shutdown_server(self) -> None:
        """Shutdown server"""
        # A server still waiting for the main window must be able to stop
        self.__window_ready.set()
        # Release the remote call waiting for DataLab to be ready, if any (e.g. the
        # one closing DataLab): the main window, blocked below until the request is
        # done, could not signal it, hence a deadlock
        self.is_ready = True
        if self.server is not None:
            self.server.shutdown()
            self.server = None

    def notify_port(self, port: int) -> None:
        """Notify automatically attributed port.

        This method is called after the server port has been automatically
        attributed. It notifies the port number to the main window.

        Args:
            port: Server port number
        """
        self.SIG_SERVER_PORT.emit(port)

    @classmethod
    def check_remote_functions(cls) -> None:
        """Check if all AbstractDLControl methods are implemented in RemoteServer"""
        mlist = []
        for method in AbstractDLControl.get_public_methods():
            if not hasattr(cls, method):
                mlist.append(method)
        if mlist:
            raise RuntimeError(f"{cls} is missing some methods: {','.join(mlist)}")

    def register_functions(self, server: SimpleXMLRPCServer) -> None:
        """Register functions"""
        for name in AbstractDLControl.get_public_methods():
            server.register_function(getattr(self, name))

    def run(self) -> None:
        """Thread execution method"""
        if "coverage" in sys.modules:
            # The following is required to make coverage work with threading
            # pylint: disable=protected-access
            sys.settrace(threading._trace_hook)
        self.serve()

    def datalab_is_ready(self) -> None:
        """Called when DataLab is ready to process new requests"""
        self.is_ready = True

    @staticmethod
    def get_version() -> str:
        """Return DataLab public version"""
        return datalab.__version__

    def close_application(self) -> None:
        """Close DataLab application"""
        self.SIG_CLOSE_APP.emit()

    def raise_window(self) -> None:
        """Raise DataLab window"""
        self.SIG_RAISE_WINDOW.emit()

    @remote_call
    def get_current_panel(self) -> str:
        """Return current panel name.

        Returns:
            Panel name (valid values: 'signal', 'image', 'macro')
        """
        return self.win.get_current_panel()

    @remote_call
    def set_current_panel(self, panel: str) -> None:
        """Switch to panel.

        Args:
            panel: Panel name (valid values: 'signal', 'image', 'macro')
        """
        self.SIG_SWITCH_TO_PANEL.emit(panel)

    @remote_call
    def toggle_auto_refresh(self, state: bool) -> None:
        """Toggle auto refresh state.

        Args:
            state: True to enable auto refresh, False to disable it
        """
        self.SIG_TOGGLE_AUTO_REFRESH.emit(state)

    @remote_call
    def toggle_show_titles(self, state: bool) -> None:
        """Toggle show titles state.

        Args:
            state: True to enable show titles, False to disable it
        """
        self.SIG_TOGGLE_SHOW_TITLES.emit(state)

    @remote_call
    def reset_all(self) -> None:
        """Reset all application data"""
        self.SIG_RESET_ALL.emit()

    @remote_call
    def remove_object(self, force: bool = False) -> None:
        """Remove current object from current panel.

        Args:
            force: if True, remove object without confirmation. Defaults to False.
        """
        self.SIG_REMOVE_OBJECT.emit(force)

    @remote_call
    def save_to_h5_file(self, filename: str) -> None:
        """Save to a DataLab HDF5 file.

        Args:
            filename: HDF5 file name (with extension .h5)
        """
        self.SIG_SAVE_TO_H5.emit(filename)

    @remote_call
    def open_h5_files(
        self,
        h5files: list[str] | None = None,
        import_all: bool | None = None,
        reset_all: bool | None = None,
    ) -> None:
        """Open a DataLab HDF5 file or import from any other HDF5 file.

        Args:
            h5files: HDF5 file names. Defaults to None.
            import_all: Import all objects from HDF5 file. Defaults to None.
            reset_all: Reset all application data. Defaults to None.
        """
        import_all = True if import_all is None else import_all
        reset_all = False if reset_all is None else reset_all
        self.SIG_OPEN_H5.emit(h5files, import_all, reset_all)

    @remote_call
    def import_h5_file(self, filename: str, reset_all: bool | None = None) -> None:
        """Open DataLab HDF5 browser to Import HDF5 file.

        Args:
            filename: HDF5 file name
            reset_all: Reset all application data. Defaults to None.
        """
        reset_all = False if reset_all is None else reset_all
        self.SIG_IMPORT_H5.emit(filename, reset_all)

    @remote_call
    def load_h5_workspace(self, h5files: list[str], reset_all: bool = False) -> None:
        """Load native DataLab HDF5 workspace files without any GUI elements.

        This method can be safely called from scripts as it does not create
        any Qt widgets, dialogs, or progress bars.

        Args:
            h5files: List of native DataLab HDF5 filenames
            reset_all: Reset all application data before importing. Defaults to False.

        Raises:
            ValueError: If a file is not a valid native DataLab HDF5 file
        """
        self.SIG_LOAD_H5_WORKSPACE.emit(h5files, reset_all)

    @remote_call
    def save_h5_workspace(self, filename: str) -> None:
        """Save current workspace to a native DataLab HDF5 file without GUI elements.

        This method can be safely called from scripts as it does not create
        any Qt widgets, dialogs, or progress bars.

        Args:
            filename: HDF5 filename to save to

        Raises:
            IOError: If file cannot be saved
        """
        self.SIG_SAVE_H5_WORKSPACE.emit(filename)

    @remote_call
    def export_capsule(
        self,
        filename: str,
        name: str | None = None,
        description: str | None = None,
        as_revision: bool = True,
        workspace_ref: str | None = None,
        workspace_filename: str | None = None,
        attachments: list[str] | None = None,
    ) -> str:
        """Export the workspace as a capsule (workspace and its provenance).

        Args:
            filename: Capsule file name (``.dlcapsule``).
            name: Capsule name.
            description: Capsule description.
            as_revision: When the workspace was opened from a capsule, name that
             capsule as the parent revision. Defaults to True.
            workspace_ref: Absolute IRI where the workspace will be published.
            workspace_filename: File name of the workspace published at
             *workspace_ref*.
            attachments: Light files declared in the capsule.

        Returns:
            Manifest fingerprint of the capsule.
        """
        self.result = None
        kwargs = {
            "name": name,
            "description": description,
            "as_revision": as_revision,
            "workspace_ref": workspace_ref,
            "workspace_filename": workspace_filename,
            "attachments": attachments,
        }
        # The call-method slot returns the result and the exception, if any
        self.SIG_CALL_METHOD.emit("export_capsule", [filename], None, kwargs)
        return self.result

    @remote_call
    def open_capsule(self, filename: str, workspace: str | None = None) -> None:
        """Open a capsule as the workspace, replacing the current one.

        Args:
            filename: Capsule file name (``.dlcapsule``).
            workspace: Workspace file of a capsule that references its workspace.
        """
        self.result = None
        self.SIG_CALL_METHOD.emit(
            "open_capsule", [filename], None, {"workspace": workspace}
        )

    @remote_call
    def load_from_files(
        self, filenames: list[str], param_data: list[str] | None = None
    ) -> None:
        """Open objects from files in current panel (signals/images).

        Args:
            filenames: list of file names
            param_data: Optional serialized format-specific import parameters
             applied to every file requiring them. Defaults to None.
        """
        param = None if param_data is None else utils.rpcjson_to_dataset(param_data)
        self.SIG_LOAD_FROM_FILES.emit(filenames, param)

    @remote_call
    def load_from_directory(
        self, path: str, param_data: list[str] | None = None
    ) -> None:
        """Open objects from directory in current panel (signals/images).

        Args:
            path: directory path
            param_data: Optional serialized format-specific import parameters
             applied to every file requiring them. Defaults to None.
        """
        param = None if param_data is None else utils.rpcjson_to_dataset(param_data)
        self.SIG_LOAD_FROM_DIRECTORY.emit(path, param)

    @remote_call
    def add_signal(
        self,
        title: str,
        xbinary: Binary,
        ybinary: Binary,
        xunit: str = "",
        yunit: str = "",
        xlabel: str = "",
        ylabel: str = "",
        group_id: str = "",
        set_current: bool = True,
    ) -> bool:  # pylint: disable=too-many-arguments
        """Add signal data to DataLab.

        Args:
            title: Signal title
            xbinary: X data
            ybinary: Y data
            xunit: X unit. Defaults to ""
            yunit: Y unit. Defaults to ""
            xlabel: X label. Defaults to ""
            ylabel: Y label. Defaults to ""
            group_id: group id in which to add the signal. Defaults to ""
            set_current: if True, set the added signal as current

        Returns:
            True if successful
        """
        xdata = utils.rpcbinary_to_array(xbinary)
        ydata = utils.rpcbinary_to_array(ybinary)
        signal = create_signal(title, xdata, ydata)
        signal.xunit = xunit or ""  # In case xunit is None
        signal.yunit = yunit or ""  # In case yunit is None
        signal.xlabel = xlabel or ""  # In case xlabel is None
        signal.ylabel = ylabel or ""  # In case ylabel is None
        self.SIG_ADD_OBJECT.emit(signal, group_id, set_current)
        return True

    @remote_call
    def add_image(
        self,
        title: str,
        zbinary: Binary,
        xunit: str = "",
        yunit: str = "",
        zunit: str = "",
        xlabel: str = "",
        ylabel: str = "",
        zlabel: str = "",
        group_id: str = "",
        set_current: bool = True,
    ) -> bool:  # pylint: disable=too-many-arguments
        """Add image data to DataLab.

        Args:
            title: Image title
            zbinary: Z data
            xunit: X unit. Defaults to ""
            yunit: Y unit. Defaults to ""
            zunit: Z unit. Defaults to ""
            xlabel: X label. Defaults to ""
            ylabel: Y label. Defaults to ""
            zlabel: Z label. Defaults to ""
            group_id: group id in which to add the image. Defaults to ""
            set_current: if True, set the added image as current

        Returns:
            True if successful
        """
        data = utils.rpcbinary_to_array(zbinary)
        image = create_image(title, data)
        image.xunit = xunit or ""  # In case xunit is None
        image.yunit = yunit or ""  # In case yunit is None
        image.zunit = zunit or ""  # In case zunit is None
        image.xlabel = xlabel or ""  # In case xlabel is None
        image.ylabel = ylabel or ""  # In case ylabel is None
        image.zlabel = zlabel or ""  # In case zlabel is None
        self.SIG_ADD_OBJECT.emit(image, group_id, set_current)
        return True

    @remote_call
    def add_object(
        self, obj_data: list[str], group_id: str = "", set_current: bool = True
    ) -> bool:
        """Add object to DataLab.

        Args:
            obj_data: Object data
            group_id: Group id in which to add the object. Defaults to ""
            set_current: if True, set the added object as current

        Returns:
            True if successful
        """
        obj = utils.rpcjson_to_dataset(obj_data)
        self.SIG_ADD_OBJECT.emit(obj, group_id, set_current)
        return True

    @remote_call
    def set_object(self, obj_data: list[str]) -> bool:
        """Set object data in DataLab.

        Update an existing object in DataLab with new data from ``obj_data``.
        The object is identified by its UUID.

        Args:
            obj_data: Object data (RPC-JSON serialized)

        Returns:
            True if successful

        Raises:
            KeyError: if no object with matching UUID is found
        """
        obj = utils.rpcjson_to_dataset(obj_data)
        self.SIG_SET_OBJECT.emit(obj)
        return True

    @remote_call
    def get_sel_object_uuids(self, include_groups: bool = False) -> list[str]:
        """Return selected objects uuids.

        Args:
            include_groups: If True, also return objects from selected groups.

        Returns:
            List of selected objects uuids.
        """
        return self.win.get_sel_object_uuids(include_groups)

    @remote_call
    def get_current_object_uuid(self) -> str | None:
        """Return current object uuid in current panel.

        Returns:
            UUID of the current object, or None if no object is current.
        """
        return self.win.get_current_object_uuid()

    @remote_call
    def add_group(
        self, title: str, panel: str | None = None, select: bool = False
    ) -> str:
        """Add group to DataLab.

        Args:
            title: Group title
            panel: Panel name (valid values: "signal", "image"). Defaults to None.
            select: Select the group after creation. Defaults to False.

        Returns:
            UUID of the created group
        """
        self.SIG_ADD_GROUP.emit(title, panel, select)
        # The decorator waits for the main window slot, which sets the result
        return self.result

    @remote_call
    def select_objects(
        self,
        selection: list[int | str],
        panel: str | None = None,
    ) -> None:
        """Select objects in current panel.

        Args:
            selection: List of object numbers (1 to N) or uuids to select
            panel: panel name (valid values: "signal", "image").
             If None, current panel is used. Defaults to None.
        """
        self.SIG_SELECT_OBJECTS.emit(selection, panel)

    @remote_call
    def select_groups(
        self, selection: list[int | str] | None = None, panel: str | None = None
    ) -> None:
        """Select groups in current panel.

        Args:
            selection: List of group numbers (1 to N), or list of group uuids,
             or None to select all groups. Defaults to None.
            panel: panel name (valid values: "signal", "image").
             If None, current panel is used. Defaults to None.
        """
        if selection is None:
            self.SIG_SELECT_ALL_GROUPS.emit(panel)
        else:
            self.SIG_SELECT_GROUPS.emit(selection, panel)

    @remote_call
    def delete_metadata(
        self, refresh_plot: bool = True, keep_roi: bool = False
    ) -> None:
        """Delete metadata of selected objects

        Args:
            refresh_plot: Refresh plot. Defaults to True.
            keep_roi: Keep ROI. Defaults to False.
        """
        self.SIG_DELETE_METADATA.emit(refresh_plot, keep_roi)

    @remote_call
    def calc(self, name: str, param_data: list[str] | None = None) -> bool:
        """Call computation feature ``name``

        .. note::

            This calls either the processor's ``compute_<name>`` method (if it exists),
            or the processor's ``<name>`` computation feature (if it is registered,
            using the ``run_feature`` method).
            It looks for the function in all panels, starting with the current one.

        Args:
            name: Compute function name
            param_data: Compute function parameters. Defaults to None.

        Returns:
            True if successful, False otherwise
        """
        if param_data is None:
            param = None
        else:
            param = utils.rpcjson_to_dataset(param_data)
        self.SIG_CALC.emit(name, param)
        return True

    @remote_call
    def get_group_titles_with_object_info(
        self,
    ) -> tuple[list[str], list[list[str]], list[list[str]]]:
        """Return groups titles and lists of inner objects uuids and titles.

        Returns:
            Groups titles, lists of inner objects uuids and titles
        """
        return self.win.get_group_titles_with_object_info()

    @remote_call
    def get_object_titles(self, panel: str | None = None) -> list[str]:
        """Get object (signal/image) list for current panel.
        Objects are sorted by group number and object index in group.

        Args:
            panel: panel name (valid values: "signal", "image", "macro").
             If None, current data panel is used (i.e. signal or image panel).

        Returns:
            List of object titles
        """
        return self.win.get_object_titles(panel)

    @remote_call
    def get_object(
        self,
        nb_id_title: int | str | None = None,
        panel: str | None = None,
    ) -> list[str]:
        """Get object (signal/image) from index.

        Args:
            nb_id_title: Object number (as shown in the signal and image lists),
             object UUID or ``#UUID8`` reference, or object title. Defaults to
             None (current object).
            panel: Panel name. Defaults to None (current panel).

        Returns:
            Object

        Raises:
            KeyError: if object not found
        """
        obj = self.win.get_object(nb_id_title, panel)
        if obj is None:
            return None
        return utils.dataset_to_rpcjson(obj)

    @remote_call
    def get_object_uuids(
        self, panel: str | None = None, group: int | str | None = None
    ) -> list[str]:
        """Get object (signal/image) uuid list for current panel.
        Objects are sorted by group number and object index in group.

        Args:
            panel: panel name (valid values: "signal", "image").
             If None, current panel is used.
            group: Group number, or group id, or group title.
             Defaults to None (all groups).

        Returns:
            Object uuids
        """
        return self.win.get_object_uuids(panel, group)

    @remote_call
    def get_object_shapes(
        self,
        nb_id_title: int | str | None = None,
        panel: str | None = None,
    ) -> list:
        """Get plot item shapes associated to object (signal/image).

        Args:
            nb_id_title: Object number (as shown in the signal and image lists),
             object UUID or ``#UUID8`` reference, or object title. Defaults to
             None (current object).
            panel: Panel name. Defaults to None (current panel).

        Returns:
            List of plot item shapes
        """
        items = self.win.get_object_shapes(nb_id_title, panel)
        return items_to_json(items)

    @remote_call
    def add_annotations_from_items(
        self, items_json: str, refresh_plot: bool = True, panel: str | None = None
    ) -> None:
        """Add object annotations (annotation plot items).

        Args:
            items_json: JSON string of annotation items
            refresh_plot: refresh plot. Defaults to True.
            panel: panel name (valid values: "signal", "image").
             If None, current panel is used.
        """
        items = json_to_items(items_json)
        if items:
            self.win.add_annotations_from_items(items, refresh_plot, panel)

    @remote_call
    def add_label_with_title(
        self, title: str | None = None, panel: str | None = None
    ) -> None:
        """Add a label with object title on the associated plot

        Args:
            title: Label title. Defaults to None.
             If None, the title is the object title.
            panel: panel name (valid values: "signal", "image").
             If None, current panel is used.
        """
        self.win.add_label_with_title(title, panel)

    @remote_call
    def run_macro(self, number_or_title: int | str | None = None) -> None:
        """Run macro.

        Args:
            number: Number of the macro (starting at 1). Defaults to None (run
             current macro, or does nothing if there is no macro).
        """
        self.SIG_RUN_MACRO.emit(number_or_title)

    @remote_call
    def stop_macro(self, number_or_title: int | str | None = None) -> None:
        """Stop macro.

        Args:
            number: Number of the macro (starting at 1). Defaults to None (stop
             current macro, or does nothing if there is no macro).
        """
        self.SIG_STOP_MACRO.emit(number_or_title)

    @remote_call
    def import_macro_from_file(self, filename: str) -> None:
        """Import macro from file

        Args:
            filename: Filename.
        """
        self.SIG_IMPORT_MACRO_FROM_FILE.emit(filename)

    @remote_call
    def call_method(
        self,
        method_name: str,
        call_params: dict,
    ):
        """Call a public method on a panel or main window.

        Method resolution order when panel is None:
        1. Try main window (DLMainWindow)
        2. If not found, try current panel (BaseDataPanel)

        Args:
            method_name: Name of the method to call
            call_params: Dictionary with keys 'args' (list), 'panel' (str|None),
             'kwargs' (dict). Defaults to empty for missing keys.

        Returns:
            The return value of the called method

        Raises:
            AttributeError: If the method does not exist or is not public
            ValueError: If the panel name is invalid

        """
        args = call_params.get("args", [])
        panel = call_params.get("panel")
        kwargs = call_params.get("kwargs", {})
        self.result = None  # Initialize result
        self.SIG_CALL_METHOD.emit(method_name, args, panel, kwargs)
        # The decorator waits for is_ready, then this returns self.result
        # which was set by call_method_slot
        return self.result

    # =========================================================================
    # Web API control methods
    # =========================================================================

    @remote_call
    def start_webapi_server(
        self,
        host: str | None = None,
        port: int | None = None,
    ) -> dict:
        """Start the Web API server.

        Args:
            host: Host address to bind to. Defaults to "127.0.0.1".
            port: Port number. Defaults to auto-detect available port.

        Returns:
            Dictionary with "url" and "token" keys.

        Raises:
            RuntimeError: If Web API dependencies not installed or server
             already running.
        """
        # The server and its workspace adapter must be created in the GUI thread:
        # created in this thread, which has no event loop, the adapter would never
        # run the requests it receives (see DataLab Issue #403)
        self.result = None
        self.SIG_CALL_METHOD.emit("start_webapi_server", [host, port], None, {})
        return self.result

    @remote_call
    def stop_webapi_server(self) -> None:
        """Stop the Web API server."""
        self.result = None
        self.SIG_CALL_METHOD.emit("stop_webapi_server", [], None, {})

    @remote_call
    def get_webapi_status(self) -> dict:
        """Get Web API server status.

        Returns:
            Dictionary with "running", "url", "token" and "available" keys.
        """
        self.result = None
        self.SIG_CALL_METHOD.emit("get_webapi_status", [], None, {})
        return self.result


RemoteServer.check_remote_functions()


# === Python 2.7 client side:
#
# # See doc/remotecontrol_py27.py for an almost complete Python 2.7
# # implementation of RemoteClient class
#
# import io
# from xmlrpclib import ServerProxy, Binary
# import numpy as np
# def array_to_binary(data):
#     """Convert NumPy array to XML-RPC Binary object, with shape and dtype"""
#     dbytes = io.BytesIO()
#     np.save(dbytes, data, allow_pickle=False)
#     return Binary(dbytes.getvalue())
# s = ServerProxy("http://127.0.0.1:8000")
# data = np.array([[3, 4, 5], [7, 8, 0]], dtype=np.uint16)
# s.add_image("toto", array_to_binary(data))


def get_datalab_xmlrpc_port() -> str:
    """Return DataLab current XML-RPC port

    Returns:
        XML-RPC port

    Raises:
        ConnectionRefusedError: DataLab has not yet been executed
    """
    #  The following is valid when using Python 3.10+ with DataLab
    #  installed on the client side. In any other situation, please use the
    #  ``get_datalab_xmlrpc_port`` function from doc/remotecontrol_py27.py.
    ensure_initialized(load_user_config=True)
    try:
        return Conf.rpc_server_port.get()
    except RuntimeError as exc:
        raise ConnectionRefusedError("DataLab has not yet been executed") from exc


class RemoteClient(BaseProxy):
    """Object representing a proxy/client to DataLab XML-RPC server.
    This object is used to call DataLab functions from a Python script.

    Examples:
        Here is a simple example of how to use RemoteClient in a Python script
        or in a Jupyter notebook:

        >>> from datalab.control.remote import RemoteClient
        >>> proxy = RemoteClient()
        >>> proxy.connect()
        Connecting to DataLab XML-RPC server...OK (port: 28867)
        >>> proxy.get_version()
        '1.0.0'
        >>> proxy.add_signal("toto", np.array([1., 2., 3.]), np.array([4., 5., -1.]))
        True
        >>> proxy.get_object_titles()
        ['toto']
        >>> proxy["toto"]
        <sigima.objects.signal.SignalObj at 0x7f7f1c0b4a90>
        >>> proxy[1]
        <sigima.objects.signal.SignalObj at 0x7f7f1c0b4a90>
        >>> proxy[1].data
        array([1., 2., 3.])
    """

    def __init__(self) -> None:
        super().__init__()
        self.port: str | None = None
        self._datalab: ServerProxy

    def set_port(self, port: str | None = None) -> None:
        """Set XML-RPC port to connect to.

        Args:
            port: XML-RPC port to connect to. If None, the port is automatically
             retrieved from DataLab configuration.
        """
        execenv.print(f"Setting XML-RPC port... [input:{port}] ", end="")
        port_str = ""
        if port is None:
            port = execenv.xmlrpcport
            port_str = f"→[execenv.xmlrpcport:{port}] "
            if port is None:
                port = get_datalab_xmlrpc_port()
                port_str = f"→[Conf.rpc_server_port:{port}] "
        execenv.print(port_str, end="")
        self.port = port
        if port is None:
            execenv.print("KO")
            raise ConnectionRefusedError("DataLab XML-RPC port is not set")
        execenv.print("OK")

    def __connect_to_server(self) -> None:
        """Connect to DataLab XML-RPC server.

        Args:
            port: XML-RPC port to connect to.

        Raises:
            ConnectionRefusedError: DataLab is currently not running
        """
        self._datalab = ServerProxy(f"http://127.0.0.1:{self.port}", allow_none=True)
        try:
            version = self.get_version()
        except ConnectionRefusedError as exc:
            raise ConnectionRefusedError("DataLab is currently not running") from exc
        # If DataLab version is not compatible with this client, show a warning
        server_ver = Version(version)
        client_ver = Version(datalab.__version__)
        if server_ver < client_ver:
            warnings.warn(
                f"DataLab server version ({server_ver}) may not be fully compatible "
                f"with this DataLab client version ({client_ver}).\n"
                f"Please upgrade the server to {client_ver} or higher."
            )

    def connect(
        self,
        port: str | None = None,
        timeout: float | None = None,
        retries: int | None = None,
    ) -> None:
        """Try to connect to DataLab XML-RPC server.

        Args:
            port: XML-RPC port to connect to. If not specified,
             the port is automatically retrieved from DataLab configuration.
            timeout: Maximum time to wait for connection in seconds. Defaults to 5.0.
             This is the total maximum wait time, not per retry.
            retries: Number of retries. Defaults to 10. This parameter is deprecated
             and will be removed in a future version (kept for backward compatibility).

        Raises:
            ConnectionRefusedError: Unable to connect to DataLab
            ValueError: Invalid timeout (must be >= 0.0)
            ValueError: Invalid number of retries (must be >= 1)
        """
        timeout = 5.0 if timeout is None else timeout
        retries = 10 if retries is None else retries  # Kept for backward compatibility
        if timeout < 0.0:
            raise ValueError("timeout must be >= 0.0")
        if retries < 1:
            raise ValueError("retries must be >= 1")

        execenv.print(f"Connecting to DataLab XML-RPC server... [port:{port}] ", end="")

        # Use exponential backoff for more efficient retrying
        start_time = time.time()
        poll_interval = 0.1  # Start with 100ms
        max_poll_interval = 1.0  # Cap at 1 second

        while True:
            try:
                # Try to set the port - this may fail if DataLab hasn't written its
                # config file yet, so we retry it in the loop
                self.set_port(port)
                self.__connect_to_server()
                elapsed = time.time() - start_time
                execenv.print(f"OK (port: {self.port}, connected in {elapsed:.1f}s)")
                return
            except (ConnectionRefusedError, OSError) as exc:
                # Catch both ConnectionRefusedError and OSError (includes socket errors)
                elapsed = time.time() - start_time
                if elapsed >= timeout:
                    execenv.print("KO")
                    raise ConnectionRefusedError(
                        f"Unable to connect to DataLab after {elapsed:.1f}s"
                    ) from exc
                # Wait before next retry with exponential backoff
                time.sleep(poll_interval)
                poll_interval = min(poll_interval * 1.5, max_poll_interval)

    def disconnect(self) -> None:
        """Disconnect from DataLab XML-RPC server."""
        # This is not mandatory with XML-RPC, but if we change protocol in the
        # future, it may be useful to have a disconnect method.
        self._datalab = None

    def is_connected(self) -> bool:
        """Return True if connected to DataLab XML-RPC server."""
        if self._datalab is not None:
            try:
                self.get_version()
                return True
            except ConnectionRefusedError:
                self._datalab = None
        return False

    def get_method_list(self) -> list[str]:
        """Return list of available methods."""
        return self._datalab.system.listMethods()

    # === Following methods should match the register functions in XML-RPC server

    def add_signal(
        self,
        title: str,
        xdata: np.ndarray,
        ydata: np.ndarray,
        xunit: str = "",
        yunit: str = "",
        xlabel: str = "",
        ylabel: str = "",
        group_id: str = "",
        set_current: bool = True,
    ) -> bool:  # pylint: disable=too-many-arguments
        """Add signal data to DataLab.

        Args:
            title: Signal title
            xdata: X data
            ydata: Y data
            xunit: X unit. Defaults to ""
            yunit: Y unit. Defaults to ""
            xlabel: X label. Defaults to ""
            ylabel: Y label. Defaults to ""
            group_id: group id in which to add the signal. Defaults to ""
            set_current: if True, set the added signal as current

        Returns:
            True if signal was added successfully, False otherwise

        Raises:
            ValueError: Invalid xdata dtype
            ValueError: Invalid ydata dtype
        """
        obj = SignalObj()
        obj.set_xydata(xdata, ydata)
        obj.check_data()
        xbinary = utils.array_to_rpcbinary(xdata)
        ybinary = utils.array_to_rpcbinary(ydata)
        return self._datalab.add_signal(
            title, xbinary, ybinary, xunit, yunit, xlabel, ylabel, group_id, set_current
        )

    def add_image(
        self,
        title: str,
        data: np.ndarray,
        xunit: str = "",
        yunit: str = "",
        zunit: str = "",
        xlabel: str = "",
        ylabel: str = "",
        zlabel: str = "",
        group_id: str = "",
        set_current: bool = True,
    ) -> bool:  # pylint: disable=too-many-arguments
        """Add image data to DataLab.

        Args:
            title: Image title
            data: Image data
            xunit: X unit. Defaults to ""
            yunit: Y unit. Defaults to ""
            zunit: Z unit. Defaults to ""
            xlabel: X label. Defaults to ""
            ylabel: Y label. Defaults to ""
            zlabel: Z label. Defaults to ""
            group_id: group id in which to add the image. Defaults to ""
            set_current: if True, set the added image as current

        Returns:
            True if image was added successfully, False otherwise

        Raises:
            ValueError: Invalid data dtype
        """
        obj = ImageObj()
        obj.data = data
        obj.check_data()
        zbinary = utils.array_to_rpcbinary(data)
        return self._datalab.add_image(
            title,
            zbinary,
            xunit,
            yunit,
            zunit,
            xlabel,
            ylabel,
            zlabel,
            group_id,
            set_current,
        )

    def add_object(
        self,
        obj: SignalObj | ImageObj,
        group_id: str = "",
        set_current: bool = True,
    ) -> None:
        """Add object to DataLab.

        Args:
            obj: Signal or image object
            group_id: group id in which to add the object. Defaults to ""
            set_current: if True, set the added object as current
        """
        obj_data = utils.dataset_to_rpcjson(obj)
        self._datalab.add_object(obj_data, group_id, set_current)

    def set_object(self, obj: SignalObj | ImageObj) -> None:
        """Set object data in DataLab.

        Update an existing object in DataLab with new data from ``obj``.
        The object is identified by its UUID (which is carried by ``obj``
        from a previous :meth:`get_object` call).

        Args:
            obj: Signal or image object (must have the same UUID as an
             existing object in DataLab)

        Raises:
            KeyError: if no object with matching UUID is found
        """
        obj_data = utils.dataset_to_rpcjson(obj)
        self._datalab.set_object(obj_data)

    def load_from_files(
        self, filenames: list[str], param: gds.DataSet | None = None
    ) -> None:
        """Open objects from files in current panel (signals/images).

        Args:
            filenames: list of file names
            param: Optional format-specific import parameters applied to every
             file requiring them, without showing any dialog (e.g.
             :class:`sigima.io.RawImageImportParam` for RAW images or
             :class:`sigima.io.ImageStackImportParam` for multi-image files).
             Defaults to None.
        """
        if param is None:
            self._datalab.load_from_files(filenames)
        else:
            self._datalab.load_from_files(filenames, utils.dataset_to_rpcjson(param))

    def load_from_directory(self, path: str, param: gds.DataSet | None = None) -> None:
        """Open objects from directory in current panel (signals/images).

        Args:
            path: directory path
            param: Optional format-specific import parameters applied to every
             file requiring them, without showing any dialog (e.g.
             :class:`sigima.io.RawImageImportParam` for RAW images or
             :class:`sigima.io.ImageStackImportParam` for multi-image files).
             Defaults to None.
        """
        if param is None:
            self._datalab.load_from_directory(path)
        else:
            self._datalab.load_from_directory(path, utils.dataset_to_rpcjson(param))

    def calc(self, name: str, param: gds.DataSet | None = None) -> None:
        """Call computation feature ``name``

        .. note::

            This calls either the processor's ``compute_<name>`` method (if it exists),
            or the processor's ``<name>`` computation feature (if it is registered,
            using the ``run_feature`` method).
            It looks for the function in all panels, starting with the current one.

        Args:
            name: Compute function name
            param: Compute function parameter. Defaults to None.

        Raises:
            ValueError: unknown function
        """
        if param is None:
            return self._datalab.calc(name)
        return self._datalab.calc(name, utils.dataset_to_rpcjson(param))

    def get_object(
        self,
        nb_id_title: int | str | None = None,
        panel: str | None = None,
    ) -> SignalObj | ImageObj:
        """Get object (signal/image) from index.

        Args:
            nb_id_title: Object number (as shown in the signal and image lists),
             object UUID or ``#UUID8`` reference, or object title. Defaults to
             None (current object).
            panel: Panel name. Defaults to None (current panel).

        Returns:
            Object

        Raises:
            KeyError: if object not found
        """
        param_data = self._datalab.get_object(nb_id_title, panel)
        if param_data is None:
            return None
        return utils.rpcjson_to_dataset(param_data)

    def get_object_shapes(
        self,
        nb_id_title: int | str | None = None,
        panel: str | None = None,
    ) -> list:
        """Get plot item shapes associated to object (signal/image).

        Args:
            nb_id_title: Object number (as shown in the signal and image lists),
             object UUID or ``#UUID8`` reference, or object title. Defaults to
             None (current object).
            panel: Panel name. Defaults to None (current panel).

        Returns:
            List of plot item shapes
        """
        items_json = self._datalab.get_object_shapes(nb_id_title, panel)
        return json_to_items(items_json)

    def add_annotations_from_items(
        self, items: list, refresh_plot: bool = True, panel: str | None = None
    ) -> None:
        """Add object annotations (annotation plot items).

        Args:
            items: annotation plot items
            refresh_plot: refresh plot. Defaults to True.
            panel: panel name (valid values: "signal", "image").
             If None, current panel is used.
        """
        items_json = items_to_json(items)
        if items_json is not None:
            self._datalab.add_annotations_from_items(items_json, refresh_plot, panel)

    def call_method(
        self,
        method_name: str,
        *args,
        panel: str | None = None,
        **kwargs,
    ):
        """Call a public method on a panel or main window.

        Method resolution order when panel is None:
        1. Try main window (DLMainWindow)
        2. If not found, try current panel (BaseDataPanel)

        Args:
            method_name: Name of the method to call
            *args: Positional arguments to pass to the method
            panel: Panel name ("signal", "image", or None for auto-detection).
             Defaults to None.
            **kwargs: Keyword arguments to pass to the method

        Returns:
            The return value of the called method

        Raises:
            AttributeError: If the method does not exist or is not public
            ValueError: If the panel name is invalid
        """
        # Convert args/kwargs to single dict for XML-RPC serialization
        # This avoids XML-RPC signature mismatch issues with default parameters
        call_params = {
            "args": list(args) if args else [],
            "panel": panel,
            "kwargs": dict(kwargs) if kwargs else {},
        }
        return self._datalab.call_method(method_name, call_params)

    # === WebAPI Server Control Methods ===

    def start_webapi_server(
        self, host: str | None = None, port: int | None = None
    ) -> dict:
        """Start the Web API server.

        Args:
            host: Host address to bind to. Defaults to "127.0.0.1".
            port: Port number. Defaults to auto-detect available port.

        Returns:
            Dictionary with "url" and "token" keys.

        Raises:
            RuntimeError: If Web API dependencies not installed or server
             already running.
        """
        return self._datalab.start_webapi_server(host, port)

    def stop_webapi_server(self) -> None:
        """Stop the Web API server."""
        return self._datalab.stop_webapi_server()

    def get_webapi_status(self) -> dict:
        """Get Web API server status.

        Returns:
            Dictionary with "running", "url", "token" and "available" keys.
        """
        return self._datalab.get_webapi_status()

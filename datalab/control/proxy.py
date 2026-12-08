# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
Proxy objects (:mod:`datalab.control.proxy`)
--------------------------------------------

The :mod:`datalab.control.proxy` module provides a way to access DataLab features from
a proxy class.

Remote proxy
^^^^^^^^^^^^

The remote proxy is used when DataLab is started from a different process than the
proxy. In this case, the proxy connects to DataLab XML-RPC server.

.. autoclass:: RemoteProxy
    :members:
    :inherited-members:

Local proxy
^^^^^^^^^^^

The local proxy is used when DataLab is started from the same process as the proxy.
In this case, the proxy is directly connected to DataLab main window instance. The
typical use case is high-level scripting.

.. autoclass:: LocalProxy
    :members:
    :inherited-members:

Proxy context manager
^^^^^^^^^^^^^^^^^^^^^

The proxy context manager is a convenient way to handle proxy creation and
destruction. It is used as follows:

.. code-block:: python

        with proxy_context("local") as proxy:
            proxy.add_signal(...)

The proxy type can be "local" or "remote". For remote proxy, the port can be
specified as "remote:port".

.. note:: The proxy context manager allows to use the proxy in various contexts
    (Python script, Jupyter notebook, etc.). It also allows to switch seamlessly
    between local and remote proxy, keeping the same code inside the context.

.. autofunction:: proxy_context

Calling processor methods using proxy objects
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

All the proxy objects provide access to the DataLab computing methods exposed by
the processor classes:

- :class:`datalab.gui.processor.signal.SignalProcessor`
- :class:`datalab.gui.processor.image.ImageProcessor`

To run a computation feature associated to a processor, you can use the
:meth:`calc` method of the proxy object:

.. code-block:: python

    # Call a method without parameter
    proxy.calc("average")

    # Call a method with parameters
    p = sigima.params.MovingAverageParam.create(n=30)
    proxy.calc("moving_average", p)

"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import guidata.dataset as gds
import numpy as np
from sigima import ImageObj, SignalObj

from datalab.config import Conf
from datalab.control.baseproxy import BaseProxy
from datalab.control.remote import RemoteClient
from datalab.utils import qthelpers as qth

if TYPE_CHECKING:
    from datalab.gui.historysession_ops import SessionBehavior
    from datalab.gui.main import DLMainWindow


@dataclass
class MultiLoadState:
    """Track a local proxy multi-object load."""

    panel: Literal["signal", "image"]
    behavior: SessionBehavior | None
    decision_applied: bool = False

    def behavior_for(self, panel: Literal["signal", "image"]) -> SessionBehavior | None:
        """Return the session behavior for an object added to ``panel``."""
        if panel != self.panel:
            raise ValueError(
                f"Cannot add a {panel} object during a {self.panel} multiload session"
            )
        return "no" if self.decision_applied else self.behavior


class RemoteProxy(RemoteClient):
    """DataLab remote proxy class.

    This class provides access to DataLab features from a proxy class. This is the
    remote version of proxy, which is used when DataLab is started from a different
    process than the proxy.

    Args:
        autoconnect: Automatically connect to DataLab XML-RPC server.

    Raises:
        ConnectionRefusedError: Unable to connect to DataLab
        ValueError: Invalid timeout (must be >= 0.0)
        ValueError: Invalid number of retries (must be >= 1)

    Examples:
        Here is a simple example of how to use RemoteProxy in a Python script
        or in a Jupyter notebook:

        >>> from datalab.control.proxy import RemoteProxy
        >>> proxy = RemoteProxy()
        Connecting to DataLab XML-RPC server...OK (port: 28867)
        >>> proxy.get_version()
        '1.0.0'
        >>> proxy.add_signal("toto", np.array([1., 2., 3.]), np.array([4., 5., -1.]))
        True
        >>> proxy.get_object_titles()
        ['toto']
        >>> proxy["toto"]  # from title
        <sigima.objects.signal.SignalObj at 0x7f7f1c0b4a90>
        >>> proxy[1]  # from number
        <sigima.objects.signal.SignalObj at 0x7f7f1c0b4a90>
        >>> proxy[1].data
        array([1., 2., 3.])
        >>> proxy.set_current_panel("image")
    """

    def __init__(self, autoconnect: bool = True) -> None:
        super().__init__()
        if autoconnect:
            self.connect()


class LocalProxy(BaseProxy):
    """DataLab local proxy class.

    This class provides access to DataLab features from a proxy class. This is the
    local version of proxy, which is used when DataLab is started from the same
    process as the proxy.

    Args:
        datalab (DLMainWindow): DLMainWindow instance.
        input_source: Source of objects added through this proxy.
    """

    def __init__(
        self,
        datalab: DLMainWindow | None = None,
        input_source: Literal["local", "plugin"] = "local",
    ) -> None:
        if input_source not in ("local", "plugin"):
            raise ValueError(f"Invalid local proxy input source: {input_source!r}")
        super().__init__(datalab)
        self.input_source = input_source
        self.multiload_state: MultiLoadState | None = None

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
        new_session_behavior: SessionBehavior | None = None,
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
            new_session_behavior: Optional history session creation policy

        Returns:
            True if signal was added successfully, False otherwise

        Raises:
            ValueError: Invalid xdata dtype
            ValueError: Invalid ydata dtype
        """
        multiload_state = self.multiload_state
        if multiload_state is None:
            behavior = new_session_behavior
            if behavior is None and self.input_source == "plugin":
                behavior = Conf.history_plugin_new_session_behavior.get()
        else:
            behavior = multiload_state.behavior_for("signal")
        added = self._datalab.add_signal(
            title,
            xdata,
            ydata,
            xunit,
            yunit,
            xlabel,
            ylabel,
            group_id,
            set_current,
            new_session_behavior=behavior,
        )
        if added and multiload_state is not None:
            multiload_state.decision_applied = True
        return added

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
        new_session_behavior: SessionBehavior | None = None,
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
            new_session_behavior: Optional history session creation policy

        Returns:
            True if image was added successfully, False otherwise

        Raises:
            ValueError: Invalid data dtype
        """
        multiload_state = self.multiload_state
        if multiload_state is None:
            behavior = new_session_behavior
            if behavior is None and self.input_source == "plugin":
                behavior = Conf.history_plugin_new_session_behavior.get()
        else:
            behavior = multiload_state.behavior_for("image")
        added = self._datalab.add_image(
            title,
            data,
            xunit,
            yunit,
            zunit,
            xlabel,
            ylabel,
            zlabel,
            group_id,
            set_current,
            new_session_behavior=behavior,
        )
        if added and multiload_state is not None:
            multiload_state.decision_applied = True
        return added

    def add_object(
        self,
        obj: SignalObj | ImageObj,
        group_id: str = "",
        set_current: bool = True,
        new_session_behavior: SessionBehavior | None = None,
    ) -> bool:
        """Add object to DataLab.

        Args:
            obj: Signal or image object
            group_id: group id in which to add the object. Defaults to ""
            set_current: if True, set the added object as current
            new_session_behavior: Optional history session creation policy

        Returns:
            True if the object was added successfully, False otherwise
        """
        multiload_state = self.multiload_state
        if multiload_state is None:
            behavior = new_session_behavior
            if behavior is None and self.input_source == "plugin":
                behavior = Conf.history_plugin_new_session_behavior.get()
        else:
            if isinstance(obj, SignalObj):
                panel = "signal"
            elif isinstance(obj, ImageObj):
                panel = "image"
            else:
                raise TypeError(f"Unsupported object type {type(obj)}")
            behavior = multiload_state.behavior_for(panel)
        added = self._datalab.add_object(
            obj, group_id, set_current, new_session_behavior=behavior
        )
        if added and multiload_state is not None:
            multiload_state.decision_applied = True
        return added

    @contextmanager
    def multiload_session(
        self,
        panel: Literal["signal", "image"],
        new_session_behavior: SessionBehavior | None = None,
    ) -> Generator[None, None, None]:
        """Apply one lazy session decision to a multi-object load.

        Args:
            panel: Target data panel ("signal" or "image")
            new_session_behavior: Optional history session creation policy

        Raises:
            ValueError: If the panel or session behavior is invalid
            RuntimeError: If another multiload session is already active
        """
        if panel not in ("signal", "image"):
            raise ValueError(f"Invalid data panel: {panel!r}")
        behavior = new_session_behavior
        if behavior is None and self.input_source == "plugin":
            behavior = Conf.history_plugin_multiload_behavior.get()
        if behavior is not None and behavior not in ("ask", "yes", "no"):
            raise ValueError(f"Invalid session behavior: {behavior!r}")
        if self.multiload_state is not None:
            raise RuntimeError("Nested multiload sessions are not supported")
        previous_state = self.multiload_state
        self.multiload_state = MultiLoadState(panel, behavior)
        try:
            yield
        finally:
            self.multiload_state = previous_state

    def calc(self, name: str, param: gds.DataSet | None = None) -> None:
        """Call computation feature ``name``

        .. note::

            This calls either the processor's ``compute_<name>`` method (if it exists),
            or the processor's ``<name>`` computation feature (if it is registered,
            using the ``run_feature`` method).
            It looks for the function in all panels, starting with the current one.

        Args:
            name: Compute function name
            param: Compute function parameter. Defaults to None

        Raises:
            ValueError: unknown function
        """
        return self._datalab.calc(name, param)

    def get_object(
        self, nb_id_title: int | str | None = None, panel: str | None = None
    ) -> SignalObj | ImageObj:
        """Get object (signal/image) from index.

        Args:
            nb_id_title: Object number (as shown in the signal and image lists),
             object UUID or ``#UUID8`` reference, or object title. Defaults to
             None (current object)
            panel: Panel name. Defaults to None (current panel)

        Returns:
            Object

        Raises:
            KeyError: if object not found
        """
        return self._datalab.get_object(nb_id_title, panel)

    def get_object_shapes(
        self,
        nb_id_title: int | str | None = None,
        panel: str | None = None,
    ) -> list:
        """Get plot item shapes associated to object (signal/image).

        Args:
            nb_id_title: Object number (as shown in the signal and image lists),
             object UUID or ``#UUID8`` reference, or object title. Defaults to
             None (current object)
            panel: Panel name. Defaults to None (current panel)

        Returns:
            List of plot item shapes
        """
        return self._datalab.get_object_shapes(nb_id_title, panel)

    def add_annotations_from_items(
        self, items: list, refresh_plot: bool = True, panel: str | None = None
    ) -> None:
        """Add object annotations (annotation plot items).

        Args:
            items: annotation plot items
            refresh_plot: refresh plot. Defaults to True
            panel: panel name (valid values: "signal", "image").
             If None, current panel is used
        """
        self._datalab.add_annotations_from_items(items, refresh_plot, panel)

    def load_h5_workspace(
        self, h5files: list[str] | str, reset_all: bool = False
    ) -> None:
        """Load HDF5 workspace files without showing file dialog.

        This method loads one or more DataLab native HDF5 files directly, bypassing
        the file dialog. It is safe to call from the internal console or any context
        where Qt dialogs would cause threading issues.

        Args:
            h5files: Path(s) to HDF5 file(s). Can be a single path string or a list
             of paths
            reset_all: If True, reset workspace before loading. Defaults to False.

        Raises:
            ValueError: if file is not a DataLab native HDF5 file
        """
        if isinstance(h5files, str):
            h5files = [h5files]
        self._datalab.load_h5_workspace(h5files, reset_all)

    def save_h5_workspace(self, filename: str) -> None:
        """Save workspace to HDF5 file without showing file dialog.

        This method saves the current workspace to a DataLab native HDF5 file
        directly, bypassing the file dialog. It is safe to call from the internal
        console or any context where Qt dialogs would cause threading issues.

        Args:
            filename: Path to the output HDF5 file
        """
        self._datalab.save_h5_workspace(filename)


@contextmanager
def proxy_context(what: str) -> Generator[LocalProxy | RemoteProxy, None, None]:
    """Context manager handling DL proxy creation and destruction.

    Args:
        what: proxy type ("local" or "remote")
         For remote proxy, the port can be specified as "remote:port"

    Yields:
        proxy
            LocalProxy if what == "local"
            RemoteProxy if what == "remote" or "remote:port"

    Example:
        with proxy_context("local") as proxy:
            proxy.add_signal(...)
    """
    assert what == "local" or what.startswith("remote"), "Invalid proxy type"
    port = None
    if ":" in what:
        port = int(what.split(":")[1].strip())
    if what == "local":
        # pylint: disable=import-outside-toplevel, cyclic-import
        from datalab.gui.main import DLMainWindow

        with qth.datalab_app_context(exec_loop=True):
            try:
                win = DLMainWindow()
                proxy = LocalProxy(win)
                win.show()
                yield proxy
            finally:
                pass
    else:
        try:
            proxy = RemoteProxy(autoconnect=False)
            proxy.connect(port)
            yield proxy
        finally:
            proxy.disconnect()

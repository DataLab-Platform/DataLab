# Copyright (c) DataLab Platform Developers, BSD 3-Clause License
# See LICENSE file for details

"""
Web API Tests - Extra Coverage
==============================

Complementary tests for the DataLab Web API targeting paths not exercised
by ``webapi_test.py``:

- NPZ serialization edge cases (``compress=False``, errors, numpy metadata
  round-trip, ``coords`` field, missing files, unsupported types).
- Routes integration tests with a richer ``MockWorkspaceAdapter`` covering
  authentication branches and all CRUD endpoints (GET/PATCH/DELETE/PUT/POST).
"""

from __future__ import annotations

import io
import json
import threading
import time
import zipfile
from collections.abc import Generator
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Union
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from guidata.qthelpers import qt_app_context
from qtpy import QtCore as QC
from qtpy import QtWidgets as QW
from sigima import ImageObj, SignalObj

from datalab.gui.processor.base import (
    PROCESSING_PARAMETERS_OPTION,
    FeatureNotFoundError,
)
from datalab.objectmodel import get_uuid
from datalab.webapi.adapter import MainThreadExecutor, WorkspaceAdapter
from datalab.webapi.routes import (
    router,
    set_adapter,
    set_auth_token,
    set_localhost_no_token,
    set_server_url,
)
from datalab.webapi.serialization import (
    _to_python_scalar,
    deserialize_object_from_npz,
    object_to_metadata,
    serialize_object_to_npz,
)

# =============================================================================
# Helpers
# =============================================================================

DataObject = Union[SignalObj, ImageObj]


@pytest.fixture(name="qt_app")
def fixture_qt_app() -> Generator[QW.QApplication, None, None]:
    """Qt application, whose thread runs the functions of the main-thread executor"""
    with qt_app_context() as qt_app:
        yield qt_app


def _make_signal(title: str = "S", n: int = 32) -> SignalObj:
    """Return a small SignalObj for tests."""
    x = np.linspace(0.0, 1.0, n)
    y = np.sin(2 * np.pi * x)
    obj = SignalObj()
    obj.set_xydata(x, y)
    obj.title = title
    return obj


def _make_image(title: str = "I", shape: tuple[int, int] = (16, 24)) -> ImageObj:
    """Return a small ImageObj for tests."""
    obj = ImageObj()
    obj.data = np.arange(shape[0] * shape[1], dtype=np.uint16).reshape(shape)
    obj.title = title
    return obj


class ObjectListModel(list):
    """Minimal object model used to exercise the real workspace adapter."""

    def remove_object(self, obj: DataObject) -> None:
        """Remove an object from the model."""
        self.remove(obj)


def make_panel(objects: list[DataObject]) -> SimpleNamespace:
    """Build the panel surface required by :class:`WorkspaceAdapter`."""
    return SimpleNamespace(
        objmodel=ObjectListModel(objects),
        plothandler=SimpleNamespace(remove_item=Mock()),
        objview=SimpleNamespace(
            remove_item=Mock(), update_tree=Mock(), select_objects=Mock()
        ),
        SIG_OBJECT_REMOVED=SimpleNamespace(emit=Mock()),
        SIG_OBJECT_MODIFIED=SimpleNamespace(emit=Mock()),
        SIG_REFRESH_PLOT=SimpleNamespace(emit=Mock()),
    )


def make_main_window(
    signalpanel: SimpleNamespace, imagepanel: SimpleNamespace
) -> SimpleNamespace:
    """Build the main window surface required by :class:`WorkspaceAdapter`."""
    return SimpleNamespace(
        signalpanel=signalpanel,
        imagepanel=imagepanel,
        remote_request_context=nullcontext,
    )


@pytest.mark.usefixtures("qt_app")
def test_workspace_adapter_resolves_uuid_and_rejects_ambiguous_titles() -> None:
    """Use stable UUIDs for mutations and reject ambiguous title lookups."""
    signal = _make_signal("Duplicate", n=10)
    image = _make_image("Duplicate")
    signal_panel = make_panel([signal])
    image_panel = make_panel([image])
    adapter = WorkspaceAdapter(make_main_window(signal_panel, image_panel))
    signal_uuid = get_uuid(signal)
    image_uuid = get_uuid(image)
    processing_parameters = {
        "func_name": "derivative",
        "pattern": "1-to-1",
        "source_uuid": signal_uuid,
    }
    signal.set_metadata_option(PROCESSING_PARAMETERS_OPTION, processing_parameters)

    assert adapter.get_object_panel(signal_uuid) == "signal"
    fetched = adapter.get_object(signal_uuid)
    assert fetched.get_metadata_option(PROCESSING_PARAMETERS_OPTION) == (
        processing_parameters
    )
    with pytest.raises(ValueError, match="ambiguous"):
        adapter.get_object_panel("Duplicate")
    with pytest.raises(ValueError, match="ambiguous"):
        adapter.select_objects(["Duplicate"])

    selected, panel_str = adapter.select_objects([image_uuid], "image")
    assert selected == [image_uuid]
    assert panel_str == "image"
    image_panel.objview.select_objects.assert_called_once_with([1])

    assert adapter.update_metadata(signal_uuid, {"title": "Renamed"}) == signal_uuid
    assert adapter.get_object(signal_uuid).title == "Renamed"
    replacement = _make_signal("Ignored payload title", n=20)
    replacement.set_metadata_option(PROCESSING_PARAMETERS_OPTION, processing_parameters)
    assert adapter.set_object(signal_uuid, replacement) == signal_uuid
    updated = adapter.get_object(signal_uuid)
    assert updated.title == "Renamed"
    assert updated.y.shape == (20,)
    assert get_uuid(updated) == signal_uuid
    assert updated.get_metadata_option(PROCESSING_PARAMETERS_OPTION) == (
        processing_parameters
    )
    assert signal_panel.SIG_OBJECT_MODIFIED.emit.call_count == 2

    adapter.remove_object(image_uuid)
    assert image not in image_panel.objmodel
    image_panel.SIG_OBJECT_REMOVED.emit.assert_called_once_with()


@pytest.mark.usefixtures("qt_app")
def test_workspace_adapter_uploaded_copy_gets_a_new_identity() -> None:
    """An object downloaded then uploaded under another name is a new object.

    Regression: the copy carried the UUID of the original object, the panel
    refused it and showed the error in a modal dialog, so that the request hung
    until the main-thread timeout (DataLab-Kernel ``rename``).
    """
    signal = _make_signal("Original", n=10)
    signal_panel = make_panel([signal])

    def add_object(obj: DataObject) -> None:
        if get_uuid(obj) in [get_uuid(other) for other in signal_panel.objmodel]:
            raise ValueError("Object already in panel")
        signal_panel.objmodel.append(obj)

    signal_panel._add_object = add_object  # pylint: disable=protected-access
    adapter = WorkspaceAdapter(make_main_window(signal_panel, make_panel([])))
    copy = adapter.get_object(get_uuid(signal))
    assert get_uuid(copy) == get_uuid(signal)
    copy.title = "Renamed"
    adapter.add_object(copy)
    assert len(signal_panel.objmodel) == 2
    assert get_uuid(signal_panel.objmodel[1]) != get_uuid(signal)
    assert get_uuid(signal) == get_uuid(signal_panel.objmodel[0])

    # Errors of the panel are raised to the caller, not shown in a dialog
    def failing_add(_obj: DataObject) -> None:
        raise ValueError("refused")

    signal_panel._add_object = failing_add  # pylint: disable=protected-access
    with pytest.raises(ValueError, match="refused"):
        adapter.add_object(_make_signal("Other"))


@pytest.mark.usefixtures("qt_app")
def test_workspace_adapter_overwrite_keeps_existing_object_if_add_fails() -> None:
    """Keep the original workspace object when adding its replacement fails."""
    original = _make_signal("Overwrite", n=10)
    original_uuid = get_uuid(original)
    original_y = original.y.copy()
    signal_panel = make_panel([original])

    def failing_add(_obj: DataObject) -> None:
        raise ValueError("simulated insertion failure")

    adapter = WorkspaceAdapter(make_main_window(signal_panel, make_panel([])))

    with pytest.raises(ValueError, match="Object 'Overwrite' already exists"):
        adapter.add_object(_make_signal("Overwrite", n=20))
    assert signal_panel.objmodel == [original]

    signal_panel._add_object = failing_add  # pylint: disable=protected-access
    with pytest.raises(ValueError, match="simulated insertion failure"):
        adapter.add_object(_make_signal("Overwrite", n=20), overwrite=True)

    assert signal_panel.objmodel == [original]
    assert adapter.find_object(original_uuid)[2] is original
    np.testing.assert_array_equal(original.y, original_y)
    signal_panel.plothandler.remove_item.assert_not_called()
    signal_panel.SIG_OBJECT_REMOVED.emit.assert_not_called()


@pytest.mark.usefixtures("qt_app")
def test_workspace_adapter_overwrite_replaces_existing_object() -> None:
    """Successfully overwrite an object with a new object identity."""
    original = _make_signal("Overwrite", n=10)
    original_uuid = get_uuid(original)
    signal_panel = make_panel([original])

    def add_object(obj: DataObject) -> None:
        signal_panel.objmodel.append(obj)

    signal_panel._add_object = add_object  # pylint: disable=protected-access
    adapter = WorkspaceAdapter(make_main_window(signal_panel, make_panel([])))

    adapter.add_object(_make_signal("Overwrite", n=20), overwrite=True)

    assert len(signal_panel.objmodel) == 1
    replacement = signal_panel.objmodel[0]
    assert replacement.title == "Overwrite"
    assert get_uuid(replacement) != original_uuid
    assert replacement.y.shape == (20,)
    assert original not in signal_panel.objmodel
    signal_panel.SIG_OBJECT_REMOVED.emit.assert_called_once_with()


@pytest.mark.usefixtures("qt_app")
@pytest.mark.parametrize("overwrite", [False, True])
def test_workspace_adapter_refuses_resident_instance(overwrite: bool) -> None:
    """Adding an instance already in the workspace changes nothing.

    Replacing an object by its own instance used to give it a new UUID, then fail
    to remove the original entry, leaving two entries for one object.
    """
    resident = _make_signal("Resident", n=10)
    resident_uuid = get_uuid(resident)
    signal_panel = make_panel([resident])
    signal_panel._add_object = Mock()  # pylint: disable=protected-access
    adapter = WorkspaceAdapter(make_main_window(signal_panel, make_panel([])))

    with pytest.raises(ValueError, match="already in the workspace"):
        adapter.add_object(resident, overwrite=overwrite)

    assert signal_panel.objmodel == [resident]
    assert get_uuid(resident) == resident_uuid
    signal_panel._add_object.assert_not_called()  # pylint: disable=protected-access
    signal_panel.SIG_OBJECT_REMOVED.emit.assert_not_called()

    # A copy of the resident object can replace it
    signal_panel._add_object = signal_panel.objmodel.append  # pylint: disable=W0212
    adapter.add_object(resident.copy(), overwrite=True)
    assert len(signal_panel.objmodel) == 1
    assert signal_panel.objmodel[0] is not resident


@pytest.mark.usefixtures("qt_app")
def test_workspace_adapter_calc_errors() -> None:
    """Only unknown computation functions are reported as such (HTTP 404).

    Computation errors, including ``ValueError`` (e.g. invalid parameters), are
    reported as computation failures (HTTP 500).
    """
    main_window = make_main_window(make_panel([]), make_panel([]))
    adapter = WorkspaceAdapter(main_window)

    def unknown_calc(name: str, *_args, **_kwargs) -> None:
        raise FeatureNotFoundError(name, message=f"Unknown computation function {name}")

    main_window.calc = unknown_calc
    with pytest.raises(FeatureNotFoundError, match="Unknown computation function"):
        adapter.calc("unknown_function")

    def failing_calc(*_args, **_kwargs) -> None:
        raise ValueError("Invalid parameter")

    main_window.calc = failing_calc
    with pytest.raises(RuntimeError, match="'derivative' failed: Invalid parameter"):
        adapter.calc("derivative")


def test_main_thread_executor_created_in_worker_thread(qt_app: QW.QApplication):
    """Functions are run by the main thread, whatever the thread of the executor.

    Regression: started by a remote client, the Web API server created its executor
    in the XML-RPC server thread, which has no event loop: requests were not run,
    and timed out after 30 seconds (see DataLab Issue #403).

    Args:
        qt_app: Qt application
    """
    executors: list[MainThreadExecutor] = []
    created = threading.Event()
    release = threading.Event()

    def create_executor() -> None:
        """Create the executor in a thread without event loop, kept alive"""
        executors.append(MainThreadExecutor())
        created.set()
        release.wait(20.0)

    creator = threading.Thread(target=create_executor, daemon=True)
    creator.start()
    try:
        assert created.wait(10.0)
        executor = executors[0]
        main_thread = qt_app.thread()
        assert executor.thread() == main_thread

        results: dict[str, object] = {}

        def request() -> None:
            """Run a function on the main thread, as a Web API request"""
            try:
                results["value"] = executor.run_on_main_thread(
                    lambda: QC.QThread.currentThread() == main_thread
                )
            except Exception as exc:  # pylint: disable=broad-exception-caught
                results["error"] = exc

        caller = threading.Thread(target=request, daemon=True)
        caller.start()
        deadline = time.monotonic() + 10.0
        while caller.is_alive() and time.monotonic() < deadline:
            QC.QCoreApplication.processEvents()
            time.sleep(0.01)
        assert not caller.is_alive(), "Function not run by the main thread"
        assert results == {"value": True}
    finally:
        release.set()
        creator.join(10.0)


# =============================================================================
# Serialization helpers — _to_python_scalar
# =============================================================================


class TestToPythonScalar:
    """Tests for the ``_to_python_scalar`` private helper."""

    def test_numpy_integer(self) -> None:
        """NumPy integer scalars are converted to ``int``."""
        result = _to_python_scalar(np.int64(7))
        assert result == 7
        assert result.__class__ is int

    def test_numpy_floating(self) -> None:
        """NumPy floating scalars are converted to ``float``."""
        result = _to_python_scalar(np.float32(1.5))
        assert result == pytest.approx(1.5)
        assert result.__class__ is float

    def test_numpy_bool(self) -> None:
        """NumPy boolean scalars are converted to ``bool``."""
        result = _to_python_scalar(np.bool_(True))
        assert result is True
        assert result.__class__ is bool

    def test_passthrough(self) -> None:
        """Native Python values are returned unchanged."""
        assert _to_python_scalar("hello") == "hello"
        assert _to_python_scalar(None) is None
        assert _to_python_scalar(3.14) == pytest.approx(3.14)


# =============================================================================
# Serialization end-to-end edge cases
# =============================================================================


class TestSerializationEdgeCases:
    """Edge cases for ``serialize_object_to_npz`` / ``deserialize_object_from_npz``."""

    def test_signal_compress_false(self) -> None:
        """``compress=False`` keeps the inner ``y.npy`` uncompressed."""
        obj = _make_signal()
        data = serialize_object_to_npz(obj, compress=False)
        # Inspect ZIP compression mode of an inner entry
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            info = zf.getinfo("y.npy")
            assert info.compress_type == zipfile.ZIP_STORED
        result = deserialize_object_from_npz(data)
        np.testing.assert_array_equal(result.y, obj.y)

    def test_image_compress_false(self) -> None:
        """``compress=False`` keeps the inner ``data.npy`` uncompressed."""
        obj = _make_image()
        data = serialize_object_to_npz(obj, compress=False)
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            info = zf.getinfo("data.npy")
            assert info.compress_type == zipfile.ZIP_STORED
        result = deserialize_object_from_npz(data)
        np.testing.assert_array_equal(result.data, obj.data)

    def test_unsupported_object_type_raises(self) -> None:
        """Serialising an unsupported object raises ``TypeError``."""

        class NotASupportedObj:  # pylint: disable=too-few-public-methods
            """Dummy class that is neither SignalObj nor ImageObj."""

        with pytest.raises(TypeError, match="Unsupported object type"):
            serialize_object_to_npz(NotASupportedObj())  # type: ignore[arg-type]

    def test_object_to_metadata_unsupported_type(self) -> None:
        """``object_to_metadata`` rejects unsupported object types."""

        class NotASupportedObj:  # pylint: disable=too-few-public-methods
            """Dummy class."""

        with pytest.raises(TypeError, match="Unsupported object type"):
            object_to_metadata(NotASupportedObj(), "x")  # type: ignore[arg-type]

    def test_deserialize_missing_metadata_raises(self) -> None:
        """NPZ archive without ``metadata.json`` raises ``ValueError``."""
        # NPZ archive without metadata.json
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("x.npy", b"junk")
        with pytest.raises(ValueError, match="missing metadata.json"):
            deserialize_object_from_npz(buf.getvalue())

    def test_deserialize_unknown_type_raises(self) -> None:
        """An unknown ``type`` field in metadata raises ``ValueError``."""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("metadata.json", json.dumps({"type": "weird"}))
        with pytest.raises(ValueError, match="Unknown object type"):
            deserialize_object_from_npz(buf.getvalue())

    def test_deserialize_signal_missing_arrays(self) -> None:
        """A signal NPZ without ``x.npy``/``y.npy`` raises ``ValueError``."""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("metadata.json", json.dumps({"type": "signal"}))
        with pytest.raises(ValueError, match="missing x.npy or y.npy"):
            deserialize_object_from_npz(buf.getvalue())

    def test_deserialize_image_missing_data(self) -> None:
        """An image NPZ without ``data.npy`` raises ``ValueError``."""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("metadata.json", json.dumps({"type": "image"}))
        with pytest.raises(ValueError, match="missing data.npy"):
            deserialize_object_from_npz(buf.getvalue())

    def test_signal_obj_metadata_round_trip(self) -> None:
        """obj.metadata containing numpy scalars/arrays survives a round trip."""
        obj = _make_signal()
        obj.metadata = {
            "Geometry_circle": {"coords": np.array([[0.0, 0.0], [1.0, 1.0]])},
            "scalar_int": np.int64(3),
            "scalar_float": np.float32(1.25),
            "label": "ROI-1",
        }
        data = serialize_object_to_npz(obj)
        result = deserialize_object_from_npz(data)
        # Coords field becomes ndarray, others stay native python types
        assert isinstance(result.metadata["Geometry_circle"]["coords"], np.ndarray)
        np.testing.assert_array_equal(
            result.metadata["Geometry_circle"]["coords"],
            np.array([[0.0, 0.0], [1.0, 1.0]]),
        )
        assert result.metadata["scalar_int"] == 3
        assert result.metadata["scalar_float"] == pytest.approx(1.25)
        assert result.metadata["label"] == "ROI-1"

    def test_image_obj_metadata_with_numpy_origin(self) -> None:
        """Image with numpy-typed x0/y0/dx/dy round-trips to python scalars."""
        obj = _make_image()
        obj.x0 = np.float64(1.5)
        obj.y0 = np.float64(2.5)
        obj.dx = np.float64(0.1)
        obj.dy = np.float64(0.2)
        data = serialize_object_to_npz(obj)
        # Confirm metadata.json has python scalars (json.dumps would otherwise fail)
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            meta = json.loads(zf.read("metadata.json"))
            assert isinstance(meta["x0"], float)
            assert isinstance(meta["dx"], float)
        result = deserialize_object_from_npz(data)
        assert result.x0 == pytest.approx(1.5)
        assert result.dx == pytest.approx(0.1)

    def test_image_non_uniform_coords_round_trip(self) -> None:
        """Non-uniform image coordinates survive a round trip.

        Regression: they were lost, the image being rebuilt with uniform
        coordinates (its pixels survived, but not their physical positions).
        """
        obj = _make_image(shape=(3, 4))
        obj.xunit, obj.yunit = "mm", "s"
        obj.set_coords(np.array([1.0, 2.0, 4.0, 8.0]), np.array([10.0, 11.0, 15.0]))
        result = deserialize_object_from_npz(serialize_object_to_npz(obj))
        assert not result.is_uniform_coords
        np.testing.assert_array_equal(result.xcoords, obj.xcoords)
        np.testing.assert_array_equal(result.ycoords, obj.ycoords)
        np.testing.assert_array_equal(result.data, obj.data)
        assert (result.xunit, result.yunit) == ("mm", "s")

    def test_image_uniform_coords_round_trip(self) -> None:
        """Uniform images are stored without coordinate arrays."""
        obj = _make_image(shape=(3, 4))
        obj.set_uniform_coords(0.5, 2.0, -1.0, 3.0)
        data = serialize_object_to_npz(obj)
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            assert sorted(zf.namelist()) == ["data.npy", "metadata.json"]
            assert json.loads(zf.read("metadata.json"))["is_uniform_coords"] is True
        result = deserialize_object_from_npz(data)
        assert result.is_uniform_coords
        assert (result.dx, result.dy, result.x0, result.y0) == (0.5, 2.0, -1.0, 3.0)

    def test_image_archive_without_coords_flag_is_uniform(self) -> None:
        """Archives written by earlier versions (no ``is_uniform_coords``) are read
        with uniform coordinates."""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            arr = io.BytesIO()
            np.save(arr, np.zeros((3, 4)))
            zf.writestr("data.npy", arr.getvalue())
            metadata = {"type": "image", "x0": 1.0, "y0": 2.0, "dx": 0.5, "dy": 0.25}
            zf.writestr("metadata.json", json.dumps(metadata))
        result = deserialize_object_from_npz(buf.getvalue())
        assert result.is_uniform_coords
        assert (result.dx, result.dy, result.x0, result.y0) == (0.5, 0.25, 1.0, 2.0)

    @pytest.mark.parametrize(
        "xcoords, ycoords, match",
        [
            (None, np.arange(3.0), "missing xcoords.npy"),
            (np.arange(3.0), np.arange(3.0), "do not match image shape"),
            (np.arange(4.0), np.arange(4.0), "do not match image shape"),
        ],
    )
    def test_image_invalid_non_uniform_coords_raise(
        self, xcoords, ycoords, match: str
    ) -> None:
        """Missing or mismatched coordinate arrays are rejected."""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for name, array in (
                ("data.npy", np.zeros((3, 4))),
                ("xcoords.npy", xcoords),
                ("ycoords.npy", ycoords),
            ):
                if array is not None:
                    arr = io.BytesIO()
                    np.save(arr, array)
                    zf.writestr(name, arr.getvalue())
            metadata = {"type": "image", "is_uniform_coords": False}
            zf.writestr("metadata.json", json.dumps(metadata))
        with pytest.raises(ValueError, match=match):
            deserialize_object_from_npz(buf.getvalue())


# =============================================================================
# Routes integration tests
# =============================================================================


class FullMockAdapter:
    """In-memory adapter exposing the full WorkspaceAdapter interface used by routes."""

    def __init__(self) -> None:
        self._objects: dict[str, DataObject] = {}

    # --- queries ------------------------------------------------------------
    def list_objects(self) -> list[tuple[str, str, str]]:
        """Return ``(uuid, name, type)`` tuples for every stored object."""
        return [
            (
                get_uuid(obj),
                name,
                "signal" if isinstance(obj, SignalObj) else "image",
            )
            for name, obj in self._objects.items()
        ]

    def get_object(self, name: str) -> DataObject:
        """Return the stored object for ``name`` or its UUID."""
        if name in self._objects:
            return self._objects[name]
        for obj in self._objects.values():
            if get_uuid(obj) == name:
                return obj
        raise KeyError(f"Object '{name}' not found")

    def object_exists(self, name: str) -> bool:
        """Return whether an object named ``name`` is stored."""
        try:
            self.get_object(name)
            return True
        except KeyError:
            return False

    # --- mutations ----------------------------------------------------------
    def add_object(self, obj: DataObject, overwrite: bool = False) -> None:
        """Store ``obj`` under its ``title``; reject duplicates without overwrite."""
        name = obj.title
        if name in self._objects and not overwrite:
            raise ValueError(f"Object '{name}' already exists")
        self._objects[name] = obj

    def remove_object(self, name: str) -> None:
        """Remove the object stored under ``name`` or raise ``KeyError``."""
        obj = self.get_object(name)
        stored_name = next(key for key, value in self._objects.items() if value is obj)
        del self._objects[stored_name]

    def update_metadata(self, name: str, metadata: dict) -> str:
        """Update non-``None`` attributes of the object stored under ``name``."""
        obj = self.get_object(name)
        stored_name = next(key for key, value in self._objects.items() if value is obj)
        for k, v in metadata.items():
            if v is not None and hasattr(obj, k):
                setattr(obj, k, v)
        if obj.title != stored_name:
            del self._objects[stored_name]
            self._objects[obj.title] = obj
        return get_uuid(obj)

    def set_object(self, name: str, obj: DataObject) -> str:
        """Replace the data of the object stored under ``name``."""
        existing = self.get_object(name)
        stored_name = next(
            key for key, value in self._objects.items() if value is existing
        )
        object_uuid = get_uuid(existing)
        obj.title = existing.title
        obj.set_metadata_option("uuid", object_uuid)
        self._objects[stored_name] = obj
        return object_uuid


@pytest.fixture(name="api_client")
def _api_client():
    """Build a FastAPI TestClient bound to a fresh ``FullMockAdapter``."""
    app = FastAPI()
    app.include_router(router)

    adapter = FullMockAdapter()
    token = "test-token-route-12345"
    set_adapter(adapter)
    set_auth_token(token)
    set_server_url("http://localhost:8765")
    set_localhost_no_token(False)

    yield TestClient(app), token, adapter

    # Reset module-level state so the next test starts clean
    set_localhost_no_token(False)


def _auth(token: str) -> dict:
    """Return an ``Authorization`` header dict for the given bearer token."""
    return {"Authorization": f"Bearer {token}"}


class TestAuthBranches:
    """Authentication branches in ``verify_token`` not covered by webapi_test.py."""

    def test_localhost_bypass(self, api_client) -> None:
        """Localhost clients bypass token verification when configured."""
        _client, _token, adapter = api_client
        adapter.add_object(_make_signal("S1"))
        # Build a dedicated TestClient that advertises a real localhost client IP
        # (the default starlette TestClient host is ``testclient`` and would not
        # match the localhost-bypass condition in ``verify_token``).
        app = FastAPI()
        app.include_router(router)
        local_client = TestClient(app, client=("127.0.0.1", 50000))
        set_localhost_no_token(True)
        try:
            response = local_client.get("/api/v1/objects")
            assert response.status_code == 200
            assert response.json()["count"] == 1
        finally:
            set_localhost_no_token(False)


class TestObjectListing:
    """``GET /objects`` and ``GET /objects/{name}`` endpoints."""

    def test_list_with_signal_and_image(self, api_client) -> None:
        """``GET /objects`` lists both signal and image objects."""
        client, token, adapter = api_client
        adapter.add_object(_make_signal("S1"))
        adapter.add_object(_make_image("I1"))
        response = client.get("/api/v1/objects", headers=_auth(token))
        assert response.status_code == 200
        names = {o["name"] for o in response.json()["objects"]}
        assert names == {"S1", "I1"}

    def test_metadata_known_object(self, api_client) -> None:
        """``GET /objects/{name}`` returns metadata for a known object."""
        client, token, adapter = api_client
        adapter.add_object(_make_signal("S1"))
        response = client.get("/api/v1/objects/S1", headers=_auth(token))
        assert response.status_code == 200
        body = response.json()
        assert body["name"] == "S1"
        assert body["type"] == "signal"

    def test_metadata_by_uuid_returns_title_as_name(self, api_client) -> None:
        """``GET`` by UUID keeps title and UUID response fields distinct."""
        client, token, adapter = api_client
        obj = _make_signal("S1")
        adapter.add_object(obj)
        object_uuid = get_uuid(obj)
        response = client.get(f"/api/v1/objects/{object_uuid}", headers=_auth(token))
        assert response.status_code == 200
        assert response.json()["name"] == "S1"
        assert response.json()["uuid"] == object_uuid

    def test_metadata_missing_object(self, api_client) -> None:
        """``GET /objects/{name}`` returns 404 for an unknown object."""
        client, token, _adapter = api_client
        response = client.get("/api/v1/objects/nope", headers=_auth(token))
        assert response.status_code == 404


class TestPatchAndDelete:
    """``PATCH /objects/{name}/metadata`` and ``DELETE /objects/{name}``."""

    def test_patch_updates_known_field(self, api_client) -> None:
        """``PATCH`` updates supported metadata fields on an existing object."""
        client, token, adapter = api_client
        adapter.add_object(_make_signal("S1"))
        response = client.patch(
            "/api/v1/objects/S1/metadata",
            json={"title": "S1", "xlabel": "Time", "ylabel": "Volts"},
            headers=_auth(token),
        )
        assert response.status_code == 200
        body = response.json()
        assert body["xlabel"] == "Time"
        assert body["ylabel"] == "Volts"

    def test_patch_rename_returns_updated_metadata(self, api_client) -> None:
        """``PATCH`` reloads a renamed object through its stable UUID."""
        client, token, adapter = api_client
        adapter.add_object(_make_signal("Old"))
        response = client.patch(
            "/api/v1/objects/Old/metadata",
            json={"title": "New"},
            headers=_auth(token),
        )
        assert response.status_code == 200
        assert response.json()["name"] == "New"
        assert adapter.object_exists("New")

    def test_patch_missing_object(self, api_client) -> None:
        """``PATCH`` on an unknown object returns 404."""
        client, token, _adapter = api_client
        response = client.patch(
            "/api/v1/objects/missing/metadata",
            json={"xlabel": "X"},
            headers=_auth(token),
        )
        assert response.status_code == 404

    def test_delete_known(self, api_client) -> None:
        """``DELETE`` removes an existing object without a response body."""
        client, token, adapter = api_client
        adapter.add_object(_make_signal("S1"))
        response = client.delete("/api/v1/objects/S1", headers=_auth(token))
        assert response.status_code == 204
        assert response.content == b""
        assert not adapter.object_exists("S1")
        schema = client.get("/openapi.json").json()
        responses = schema["paths"]["/api/v1/objects/{name}"]["delete"]["responses"]
        assert "content" not in responses["204"]

    def test_delete_by_uuid(self, api_client) -> None:
        """``DELETE`` removes an object addressed by full UUID."""
        client, token, adapter = api_client
        obj = _make_signal("S1")
        adapter.add_object(obj)
        response = client.delete(
            f"/api/v1/objects/{get_uuid(obj)}", headers=_auth(token)
        )
        assert response.status_code == 204
        assert not adapter.object_exists("S1")

    def test_delete_missing(self, api_client) -> None:
        """``DELETE`` on an unknown object returns 404."""
        client, token, _adapter = api_client
        response = client.delete("/api/v1/objects/missing", headers=_auth(token))
        assert response.status_code == 404


class TestBinaryDataEndpoints:
    """``GET /objects/{name}/data`` and ``PUT /objects/{name}/data`` endpoints."""

    def test_get_signal_data_returns_npz(self, api_client) -> None:
        """``GET /objects/{name}/data`` returns an NPZ payload for a signal."""
        client, token, adapter = api_client
        obj = _make_signal("S1")
        adapter.add_object(obj)
        response = client.get("/api/v1/objects/S1/data", headers=_auth(token))
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/x-npz"
        assert 'filename="S1.npz"' in response.headers["content-disposition"]
        # Round-trip the body
        result = deserialize_object_from_npz(response.content)
        np.testing.assert_array_equal(result.y, obj.y)

    def test_get_data_unicode_filename(self, api_client) -> None:
        """Non-ASCII names use RFC 5987 ``filename*`` encoding."""
        client, token, adapter = api_client
        adapter.add_object(_make_signal("éàü"))
        response = client.get("/api/v1/objects/éàü/data", headers=_auth(token))
        assert response.status_code == 200
        # RFC 5987 encoding kicks in for non-ASCII names
        assert "filename*=UTF-8''" in response.headers["content-disposition"]

    def test_get_data_compress_false(self, api_client) -> None:
        """``compress=false`` yields an NPZ archive with stored entries."""
        client, token, adapter = api_client
        adapter.add_object(_make_image("I1"))
        response = client.get(
            "/api/v1/objects/I1/data?compress=false", headers=_auth(token)
        )
        assert response.status_code == 200
        with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
            assert zf.getinfo("data.npy").compress_type == zipfile.ZIP_STORED

    def test_get_data_missing_object(self, api_client) -> None:
        """``GET data`` on an unknown object returns 404."""
        client, token, _adapter = api_client
        response = client.get("/api/v1/objects/nope/data", headers=_auth(token))
        assert response.status_code == 404

    def test_non_uniform_image_round_trip_through_endpoints(self, api_client) -> None:
        """An image with non-uniform coordinates keeps them when uploaded with
        ``PUT data`` and downloaded with ``GET data``."""
        client, token, adapter = api_client
        obj = _make_image("NU", shape=(3, 4))
        xcoords, ycoords = np.array([1.0, 2.0, 4.0, 8.0]), np.array([10.0, 11.0, 15.0])
        obj.set_coords(xcoords, ycoords)
        response = client.put(
            "/api/v1/objects/NU/data",
            content=serialize_object_to_npz(obj),
            headers={**_auth(token), "Content-Type": "application/x-npz"},
        )
        assert response.status_code == 201
        stored = adapter.get_object("NU")
        assert not stored.is_uniform_coords
        np.testing.assert_array_equal(stored.xcoords, xcoords)
        response = client.get("/api/v1/objects/NU/data", headers=_auth(token))
        assert response.status_code == 200
        result = deserialize_object_from_npz(response.content)
        assert not result.is_uniform_coords
        np.testing.assert_array_equal(result.xcoords, xcoords)
        np.testing.assert_array_equal(result.ycoords, ycoords)

    def test_put_creates_object(self, api_client) -> None:
        """``PUT data`` creates a new object from an NPZ payload."""
        client, token, adapter = api_client
        payload = serialize_object_to_npz(_make_signal("New"))
        response = client.put(
            "/api/v1/objects/New/data",
            content=payload,
            headers={**_auth(token), "Content-Type": "application/x-npz"},
        )
        assert response.status_code == 201
        assert adapter.object_exists("New")

    def test_put_conflict_without_overwrite(self, api_client) -> None:
        """``PUT data`` without ``overwrite=true`` returns 409 on conflict."""
        client, token, adapter = api_client
        adapter.add_object(_make_signal("Dup"))
        payload = serialize_object_to_npz(_make_signal("Dup"))
        response = client.put(
            "/api/v1/objects/Dup/data",
            content=payload,
            headers={**_auth(token), "Content-Type": "application/x-npz"},
        )
        assert response.status_code == 409

    def test_put_overwrite(self, api_client) -> None:
        """``PUT data?overwrite=true`` replaces the existing object."""
        client, token, adapter = api_client
        adapter.add_object(_make_signal("Dup"))
        payload = serialize_object_to_npz(_make_signal("Dup"))
        response = client.put(
            "/api/v1/objects/Dup/data?overwrite=true",
            content=payload,
            headers={**_auth(token), "Content-Type": "application/x-npz"},
        )
        assert response.status_code == 201

    def test_put_invalid_npz_returns_422(self, api_client) -> None:
        """``PUT data`` with a non-NPZ payload returns a client/server error."""
        client, token, _adapter = api_client
        response = client.put(
            "/api/v1/objects/Bad/data",
            content=b"not a zip archive",
            headers={**_auth(token), "Content-Type": "application/x-npz"},
        )
        # zipfile fails before the value-error branch — should produce 5xx,
        # but the route classifies any non-HTTPException as 500 (with detail).
        assert response.status_code in (422, 500)

    def test_set_object_missing(self, api_client) -> None:
        """``PUT /objects/{name}`` returns 404 on an unknown object."""
        client, token, _adapter = api_client
        payload = serialize_object_to_npz(_make_signal("Ghost"))
        response = client.put(
            "/api/v1/objects/Ghost",
            content=payload,
            headers={**_auth(token), "Content-Type": "application/x-npz"},
        )
        assert response.status_code == 404

    def test_set_object_in_place(self, api_client) -> None:
        """``PUT /objects/{name}`` updates the existing object in place."""
        client, token, adapter = api_client
        adapter.add_object(_make_signal("Live", n=10))
        new_payload = serialize_object_to_npz(_make_signal("Live", n=20))
        response = client.put(
            "/api/v1/objects/Live",
            content=new_payload,
            headers={**_auth(token), "Content-Type": "application/x-npz"},
        )
        assert response.status_code == 200
        # Adapter now has the updated object
        assert adapter.get_object("Live").y.shape == (20,)

    def test_set_object_by_uuid(self, api_client) -> None:
        """``PUT /objects/{uuid}`` preserves title and stable identity."""
        client, token, adapter = api_client
        original = _make_signal("Live", n=10)
        adapter.add_object(original)
        object_uuid = get_uuid(original)
        payload = serialize_object_to_npz(_make_signal("Payload", n=20))
        response = client.put(
            f"/api/v1/objects/{object_uuid}",
            content=payload,
            headers={**_auth(token), "Content-Type": "application/x-npz"},
        )
        assert response.status_code == 200
        assert response.json()["name"] == "Live"
        assert response.json()["uuid"] == object_uuid
        assert adapter.get_object(object_uuid).y.shape == (20,)


if __name__ == "__main__":
    pytest.main([__file__])

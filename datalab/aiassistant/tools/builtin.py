# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
Built-in tools exposed to the LLM.

This module groups all tools that are registered by default in
:func:`build_default_registry`. They cover four families:

- **Inspection** (read-only, may be auto-approved): list and describe objects,
  enumerate available operations.
- **Creation** (confirmation required): synthetic signals/images, file loading.
- **Processing** (confirmation required): :meth:`LocalProxy.calc` calls.
- **Macros** (confirmation required): create + run a Python macro.
"""

# pylint: disable=unused-argument

from __future__ import annotations

import ast
import base64
import contextlib
import inspect
import os.path as osp
import sys
import traceback
from collections.abc import Iterator
from enum import Enum
from typing import TYPE_CHECKING, Any

import guidata.dataset as gds
import numpy as np
from qtpy import QtCore as QC
from qtpy import QtGui as QG
from qtpy import QtWidgets as QW
from sigima.io import RawImageImportParam
from sigima.io.image.raw import RAW_DTYPES

from datalab.adapters_metadata import GeometryAdapter, TableAdapter
from datalab.aiassistant.providers.base import ChatMessage
from datalab.aiassistant.tools.registry import (
    Tool,
    ToolRegistry,
    ToolResult,
    is_non_interactive,
    remaining_call_time,
)
from datalab.gui.actionhandler import ActionCategory
from datalab.gui.panel.image import is_raw_image_file
from datalab.gui.processor.base import (
    FeatureNotFoundError,
    computation_messages_collected,
)
from datalab.objectmodel import get_uuid

if TYPE_CHECKING:
    from datalab.control.proxy import LocalProxy
    from datalab.gui.main import DLMainWindow


# =============================================================================
# Helpers
# =============================================================================


def _resolve_panel(mainwindow: DLMainWindow, panel: str | None):
    """Return the panel widget for ``panel`` (signal/image), or current panel."""
    if panel is None:
        panel = mainwindow.get_current_panel()
    panel = panel.lower()
    if panel == "signal":
        return mainwindow.signalpanel
    if panel == "image":
        return mainwindow.imagepanel
    raise ValueError(f"Invalid panel name {panel!r} (expected 'signal' or 'image').")


def _safe_metadata(metadata: dict | None) -> dict:
    """Return a JSON-serializable subset of an object's metadata."""
    if not metadata:
        return {}
    out: dict[str, Any] = {}
    for key, value in metadata.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            out[key] = value
        elif isinstance(value, (list, tuple)):
            out[key] = [str(v) for v in value]
        elif isinstance(value, np.ndarray):
            out[key] = {"shape": list(value.shape), "dtype": str(value.dtype)}
        else:
            out[key] = str(value)
    return out


def _describe_object(obj) -> dict[str, Any]:
    """Return a JSON-serializable description of a signal or image object."""
    info: dict[str, Any] = {
        "uuid": getattr(obj, "uuid", None),
        "title": getattr(obj, "title", None),
        "type": type(obj).__name__,
    }
    if hasattr(obj, "y") and hasattr(obj, "x"):
        info["size"] = int(np.asarray(obj.x).size)
        info["x_min"] = float(np.min(obj.x))
        info["x_max"] = float(np.max(obj.x))
        info["y_min"] = float(np.min(obj.y))
        info["y_max"] = float(np.max(obj.y))
        info["xunit"] = getattr(obj, "xunit", "") or ""
        info["yunit"] = getattr(obj, "yunit", "") or ""
        info["xlabel"] = getattr(obj, "xlabel", "") or ""
        info["ylabel"] = getattr(obj, "ylabel", "") or ""
    elif hasattr(obj, "data"):
        data = np.asarray(obj.data)
        info["shape"] = list(data.shape)
        info["dtype"] = str(data.dtype)
        info["min"] = float(np.min(data))
        info["max"] = float(np.max(data))
        info["mean"] = float(np.mean(data))
    info["roi_count"] = len(obj.roi) if getattr(obj, "roi", None) else 0
    info["metadata"] = _safe_metadata(getattr(obj, "metadata", None))
    return info


# =============================================================================
# Inspection tools (read-only)
# =============================================================================


def _tool_list_objects(
    proxy: LocalProxy, mainwindow: DLMainWindow, panel: str | None = None
) -> dict[str, Any]:
    titles = proxy.get_object_titles(panel)
    uuids = proxy.get_object_uuids(panel)
    return {
        "panel": panel or proxy.get_current_panel(),
        "objects": [{"uuid": u, "title": t} for u, t in zip(uuids, titles)],
    }


def _tool_get_current_panel(
    proxy: LocalProxy, mainwindow: DLMainWindow
) -> dict[str, Any]:
    return {"panel": proxy.get_current_panel()}


def _tool_get_object_info(
    proxy: LocalProxy,
    mainwindow: DLMainWindow,
    nb_id_title: str | int | None = None,
    panel: str | None = None,
) -> dict[str, Any]:
    obj = proxy.get_object(nb_id_title, panel)
    return _describe_object(obj)


def _tool_list_available_operations(
    proxy: LocalProxy, mainwindow: DLMainWindow, panel: str | None = None
) -> dict[str, Any]:
    panel_widget = _resolve_panel(mainwindow, panel)
    processor = panel_widget.processor
    ops: list[dict[str, Any]] = []
    for feature in processor.computing_registry.values():
        param_fields: list[dict[str, Any]] = []
        if feature.paramclass is not None:
            try:
                instance = feature.paramclass()
                for item in instance.get_items():
                    if isinstance(item, gds.ButtonItem):
                        continue
                    field_info = {
                        "name": item.get_name(),
                        "type": type(item).__name__,
                        "label": item.get_prop_value("display", instance, "label"),
                        "default": json_safe(item.get_value(instance)),
                    }
                    keys = _choice_keys(item, instance)
                    if keys is not None:
                        field_info["choices"] = json_safe(keys)
                    for prop in ("min", "max"):
                        limit = item.get_prop("data", prop, None)
                        if limit is not None:
                            field_info[prop] = json_safe(limit)
                    unit = item.get_prop("display", "unit", "")
                    if unit:
                        field_info["unit"] = unit
                    param_fields.append(field_info)
            except Exception:  # pylint: disable=broad-except
                # Some param classes require positional args; skip introspection.
                param_fields = [{"name": "?", "info": "introspection failed"}]
        ops.append(
            {
                "feature_id": feature.feature_id,
                "owner_plugin_id": feature.owner_plugin_id,
                "name": feature.name,
                "title": feature.title,
                "pattern": feature.pattern,
                "param_class": (
                    feature.paramclass.__name__ if feature.paramclass else None
                ),
                "parameters": param_fields,
            }
        )
    return {"panel": panel_widget.PANEL_STR_ID, "operations": ops}


# =============================================================================
# Plugin discovery and triggering
# =============================================================================


def _iter_plugin_actions(
    menu: QW.QMenu, path: list[str]
) -> list[tuple[list[str], QW.QAction]]:
    """Recursively collect (path, action) pairs from a plugin QMenu.

    Submenus contribute to the path; leaf QActions (without submenu) yield
    one ``(path, action)`` entry.
    """
    out: list[tuple[list[str], QW.QAction]] = []
    for action in menu.actions():
        if action.isSeparator():
            continue
        submenu = action.menu()
        if submenu is not None:
            out.extend(
                _iter_plugin_actions(submenu, path + [action.text() or submenu.title()])
            )
        else:
            title = action.text()
            if not title:
                continue
            out.append((path + [title], action))
    return out


def _collect_plugin_actions_for_panel(
    panel_widget,
) -> list[tuple[list[str], QW.QAction]]:
    """Return all plugin actions registered on a panel as (path, action) pairs.

    The first path element is the plugin top-level menu title (typically the
    plugin name).
    """
    sah = panel_widget.acthandler
    entries = sah.feature_actions.get(ActionCategory.PLUGINS, [])
    out: list[tuple[list[str], QW.QAction]] = []
    for entry in entries:
        if entry is None:
            continue
        if isinstance(entry, QW.QMenu):
            out.extend(_iter_plugin_actions(entry, [entry.title()]))
        elif isinstance(entry, QW.QAction):
            submenu = entry.menu()
            title = entry.text()
            if submenu is not None and title:
                out.extend(_iter_plugin_actions(submenu, [title]))
            elif title:
                out.append(([title], entry))
    return out


def _normalise(text: str) -> str:
    """Strip Qt mnemonic markers, ellipses and surrounding whitespace."""
    return (text or "").replace("&", "").replace("…", "").replace("...", "").strip()


def _action_matches(path: list[str], query: str, exact: bool = False) -> bool:
    """Match a plugin action path against a user-provided query string.

    Accepts either the full ``"Plugin/Submenu/Action"`` path or just the
    leaf action title. Matching is case-insensitive and tolerant of Qt
    mnemonics ('&') and trailing ellipses.

    Args:
        path: Menu path of the action.
        query: Action title or menu path, possibly partial.
        exact: If True, the query must be the full menu path or the action title.
    """
    norm_path = [_normalise(p).lower() for p in path]
    full = "/".join(norm_path)
    q = _normalise(query).lower()
    if not q:
        return False
    if q in (full, norm_path[-1]):
        return True
    if exact:
        return False
    # Allow partial path match (e.g. "Correction/Corriger le spectre")
    q_parts = [p for p in q.split("/") if p]
    return all(part in full for part in q_parts) or q in norm_path[-1]


def _tool_list_plugin_actions(
    proxy: LocalProxy, mainwindow: DLMainWindow, panel: str | None = None
) -> dict[str, Any]:
    """List menu actions contributed by registered DataLab plugins."""
    if panel is None:
        panels = [mainwindow.signalpanel, mainwindow.imagepanel]
    else:
        panels = [_resolve_panel(mainwindow, panel)]
    plugins_info: list[dict[str, Any]] = []
    for panel_widget in panels:
        for path, action in _collect_plugin_actions_for_panel(panel_widget):
            plugins_info.append(
                {
                    "panel": panel_widget.PANEL_STR_ID,
                    "plugin": path[0],
                    "menu_path": "/".join(path),
                    "action": path[-1],
                    "enabled": bool(action.isEnabled()),
                    "tip": action.toolTip() or "",
                }
            )
    return {"plugin_actions": plugins_info}


def _find_plugin_action(
    mainwindow: DLMainWindow,
    action: str,
    panel: str | None = None,
    plugin: str | None = None,
) -> tuple[Any, list[str], QW.QAction]:
    """Return the panel, the menu path and the plugin action matching ``action``.

    Exact matches (full menu path or action title) take precedence over partial
    matches.

    Args:
        mainwindow: DataLab main window.
        action: Action title or menu path.
        panel: Panel hosting the action, or None to search both panels.
        plugin: Name of the plugin providing the action, or None.

    Raises:
        ValueError: No action or several actions match.
    """
    if panel is None:
        panels = [mainwindow.signalpanel, mainwindow.imagepanel]
    else:
        panels = [_resolve_panel(mainwindow, panel)]

    candidates: list[tuple[Any, list[str], QW.QAction]] = []
    for panel_widget in panels:
        for path, qaction in _collect_plugin_actions_for_panel(panel_widget):
            if (
                plugin is not None
                and _normalise(plugin).lower() not in _normalise(path[0]).lower()
            ):
                continue
            if _action_matches(path, action):
                candidates.append((panel_widget, path, qaction))
    exact = [c for c in candidates if _action_matches(c[1], action, exact=True)]
    candidates = exact or candidates

    if not candidates:
        raise ValueError(
            f"No plugin action matches {action!r}"
            + (f" in plugin {plugin!r}" if plugin else "")
            + ". Use 'list_plugin_actions' to discover available actions."
        )
    if len(candidates) > 1:
        paths = [f"{p.PANEL_STR_ID}: {'/'.join(path)}" for p, path, _ in candidates]
        raise ValueError(
            f"Ambiguous plugin action {action!r}, multiple matches: {paths}. "
            "Pass an exact 'menu_path' (and 'plugin'/'panel' if needed)."
        )
    return candidates[0]


@contextlib.contextmanager
def _slot_errors_captured() -> Iterator[list[BaseException]]:
    """Capture the exceptions raised meanwhile by the slots of Qt signals.

    Qt cannot propagate an exception raised by a slot to the code emitting the
    signal (e.g. :meth:`QAction.trigger`): PyQt passes it to
    :data:`sys.excepthook` instead, and aborts if that hook is the default one.

    Yields:
        The list of the exceptions captured while the context runs.
    """
    errors: list[BaseException] = []
    previous = sys.excepthook

    def excepthook(exc_type, exc_value, exc_traceback) -> None:
        traceback.print_exception(exc_type, exc_value, exc_traceback)
        errors.append(exc_value)

    sys.excepthook = excepthook
    try:
        yield errors
    finally:
        sys.excepthook = previous


def _tool_trigger_plugin_action(
    proxy: LocalProxy,
    mainwindow: DLMainWindow,
    action: str,
    panel: str | None = None,
    plugin: str | None = None,
    target_uuids: list[str] | None = None,
) -> dict[str, Any]:
    """Trigger a plugin menu action by name or full menu path."""
    panel_widget, path, qaction = _find_plugin_action(mainwindow, action, panel, plugin)
    # Activate the panel hosting the action so that select-conditions and
    # the plugin's `signalpanel`/`imagepanel` accessors target the right one.
    proxy.set_current_panel(panel_widget.PANEL_STR_ID)
    if target_uuids:
        _check_uuids(panel_widget, target_uuids)
        panel_widget.objview.select_objects(target_uuids)
    menu_path = "/".join(path)
    if not qaction.isEnabled():
        raise ValueError(
            f"Plugin action {menu_path!r} is currently disabled: pass the UUIDs of "
            "compatible objects as 'target_uuids' (see 'list_objects')."
        )
    uuids_before = _object_uuids(mainwindow)
    with _slot_errors_captured() as errors:
        qaction.trigger()
    if errors:
        raise errors[0]
    return {
        "panel": panel_widget.PANEL_STR_ID,
        "plugin": path[0],
        "menu_path": menu_path,
        "created_objects": _created_objects(mainwindow, uuids_before),
    }


# =============================================================================
# Creation tools
# =============================================================================


def _tool_create_synthetic_signal(
    proxy: LocalProxy,
    mainwindow: DLMainWindow,
    title: str,
    kind: str = "sin",
    npoints: int = 1024,
    xmin: float = 0.0,
    xmax: float = 1.0,
    frequency: float = 10.0,
    amplitude: float = 1.0,
    offset: float = 0.0,
    noise_level: float = 0.0,
) -> dict[str, Any]:
    x = np.linspace(xmin, xmax, int(npoints))
    if kind == "sin":
        y = amplitude * np.sin(2 * np.pi * frequency * x) + offset
    elif kind == "cos":
        y = amplitude * np.cos(2 * np.pi * frequency * x) + offset
    elif kind == "gauss":
        center = 0.5 * (xmin + xmax)
        sigma = max((xmax - xmin) / 10.0, 1e-12)
        y = amplitude * np.exp(-((x - center) ** 2) / (2 * sigma**2)) + offset
    elif kind == "noise":
        y = amplitude * np.random.standard_normal(x.size) + offset
    elif kind == "ramp":
        y = amplitude * (x - xmin) / max(xmax - xmin, 1e-12) + offset
    else:
        raise ValueError(
            f"Unknown signal kind {kind!r} (expected sin, cos, gauss, noise, ramp)."
        )
    if noise_level:
        y = y + noise_level * np.random.standard_normal(y.size)
    proxy.add_signal(title, x.astype(float), y.astype(float))
    return {"title": title, "size": int(x.size), "kind": kind}


def _tool_create_synthetic_image(
    proxy: LocalProxy,
    mainwindow: DLMainWindow,
    title: str,
    kind: str = "gauss2d",
    width: int = 256,
    height: int = 256,
    amplitude: float = 1.0,
    sigma: float = 32.0,
    noise_level: float = 0.0,
) -> dict[str, Any]:
    h, w = int(height), int(width)
    yy, xx = np.mgrid[0:h, 0:w]
    if kind == "gauss2d":
        cx, cy = w / 2.0, h / 2.0
        data = amplitude * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2)))
    elif kind == "ramp":
        data = amplitude * (xx / max(w - 1, 1))
    elif kind == "noise":
        data = amplitude * np.random.standard_normal((h, w))
    elif kind == "checker":
        data = amplitude * (((xx // 16) + (yy // 16)) % 2).astype(float)
    else:
        raise ValueError(
            f"Unknown image kind {kind!r} (expected gauss2d, ramp, noise, checker)."
        )
    if noise_level:
        data = data + noise_level * np.random.standard_normal(data.shape)
    proxy.add_image(title, data.astype(float))
    return {"title": title, "shape": [h, w], "kind": kind}


def _check_file_to_load(
    panel_widget, filename: str, import_parameters: dict[str, Any] | None
) -> None:
    """Check that a file can be loaded without any dialog box.

    Raises:
        ValueError: The path is relative or the file does not exist, or the import
         parameters of a RAW image are missing.
    """
    # A relative path would be resolved from the working directory of DataLab,
    # not from the one of the caller
    if not osp.isabs(filename):
        raise ValueError(
            f"{filename!r} is not an absolute path: give the absolute path of the "
            "file on the computer running DataLab."
        )
    if not osp.isfile(filename):
        raise ValueError(f"No such file: {filename!r}.")
    if (
        panel_widget.PANEL_STR_ID == "image"
        and is_raw_image_file(filename)
        and not import_parameters
    ):
        raise ValueError(
            "Headerless RAW image files need 'import_parameters' describing their "
            "binary layout (at least 'dtype', 'width' and 'height')."
        )


def _tool_load_file(
    proxy: LocalProxy,
    mainwindow: DLMainWindow,
    filename: str,
    panel: str | None = None,
    import_parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    panel_widget = _resolve_panel(mainwindow, panel)
    if is_non_interactive():
        _check_file_to_load(panel_widget, filename, import_parameters)
    proxy.set_current_panel(panel_widget.PANEL_STR_ID)
    param = None
    if import_parameters:
        # ``create`` rejects unknown parameter names
        param = RawImageImportParam.create(**import_parameters)
    objs = panel_widget.load_from_files([filename], param=param)
    return {
        "filename": filename,
        "panel": panel_widget.PANEL_STR_ID,
        "loaded": [{"uuid": get_uuid(o), "title": o.title} for o in objs],
    }


# =============================================================================
# Processing tool
# =============================================================================


def _tool_apply_operation(
    proxy: LocalProxy,
    mainwindow: DLMainWindow,
    name: str,
    parameters: dict[str, Any] | None = None,
    panel: str | None = None,
    target_uuid: str | None = None,
    target_uuids: list[str] | None = None,
    operand_uuid: str | None = None,
) -> dict[str, Any]:
    if panel is not None:
        proxy.set_current_panel(panel)
    panel_widget = _resolve_panel(mainwindow, proxy.get_current_panel())
    uuids = list(target_uuids or [])
    if target_uuid is not None and target_uuid not in uuids:
        uuids.insert(0, target_uuid)
    _check_uuids(panel_widget, uuids + ([operand_uuid] if operand_uuid else []))
    if uuids:
        panel_widget.objview.select_objects(uuids)

    processor = panel_widget.processor
    feature = processor.get_feature(name)
    _check_operand(feature, name, operand_uuid)
    obj2 = None
    if operand_uuid is not None:
        obj2 = panel_widget.objmodel[operand_uuid]
    if is_non_interactive():
        return _apply_operation_non_interactive(
            mainwindow, panel_widget, feature, parameters, obj2
        )
    param_obj = None
    if parameters and feature.paramclass is not None:
        param_obj = feature.paramclass()
        _set_param_values(param_obj, parameters)
    if obj2 is not None:
        processor.run_feature(feature, obj2, param_obj)
    else:
        proxy.calc(feature.feature_id, param_obj)
    return {
        "operation": name,
        "feature_id": feature.feature_id,
        "panel": proxy.get_current_panel(),
    }


def _check_uuids(panel_widget, uuids: list[str]) -> None:
    """Raise ValueError if one of ``uuids`` is not an object of the panel."""
    missing = [uuid for uuid in uuids if not panel_widget.objmodel.has_uuid(uuid)]
    if missing:
        raise ValueError(
            f"No object with UUID {', '.join(missing)} in the "
            f"{panel_widget.PANEL_STR_ID} panel (see 'list_objects')."
        )


def _check_operand(feature, name: str, operand_uuid: str | None) -> None:
    """Raise ValueError if an operand is given to an operation taking none."""
    if operand_uuid is not None and feature.pattern != "2_to_1":
        raise ValueError(
            f"'operand_uuid' only applies to operations of pattern 2_to_1, "
            f"not to {name!r} (pattern {feature.pattern})."
        )


def _check_runs_without_dialog(feature, has_operand: bool) -> None:
    """Raise ValueError if the operation cannot run without any dialog box."""
    if feature.pattern == "1_to_n":
        raise ValueError(
            f"Operation {feature.name!r} (pattern 1_to_n) needs interactive "
            "settings: it is not available to external assistants."
        )
    if feature.pattern == "2_to_1" and not has_operand:
        raise ValueError(
            f"Operation {feature.name!r} (pattern 2_to_1) needs a second operand: "
            "pass its UUID as 'operand_uuid'."
        )


def _check_operation_call(mainwindow: DLMainWindow, arguments: dict[str, Any]) -> None:
    """Check the operation of an 'apply_operation' call and its parameter values.

    Raises:
        ValueError: Unknown operation, operation needing a dialog box or an
         operand, or invalid parameter.
    """
    panel = arguments.get("panel") or mainwindow.current_panel_name()
    if panel not in ("signal", "image"):
        return  # Reported by the call itself
    panel_widget = _resolve_panel(mainwindow, panel)
    name = arguments["name"]
    try:
        feature = panel_widget.processor.get_feature(name)
    except FeatureNotFoundError as exc:
        raise ValueError(
            f"Unknown operation {name!r} in the {panel_widget.PANEL_STR_ID} panel: "
            "call 'list_available_operations' to find the operation names."
        ) from exc
    operand_uuid = arguments.get("operand_uuid")
    _check_operand(feature, name, operand_uuid)
    _check_runs_without_dialog(feature, operand_uuid is not None)
    parameters = arguments.get("parameters")
    if feature.paramclass is not None:
        if parameters:
            _set_param_values(feature.paramclass(), parameters)
    elif parameters:
        raise ValueError(f"Operation {name!r} takes no parameter.")


def freeze_operation_targets(
    mainwindow: DLMainWindow, arguments: dict[str, Any]
) -> dict[str, Any]:
    """Return the arguments of 'apply_operation' with explicit targets.

    When the call gives no target, the targets are the objects selected when
    the call is received: the confirmation shows them, and changing the
    selection meanwhile does not change them.

    Args:
        mainwindow: DataLab main window.
        arguments: Arguments of the 'apply_operation' call.

    Returns:
        A copy of ``arguments``, with the panel and the targets set.

    Raises:
        ValueError: A target or the operand is not an object of the panel.
    """
    arguments = dict(arguments)
    panel = arguments.get("panel") or mainwindow.current_panel_name()
    if panel not in ("signal", "image"):
        return arguments
    panel_widget = _resolve_panel(mainwindow, panel)
    arguments["panel"] = panel_widget.PANEL_STR_ID
    uuids = list(arguments.get("target_uuids") or [])
    if arguments.get("target_uuid"):
        uuids.append(arguments["target_uuid"])
    if arguments.get("operand_uuid"):
        uuids.append(arguments["operand_uuid"])
    _check_uuids(panel_widget, uuids)
    if not (arguments.get("target_uuid") or arguments.get("target_uuids")):
        arguments["target_uuids"] = [
            get_uuid(obj) for obj in panel_widget.objview.get_sel_objects(True)
        ]
    return arguments


def resolve_call_arguments(
    mainwindow: DLMainWindow, name: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    """Return the arguments of a tool call checked and resolved on the workspace.

    Called before the confirmation of a call made without any dialog box (e.g. by
    an external assistant): invalid calls are refused before the user confirms
    them, the confirmation shows the targets, and changing the selection
    meanwhile does not change them.

    - 'apply_operation': see :func:`freeze_operation_targets`. The operation
      must exist and run without any dialog box, and its parameter values must
      be valid.
    - 'trigger_plugin_action': the panel and the full menu path of the action,
      and the given targets are checked. Without 'target_uuids', the action
      applies to the selection, which may include groups.
    - 'load_file': the file must be given by an absolute path, and RAW images
      need their import parameters.

    Args:
        mainwindow: DataLab main window.
        name: Tool name.
        arguments: Tool arguments, matching the schema of the tool.

    Returns:
        A copy of ``arguments`` with the resolved targets, or ``arguments``.

    Raises:
        ValueError: The call is not valid on the workspace (e.g. unknown target,
         operation, parameter value, plugin action or file).
    """
    if name == "apply_operation":
        arguments = freeze_operation_targets(mainwindow, arguments)
        _check_operation_call(mainwindow, arguments)
        return arguments
    if name == "trigger_plugin_action":
        arguments = dict(arguments)
        panel_widget, path, _qaction = _find_plugin_action(
            mainwindow,
            arguments["action"],
            arguments.get("panel"),
            arguments.get("plugin"),
        )
        arguments["panel"] = panel_widget.PANEL_STR_ID
        arguments["action"] = "/".join(path)
        _check_uuids(panel_widget, list(arguments.get("target_uuids") or []))
    elif name == "load_file":
        panel = arguments.get("panel") or mainwindow.current_panel_name()
        _check_file_to_load(
            _resolve_panel(mainwindow, panel),
            arguments["filename"],
            arguments.get("import_parameters"),
        )
    return arguments


def _object_uuids(mainwindow: DLMainWindow) -> set[str]:
    """Return the UUIDs of the signals and images of the workspace."""
    panels = (mainwindow.signalpanel, mainwindow.imagepanel)
    return {get_uuid(obj) for panel in panels for obj in panel.objmodel}


def _created_objects(
    mainwindow: DLMainWindow, uuids_before: set[str]
) -> list[dict[str, Any]]:
    """Return the signals and images whose UUID is not in ``uuids_before``."""
    panels = (mainwindow.signalpanel, mainwindow.imagepanel)
    return [
        {"uuid": get_uuid(obj), "title": obj.title, "panel": panel.PANEL_STR_ID}
        for panel in panels
        for obj in panel.objmodel
        if get_uuid(obj) not in uuids_before
    ]


def _choice_keys(item, param) -> list[Any] | None:
    """Return the valid keys of a choice item, or None for other items."""
    if not isinstance(item, gds.ChoiceItem):
        return None
    choices = item.get_prop_value("data", param, "choices", [])
    return [choice[0] for choice in choices]


def _set_param_values(param, values: dict[str, Any]) -> None:
    """Set the parameter values given by a client, checking every value.

    Args:
        param: Parameter set to update.
        values: Values keyed by item name.

    Raises:
        ValueError: Unknown item name or invalid value.
    """
    items = {item.get_name(): item for item in param.get_items()}
    pclass = type(param).__name__
    for key, value in values.items():
        item = items.get(key)
        if item is None:
            valid = ", ".join(sorted(items)) or "<none>"
            raise ValueError(
                f"Unknown parameter {key!r} for {pclass} (valid parameters: {valid})."
            )
        if isinstance(item, gds.FloatItem) and isinstance(value, int):
            value = float(value)
        elif (
            isinstance(item, gds.IntItem)
            and isinstance(value, float)
            and value.is_integer()
        ):
            value = int(value)
        keys = _choice_keys(item, param)
        if keys is not None and isinstance(value, list):
            # JSON has no tuple: a list designates the tuple choice of same items
            value = next(
                (k for k in keys if isinstance(k, tuple) and list(k) == value), value
            )
        try:
            setattr(param, key, value)
            stored = item.get_value(param)
            if keys is not None and stored not in keys:
                raise ValueError(f"valid values: {keys}")
            if keys is None and not isinstance(item, gds.BoolItem):
                item.check_value(stored, raise_exception=True)
            elif isinstance(item, gds.BoolItem) and not isinstance(stored, bool):
                raise ValueError("expected a boolean")
        except Exception as exc:  # pylint: disable=broad-except
            raise ValueError(
                f"Invalid value {value!r} for parameter {key!r} of {pclass}: {exc}"
            ) from exc


def _result_entries(obj) -> dict[str, int]:
    """Return the identity of each result stored in the metadata of ``obj``."""
    return {
        key: id(value)
        for key, value in obj.metadata.items()
        if GeometryAdapter.match(key, value) or TableAdapter.match(key, value)
    }


def _apply_operation_non_interactive(
    mainwindow: DLMainWindow, panel_widget, feature, parameters, obj2
) -> dict[str, Any]:
    """Run an operation without any dialog box (e.g. for the MCP server)."""
    processor = panel_widget.processor
    targets = panel_widget.objview.get_sel_objects(include_groups=True)
    if not targets:
        raise ValueError(
            "No target object: pass 'target_uuids' (see 'list_objects') "
            "or select objects in DataLab."
        )
    _check_runs_without_dialog(feature, obj2 is not None)
    param = None
    if feature.paramclass is not None:
        _edit, param = processor.init_param(
            None, feature.paramclass, feature.title, feature.comment
        )
        _set_param_values(param, parameters or {})
    elif parameters:
        raise ValueError(f"Operation {feature.name!r} takes no parameter.")

    uuids_before = _object_uuids(mainwindow)
    results_before = {get_uuid(obj): _result_entries(obj) for obj in targets}
    args = [] if obj2 is None else [obj2]
    with computation_messages_collected() as messages:
        processor.run_feature(feature, *args, param=param, edit=False)
    created = _created_objects(mainwindow, uuids_before)
    new_results = []
    for obj in targets:
        before = results_before[get_uuid(obj)]
        for key, ident in _result_entries(obj).items():
            if before.get(key) != ident:
                new_results.append({"uuid": get_uuid(obj), "result_key": key})
    if messages.errors:
        raise RuntimeError("\n".join(messages.errors))
    output: dict[str, Any] = {
        "operation": feature.name,
        "feature_id": feature.feature_id,
        "panel": panel_widget.PANEL_STR_ID,
        "pattern": feature.pattern,
        "targets": [{"uuid": get_uuid(obj), "title": obj.title} for obj in targets],
        "created_objects": created,
        "new_results": new_results,
    }
    if param is not None:
        output["parameters"] = {
            item.get_name(): json_safe(item.get_value(param))
            for item in param.get_items()
            if not isinstance(item, gds.ButtonItem)
        }
    if messages.warnings:
        output["warnings"] = messages.warnings
    if new_results:
        output["note"] = "Read the new results with 'get_results'."
    return output


def json_safe(value: Any) -> Any:
    """Convert ``value`` to a JSON-serializable value (non-finite floats → None)."""
    if isinstance(value, np.ndarray):
        return [json_safe(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, Enum):
        return value.name
    return str(value)


# =============================================================================
# Results tool
# =============================================================================


def _describe_results(obj) -> list[dict[str, Any]]:
    """Return the analysis results stored in the metadata of ``obj``."""
    units = {"x": obj.xunit or "", "y": obj.yunit or ""}
    if hasattr(obj, "zunit"):
        units["z"] = obj.zunit or ""
    out = []
    for kind, adapter_class in (("geometry", GeometryAdapter), ("table", TableAdapter)):
        for adapter in adapter_class.iterate_from_obj(obj):
            df = adapter.to_dataframe()
            rows = []
            for record in df.to_dict(orient="records"):
                row = {str(k): json_safe(v) for k, v in record.items()}
                if "roi_index" in row:
                    index = row.pop("roi_index")
                    row["roi"] = (
                        None
                        if index is None or index < 0 or obj.roi is None
                        else obj.roi.get_single_roi_title(int(index))
                    )
                rows.append(row)
            entry: dict[str, Any] = {
                "result_key": adapter.metadata_key,
                "kind": kind,
                "title": adapter.title,
                "function": adapter.func_name,
                "rows": rows,
                "object_units": units,
            }
            if kind == "geometry":
                entry["shape"] = adapter.result.kind.value
            out.append(entry)
    return out


def _tool_get_results(
    proxy: LocalProxy,
    mainwindow: DLMainWindow,
    uuids: list[str] | None = None,
    panel: str | None = None,
) -> dict[str, Any]:
    panel_widget = _resolve_panel(mainwindow, panel)
    if uuids:
        _check_uuids(panel_widget, uuids)
        objs = [panel_widget.objmodel[uuid] for uuid in uuids]
    else:
        objs = panel_widget.objview.get_sel_objects(include_groups=True)
    objects = []
    for obj in objs:
        results = _describe_results(obj)
        objects.append(
            {
                "uuid": get_uuid(obj),
                "title": obj.title,
                "has_results": bool(results),
                "results": results,
            }
        )
    return {"panel": panel_widget.PANEL_STR_ID, "objects": objects}


# =============================================================================
# Macro tool
# =============================================================================


def _proxy_public_api() -> set[str]:
    """Return the set of public method names of :class:`BaseProxy`."""
    # pylint: disable-next=import-outside-toplevel
    from datalab.control.baseproxy import BaseProxy  # noqa: WPS433

    return {
        name
        for name, member in inspect.getmembers(BaseProxy, inspect.isfunction)
        if not name.startswith("_")
    }


def _validate_macro_code(code: str) -> list[str]:
    """Validate macro source code statically.

    Returns:
        List of human-readable warnings/errors. Empty list means the code
        looks fine. Syntax errors are returned as a single-element list.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc.msg} (line {exc.lineno})"]

    proxy_names: set[str] = set()
    for node in ast.walk(tree):
        # Detect `proxy = RemoteProxy(...)` / `proxy = LocalProxy(...)`
        if isinstance(node, ast.Assign):
            if (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id in ("RemoteProxy", "LocalProxy")
            ):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        proxy_names.add(tgt.id)
    if not proxy_names:
        proxy_names = {"proxy"}  # heuristic default

    public = _proxy_public_api()
    warnings: list[str] = []
    seen: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in proxy_names
            and node.attr not in public
            and node.attr not in seen
        ):
            seen.add(node.attr)
            warnings.append(
                f"Unknown method 'proxy.{node.attr}' (line {node.lineno}). "
                f"Use 'get_api_help' to see the available methods."
            )
    return warnings


def _wait_macro_finished(macro, console, console_before_len: int, timeout: float):
    """Block until ``macro`` finishes (or ``timeout`` elapses); return output."""
    loop = QC.QEventLoop()
    macro.FINISHED.connect(loop.quit)
    timed_out = {"flag": False}
    if not macro.is_running():
        # The macro failed to start: FINISHED has already been emitted
        output = console.toPlainText()[console_before_len:]
        return output, False

    def _on_timeout() -> None:
        timed_out["flag"] = True
        loop.quit()

    timer = QC.QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(_on_timeout)
    timer.start(int(max(timeout, 0.1) * 1000))
    loop.exec_()
    timer.stop()
    # A timeout or application shutdown can end the loop before FINISHED.
    if macro.is_running():
        macro.stop_and_wait()

    full = console.toPlainText()
    output = full[console_before_len:]
    return output, timed_out["flag"]


def _remote_control_running(mainwindow: DLMainWindow) -> bool:
    """Return True if the remote control server used by macros is running."""
    server = mainwindow.remote_server
    return server.isRunning() and server.port is not None


#: Time kept to return the output of a macro before the caller of the tool gives
#: up waiting for it (seconds)
_MACRO_RESULT_MARGIN = 5.0


def _tool_create_and_run_macro(
    proxy: LocalProxy,
    mainwindow: DLMainWindow,
    title: str,
    code: str,
    autorun: bool = True,
    timeout: float = 30.0,
) -> dict[str, Any]:
    # Static validation FIRST so we don't bother running invalid code.
    warnings = _validate_macro_code(code)
    syntax_errors = [w for w in warnings if w.startswith("SyntaxError")]
    if syntax_errors:
        return {
            "title": title,
            "ok": False,
            "validation_errors": syntax_errors,
            "hint": "Fix the syntax errors and call create_and_run_macro again.",
            # Echo source under ``_macro`` so the chat panel can offer
            # a "Save to Macros" button even when execution failed
            # (the user may want to fix it manually in the Macro panel).
            "_macro": {"title": title, "code": code},
        }
    if autorun and "RemoteProxy" in code and not _remote_control_running(mainwindow):
        return {
            "title": title,
            "ok": False,
            "error": (
                "The macro was not run: it drives DataLab through RemoteProxy, but "
                "the remote control (RPC) server of DataLab is not running."
            ),
            "hint": (
                "Ask the user to enable 'RPC server' in the General tab of the "
                "DataLab settings, then to restart DataLab."
            ),
            "_macro": {"title": title, "code": code},
        }

    macropanel = mainwindow.macropanel
    # Mirror DataLab-Web behaviour: the macro is TRANSIENT by default
    # (not added to the Macro panel). The chat panel surfaces a
    # "Save to Macros" link based on the ``_macro`` payload below so the
    # user can opt in to persisting it.
    # pylint: disable-next=import-outside-toplevel
    from datalab.gui.macroeditor import Macro  # noqa: WPS433

    macro = Macro(macropanel.console, title=title)
    macro.set_code(code)

    result: dict[str, Any] = {
        "title": macro.title,
        "validation_warnings": warnings,
        # Echo the source under ``_macro`` so the AI Assistant chat panel
        # can offer a "Save to Macros" button on user demand. The leading
        # underscore is a hint that the field is UI-only — the LLM should
        # ignore it (it is not part of the macro's actual stdout/stderr).
        "_macro": {"title": macro.title, "code": code},
    }
    if not autorun:
        result["autorun"] = False
        result["note"] = (
            "Macro not executed. The user can save it to the Macro panel "
            "with the 'Save to Macros' link."
        )
        return result

    console = macropanel.console
    before_len = len(console.toPlainText())
    remaining = remaining_call_time()
    limited = remaining is not None and remaining - _MACRO_RESULT_MARGIN < timeout
    if limited:
        timeout = max(remaining - _MACRO_RESULT_MARGIN, 1.0)
    macro.run()
    output, timed_out = _wait_macro_finished(macro, console, before_len, timeout)

    exit_code = macro.get_exit_code()
    # Trim very long outputs to keep token budget reasonable.
    trimmed = output if len(output) <= 4000 else "...[truncated]...\n" + output[-4000:]
    result.update(
        {
            "autorun": True,
            "exit_code": exit_code,
            "ok": (exit_code == 0) and not timed_out,
            "timed_out": timed_out,
            "console_output": trimmed,
        }
    )
    if timed_out and limited:
        result["hint"] = (
            f"Macro stopped after {timeout:g} s: not enough time was left for this "
            "call, including its confirmation. Run it again, or split it into "
            "shorter macros."
        )
    elif timed_out:
        result["hint"] = (
            "Macro did not finish within the timeout. Increase 'timeout' or "
            "simplify the macro."
        )
    elif exit_code != 0:
        result["hint"] = (
            "Macro failed. Read 'console_output' (Python traceback included), "
            "fix the code and call create_and_run_macro again."
        )
    return result


def macro_call_runs_code(arguments: dict[str, Any]) -> bool:
    """Return True if a 'create_and_run_macro' call runs the macro."""
    return arguments.get("autorun", True) is not False


def _tool_get_macro_console_output(
    proxy: LocalProxy,
    mainwindow: DLMainWindow,
    last_n_chars: int = 4000,
) -> dict[str, Any]:
    text = mainwindow.macropanel.console.toPlainText()
    if last_n_chars and len(text) > last_n_chars:
        text = "...[truncated]...\n" + text[-int(last_n_chars) :]
    return {"console_output": text}


# =============================================================================
# API help tool
# =============================================================================


def _format_signature(member) -> str:
    try:
        return str(inspect.signature(member))
    except (TypeError, ValueError):
        return "(...)"


def _members_help(cls, kind: str = "method") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for name, member in sorted(inspect.getmembers(cls)):
        if name.startswith("_"):
            continue
        if kind == "method" and not callable(member):
            continue
        doc = inspect.getdoc(member) or ""
        first = doc.strip().splitlines()[0] if doc else ""
        entry: dict[str, Any] = {"name": name, "doc": first}
        if callable(member):
            entry["signature"] = _format_signature(member)
        out.append(entry)
    return out


def _tool_get_api_help(
    proxy: LocalProxy,
    mainwindow: DLMainWindow,
    symbol: str,
) -> dict[str, Any]:
    sym = symbol.lower()
    if sym in ("proxy", "remoteproxy", "localproxy", "baseproxy"):
        # pylint: disable-next=import-outside-toplevel
        from datalab.control.baseproxy import BaseProxy  # noqa: WPS433

        return {"symbol": "RemoteProxy", "methods": _members_help(BaseProxy)}
    if sym == "signalobj":
        # pylint: disable-next=import-outside-toplevel
        from sigima.objects import SignalObj  # noqa: WPS433

        return {
            "symbol": "SignalObj",
            "attributes": [
                "x",
                "y",
                "dx",
                "dy",
                "title",
                "xunit",
                "yunit",
                "xlabel",
                "ylabel",
                "metadata",
                "roi",
                "uuid",
            ],
            "methods": _members_help(SignalObj),
        }
    if sym == "imageobj":
        # pylint: disable-next=import-outside-toplevel
        from sigima.objects import ImageObj  # noqa: WPS433

        return {
            "symbol": "ImageObj",
            "attributes": [
                "data",
                "title",
                "x0",
                "y0",
                "dx",
                "dy",
                "xunit",
                "yunit",
                "zunit",
                "metadata",
                "roi",
                "uuid",
            ],
            "methods": _members_help(ImageObj),
        }
    if sym in ("sigima.params", "params"):
        # pylint: disable-next=import-outside-toplevel
        import sigima.params as sp  # noqa: WPS433

        names = sorted(n for n in dir(sp) if n.endswith("Param"))
        return {"symbol": "sigima.params", "param_classes": names}
    raise ValueError(
        f"Unknown symbol {symbol!r}. Use one of: "
        "'proxy', 'SignalObj', 'ImageObj', 'sigima.params'."
    )


# =============================================================================
# View capture tool (multimodal)
# =============================================================================


def _tool_capture_view(
    proxy: LocalProxy,
    mainwindow: DLMainWindow,
    panel: str | None = None,
) -> ToolResult:
    panel_widget = _resolve_panel(mainwindow, panel)
    plotwidget = panel_widget.plothandler.plotwidget
    pixmap: QG.QPixmap = plotwidget.grab()
    if pixmap.isNull():
        return ToolResult(ok=False, error="Failed to grab plot widget pixmap.")

    buf = QC.QBuffer()
    buf.open(QC.QBuffer.WriteOnly)
    pixmap.save(buf, "PNG")
    b64 = base64.b64encode(bytes(buf.data())).decode("ascii")
    buf.close()

    panel_id = panel_widget.PANEL_STR_ID
    summary = {
        "panel": panel_id,
        "size": [pixmap.width(), pixmap.height()],
        "format": "image/png",
        "note": ("Screenshot follows in the next user message as an image block."),
    }
    followup = ChatMessage(
        role="user",
        content=[
            {
                "type": "text",
                "text": (
                    f"Here is the current view of the {panel_id} panel "
                    "(captured via 'capture_view'):"
                ),
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"},
            },
        ],
    )
    return ToolResult(
        ok=True,
        data=summary,
        followup_messages=[followup],
        images=[("image/png", b64)],
    )


# =============================================================================
# Schema definitions
# =============================================================================


_PANEL_PARAM = {
    "type": "string",
    "enum": ["signal", "image"],
    "description": "Target panel name. Defaults to the currently active panel.",
}


def build_default_registry(expose_macro_tool: bool = True) -> ToolRegistry:
    """Build the default tool registry exposed to the LLM.

    Args:
        expose_macro_tool: If True (default), register the
         ``create_and_run_macro`` tool, which lets the LLM execute arbitrary
         Python code with full ``RemoteProxy`` access (still gated by the
         confirmation dialog). Set to False to hide this tool from the LLM
         entirely — useful in environments where macro execution by the AI
         is considered too risky.
    """
    reg = ToolRegistry()

    reg.register(
        Tool(
            name="list_objects",
            description=(
                "List objects (signals or images) in a DataLab panel. "
                "Returns titles and UUIDs."
            ),
            parameters={
                "type": "object",
                "properties": {"panel": _PANEL_PARAM},
                "additionalProperties": False,
            },
            handler=_tool_list_objects,
            readonly=True,
        )
    )
    reg.register(
        Tool(
            name="get_current_panel",
            description="Return the name of the currently active panel.",
            parameters={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            handler=_tool_get_current_panel,
            readonly=True,
        )
    )
    reg.register(
        Tool(
            name="get_object_info",
            description=(
                "Return detailed information about a signal or image object: "
                "shape, dtype, ranges, units, ROI count, metadata."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "nb_id_title": {
                        "type": ["string", "integer", "null"],
                        "description": (
                            "Object UUID, title or 1-based index. "
                            "Defaults to the current object."
                        ),
                    },
                    "panel": _PANEL_PARAM,
                },
                "additionalProperties": False,
            },
            handler=_tool_get_object_info,
            readonly=True,
        )
    )
    reg.register(
        Tool(
            name="list_available_operations",
            description=(
                "List all computation features registered in a panel processor. "
                "Each entry includes the operation name, title, pattern "
                "(1_to_1, 1_to_0, n_to_1, 2_to_1, 1_to_n) and its parameter "
                "fields, suitable for calling 'apply_operation'."
            ),
            parameters={
                "type": "object",
                "properties": {"panel": _PANEL_PARAM},
                "additionalProperties": False,
            },
            handler=_tool_list_available_operations,
            readonly=True,
        )
    )
    reg.register(
        Tool(
            name="list_plugin_actions",
            description=(
                "List menu actions contributed by registered DataLab plugins. "
                "Each entry includes the hosting panel, the plugin name, the "
                "full menu path (e.g. 'ASNR – Analyse spectrale/Correction/"
                "Corriger le spectre…'), the leaf action title, the current "
                "enabled state and the tooltip. Use this BEFORE calling "
                "'trigger_plugin_action' so you can pick the right action."
            ),
            parameters={
                "type": "object",
                "properties": {"panel": _PANEL_PARAM},
                "additionalProperties": False,
            },
            handler=_tool_list_plugin_actions,
            readonly=True,
        )
    )
    reg.register(
        Tool(
            name="trigger_plugin_action",
            description=(
                "Trigger a plugin menu action by its title or its full menu "
                "path (as returned by 'list_plugin_actions'). Use this when "
                "the user asks for a feature provided by a plugin (e.g. "
                "'corrige le spectre avec le plugin ASNR'). The action runs "
                "synchronously on the panel hosting it, on the objects given "
                "by 'target_uuids' (default: the current selection). Some "
                "actions open dialogs that the user completes in DataLab. "
                "Returns the objects created by the action."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "description": (
                            "Action title or full menu path "
                            "(e.g. 'Corriger le spectre' or "
                            "'ASNR – Analyse spectrale/Correction/"
                            "Corriger le spectre')."
                        ),
                    },
                    "plugin": {
                        "type": ["string", "null"],
                        "description": (
                            "Optional plugin name to disambiguate when "
                            "several plugins expose actions with similar "
                            "titles."
                        ),
                    },
                    "panel": _PANEL_PARAM,
                    "target_uuids": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                        "description": (
                            "UUIDs of the objects to select before triggering "
                            "the action (see 'list_objects'). Defaults to the "
                            "current selection."
                        ),
                    },
                },
                "required": ["action"],
                "additionalProperties": False,
            },
            handler=_tool_trigger_plugin_action,
            open_world=True,
        )
    )
    reg.register(
        Tool(
            name="create_synthetic_signal",
            description=(
                "Create a synthetic signal and add it to the signal panel. "
                "Supported kinds: 'sin', 'cos', 'gauss', 'noise', 'ramp'."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "kind": {
                        "type": "string",
                        "enum": ["sin", "cos", "gauss", "noise", "ramp"],
                        "default": "sin",
                    },
                    "npoints": {"type": "integer", "minimum": 2, "default": 1024},
                    "xmin": {"type": "number", "default": 0.0},
                    "xmax": {"type": "number", "default": 1.0},
                    "frequency": {"type": "number", "default": 10.0},
                    "amplitude": {"type": "number", "default": 1.0},
                    "offset": {"type": "number", "default": 0.0},
                    "noise_level": {"type": "number", "default": 0.0},
                },
                "required": ["title"],
                "additionalProperties": False,
            },
            handler=_tool_create_synthetic_signal,
        )
    )
    reg.register(
        Tool(
            name="create_synthetic_image",
            description=(
                "Create a synthetic image and add it to the image panel. "
                "Supported kinds: 'gauss2d', 'ramp', 'noise', 'checker'."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "kind": {
                        "type": "string",
                        "enum": ["gauss2d", "ramp", "noise", "checker"],
                        "default": "gauss2d",
                    },
                    "width": {"type": "integer", "minimum": 2, "default": 256},
                    "height": {"type": "integer", "minimum": 2, "default": 256},
                    "amplitude": {"type": "number", "default": 1.0},
                    "sigma": {"type": "number", "default": 32.0},
                    "noise_level": {"type": "number", "default": 0.0},
                },
                "required": ["title"],
                "additionalProperties": False,
            },
            handler=_tool_create_synthetic_image,
        )
    )
    reg.register(
        Tool(
            name="load_file",
            description=(
                "Load a signal or image file into DataLab, given the absolute "
                "path of the file on the computer running DataLab. The file "
                "format is auto-detected based on the filename extension. "
                "Headerless RAW image files (*.raw) require 'import_parameters' "
                "describing their binary layout. Returns the loaded objects."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "panel": _PANEL_PARAM,
                    "import_parameters": {
                        "type": "object",
                        "description": (
                            "RAW image import parameters (image panel only). "
                            "Omitted fields keep their default value."
                        ),
                        "properties": {
                            "dtype": {"type": "string", "enum": list(RAW_DTYPES)},
                            "width": {"type": "integer", "minimum": 1},
                            "height": {"type": "integer", "minimum": 1},
                            "offset": {
                                "type": "integer",
                                "minimum": 0,
                                "description": "Bytes before the first image.",
                            },
                            "count": {
                                "type": "integer",
                                "minimum": 1,
                                "description": "Number of images in the file.",
                            },
                            "gap": {
                                "type": "integer",
                                "minimum": 0,
                                "description": "Bytes between consecutive images.",
                            },
                            "little_endian": {"type": "boolean"},
                            "white_is_zero": {"type": "boolean"},
                        },
                        "additionalProperties": False,
                    },
                },
                "required": ["filename"],
                "additionalProperties": False,
            },
            handler=_tool_load_file,
        )
    )
    reg.register(
        Tool(
            name="apply_operation",
            description=(
                "Apply a registered computation feature to the current selection. "
                "Use 'list_available_operations' first to discover the operation "
                "name and its parameter fields. Pass parameter values as a dict "
                "matching the parameter class field names."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Operation name (e.g. 'normalize').",
                    },
                    "parameters": {
                        "type": "object",
                        "description": (
                            "Parameter values keyed by field name "
                            "(see 'list_available_operations')."
                        ),
                        "additionalProperties": True,
                    },
                    "panel": _PANEL_PARAM,
                    "target_uuid": {
                        "type": ["string", "null"],
                        "description": (
                            "If provided, select this object before running the "
                            "operation."
                        ),
                    },
                    "target_uuids": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                        "description": (
                            "UUIDs of the objects to process (see 'list_objects'). "
                            "Defaults to the current selection."
                        ),
                    },
                    "operand_uuid": {
                        "type": ["string", "null"],
                        "description": (
                            "UUID of the second operand, for the operations of "
                            "pattern 2_to_1 (e.g. 'difference')."
                        ),
                    },
                },
                "required": ["name"],
                "additionalProperties": False,
            },
            handler=_tool_apply_operation,
        )
    )
    reg.register(
        Tool(
            name="get_results",
            description=(
                "Return the analysis results (e.g. FWHM, centroid, statistics) "
                "stored on objects, with their rows and the units of the object. "
                "Analyses of pattern 1_to_0 run by 'apply_operation' store their "
                "results this way."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "uuids": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                        "description": (
                            "UUIDs of the objects. Defaults to the current selection."
                        ),
                    },
                    "panel": _PANEL_PARAM,
                },
                "additionalProperties": False,
            },
            handler=_tool_get_results,
            readonly=True,
        )
    )
    if expose_macro_tool:
        reg.register(
            Tool(
                name="create_and_run_macro",
                description=(
                    "Run an arbitrary Python macro against the workspace and "
                    "return its console output (stdout + stderr, including "
                    "Python tracebacks) and exit code. The macro has access "
                    "to 'datalab.control.proxy.RemoteProxy' to drive "
                    "DataLab. The code is statically validated (syntax + "
                    "unknown 'proxy.*' methods) before execution. The run "
                    "is TRANSIENT by default — the macro is NOT added to "
                    "the Macro panel; the user can opt in via a "
                    "'Save to Macros' link surfaced on the result, so always "
                    "pick a short, descriptive title (e.g. 'Generate "
                    "super-Gaussian'). Set 'autorun' to false when the user "
                    "asks you to write (not run) a macro: the code is then "
                    "only validated and offered through the 'Save to Macros' "
                    "link, without being executed. Use this for complex "
                    "multi-step scripts; prefer 'apply_operation' for atomic "
                    "actions. If 'ok' is False, read 'console_output' or "
                    "'validation_errors' and try again."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "code": {
                            "type": "string",
                            "description": "Full Python source code of the macro.",
                        },
                        "autorun": {
                            "type": "boolean",
                            "default": True,
                            "description": (
                                "Run the macro (default true). Set to false "
                                "to only validate the code and offer it to "
                                "the user for saving to the Macro panel, "
                                "without executing it."
                            ),
                        },
                        "timeout": {
                            "type": "number",
                            "default": 30.0,
                            "description": (
                                "Maximum number of seconds to wait "
                                "for the macro to finish."
                            ),
                        },
                    },
                    "required": ["title", "code"],
                    "additionalProperties": False,
                },
                handler=_tool_create_and_run_macro,
                executes_code=macro_call_runs_code,
                open_world=True,
            )
        )
    reg.register(
        Tool(
            name="get_macro_console_output",
            description=(
                "Return the current contents of the Macro panel console "
                "(includes prior macro runs)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "last_n_chars": {"type": "integer", "default": 4000},
                },
                "additionalProperties": False,
            },
            handler=_tool_get_macro_console_output,
            readonly=True,
        )
    )
    reg.register(
        Tool(
            name="get_api_help",
            description=(
                "Return the public API of DataLab objects: methods of "
                "RemoteProxy, attributes/methods of SignalObj or ImageObj, or "
                "the list of available 'sigima.params' parameter classes. "
                "Call this BEFORE writing a macro that uses unfamiliar methods "
                "to avoid hallucinating attribute names."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "enum": [
                            "proxy",
                            "SignalObj",
                            "ImageObj",
                            "sigima.params",
                        ],
                    }
                },
                "required": ["symbol"],
                "additionalProperties": False,
            },
            handler=_tool_get_api_help,
            readonly=True,
        )
    )
    reg.register(
        Tool(
            name="capture_view",
            description=(
                "Grab a PNG screenshot of the current signal or image plot "
                "widget and inject it as an image into the conversation, so "
                "that the assistant can visually inspect the data (signal "
                "shape, image appearance, presence of artefacts, result of a "
                "processing step, etc.). Requires a multimodal-capable model."
            ),
            parameters={
                "type": "object",
                "properties": {"panel": _PANEL_PARAM},
                "additionalProperties": False,
            },
            handler=_tool_capture_view,
            readonly=True,
        )
    )

    return reg

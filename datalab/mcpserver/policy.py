# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
Exposure policy of the MCP server: which tools external assistants may call.

External assistants get the tools of the AI Assistant panel. The macro tool is
published while the "Allow AI to create and run macros" option of the AI
Assistant is enabled; a change of this option applies to the next requests,
without restarting the server. External assistants have no "Save to Macros"
link: called without running the macro, the macro tool adds it to the Macro
panel instead.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import TYPE_CHECKING, Any

from datalab.aiassistant.tools.builtin import build_default_registry
from datalab.aiassistant.tools.registry import Tool, ToolRegistry
from datalab.config import Conf
from datalab.mcpserver import DEFAULT_CALL_TIMEOUT

if TYPE_CHECKING:
    from datalab.control.proxy import LocalProxy
    from datalab.gui.main import DLMainWindow

#: Name of the tool running macros
MACRO_TOOL = "create_and_run_macro"

MACRO_DESCRIPTION = (
    "Run a Python macro on the DataLab session and return its console output "
    "(stdout + stderr, including Python tracebacks) and exit code. The macro runs "
    "in a separate Python process on the computer running DataLab, and drives "
    "DataLab with 'datalab.control.proxy.RemoteProxy' (call 'get_api_help' with "
    "symbol 'proxy' first). The code is statically validated (syntax + unknown "
    "'proxy.*' methods) before execution, and the user confirms every run in "
    "DataLab. The run is TRANSIENT: the macro is NOT added to the Macro panel. "
    "Set 'autorun' to false to add the macro to the Macro panel without running "
    "it, e.g. when the user asks you to write (not run) a macro; always pick a "
    "short, descriptive title (e.g. 'Generate super-Gaussian'). Use this for "
    "complex multi-step scripts; prefer 'apply_operation' for atomic actions. If "
    "'ok' is False, read 'console_output', 'validation_errors' or 'error' and try "
    "again."
)


def unpublished_reason(name: str) -> str | None:
    """Return why the tool ``name`` is not published now, or None if it is.

    Args:
        name: Tool name.
    """
    # No default value: a default would initialize the option, possibly from the
    # thread of the server
    if name == MACRO_TOOL and not Conf.ai_expose_macro_tool.get():
        return (
            "Running macros is disabled in DataLab: the user can enable 'Allow AI "
            "to create and run macros (Python code)' in the AI Assistant tab of the "
            "DataLab settings."
        )
    return None


def published_tools(registry: ToolRegistry) -> list[Tool]:
    """Return the tools of ``registry`` published now."""
    return [
        tool
        for name, tool in registry.tools.items()
        if unpublished_reason(name) is None
    ]


def _adapt_macro_tool(tool: Tool) -> Tool:
    """Return the macro tool of the AI Assistant adapted to external assistants."""
    run_macro = tool.handler

    def handler(
        proxy: LocalProxy,
        mainwindow: DLMainWindow,
        title: str,
        code: str,
        autorun: bool = True,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        result = run_macro(proxy, mainwindow, title, code, autorun, timeout)
        # The source of the macro is used by the "Save to Macros" link of the
        # AI Assistant panel only
        result.pop("_macro", None)
        if autorun or result.get("ok") is False:
            return result
        mainwindow.macropanel.add_macro_with_code(title, code, source="mcp")
        result["note"] = (
            "Macro added to the Macro panel of DataLab, without running it."
        )
        return result

    parameters = copy.deepcopy(tool.parameters)
    properties = parameters["properties"]
    properties["autorun"]["description"] = (
        "Run the macro (default true). Set to false to add the macro to the "
        "Macro panel of DataLab without running it."
    )
    properties["timeout"]["description"] = (
        "Maximum number of seconds to wait for the macro to finish. The whole "
        f"call, including its confirmation, is limited to {DEFAULT_CALL_TIMEOUT:g} "
        "seconds."
    )
    return dataclasses.replace(
        tool, description=MACRO_DESCRIPTION, parameters=parameters, handler=handler
    )


def build_mcp_registry() -> ToolRegistry:
    """Return the registry of the tools of the MCP server.

    It contains every tool, including the macro tool: :func:`published_tools` and
    :func:`unpublished_reason` tell which tools are published now.
    """
    registry = build_default_registry(expose_macro_tool=True)
    registry.tools[MACRO_TOOL] = _adapt_macro_tool(registry.get(MACRO_TOOL))
    return registry

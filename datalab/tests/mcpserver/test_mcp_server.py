# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
Acceptance tests of the MCP server, with the client of the official MCP SDK.

The client runs in a thread of its own while the test processes the Qt events, as
an external assistant does with a live DataLab session.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from qtpy import QtCore as QC
from qtpy import QtWidgets as QW

pytest.importorskip("mcp")

# pylint: disable=wrong-import-position,wrong-import-order
import httpx  # noqa: E402
from mcp import ClientSession, types  # noqa: E402
from mcp.client.stdio import StdioServerParameters, stdio_client  # noqa: E402
from mcp.client.streamable_http import streamable_http_client  # noqa: E402
from sigimax.mainwindow import SGMXMainWindow  # noqa: E402

from datalab.aiassistant.tools.builtin import build_default_registry  # noqa: E402
from datalab.aiassistant.widgets.toolconfirmdialog import (  # noqa: E402
    ToolConfirmDialog,
)
from datalab.config import Conf  # noqa: E402
from datalab.gui import main as main_module  # noqa: E402
from datalab.gui.actionhandler import ActionCategory  # noqa: E402
from datalab.mcpserver import app as app_module  # noqa: E402
from datalab.mcpserver import auth, connection  # noqa: E402
from datalab.mcpserver import controller as controller_module
from datalab.mcpserver.actions import bridge_command, stdio_configuration  # noqa: E402
from datalab.mcpserver.controller import McpServerController  # noqa: E402
from datalab.mcpserver.policy import MACRO_TOOL  # noqa: E402
from datalab.objectmodel import get_uuid  # noqa: E402
from datalab.tests import datalab_test_app_context  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_server(tmp_path, monkeypatch):
    """Keep the user's token and connection files untouched."""
    monkeypatch.setattr(auth, "get_token_file_path", lambda: str(tmp_path / "token"))
    monkeypatch.setattr(
        controller_module, "get_connection_file_path", lambda: tmp_path / "connection"
    )
    monkeypatch.delenv("DATALAB_MCP_PORT", raising=False)
    monkeypatch.delenv("DATALAB_MCP_TOKEN", raising=False)
    monkeypatch.delenv("DATALAB_MCP_ENABLED", raising=False)


class Confirmations:
    """Answers of the confirmation dialog, recorded instead of shown."""

    def __init__(self) -> None:
        self.answer = True
        self.calls: list[tuple[str, dict, str | None]] = []

    def confirm(self, tool, arguments, _parent=None, source=None) -> bool:
        """Record the confirmation request and return the answer."""
        self.calls.append((tool.name, arguments, source))
        return self.answer


@pytest.fixture(name="confirmations")
def fixture_confirmations(monkeypatch) -> Confirmations:
    """Replace the confirmation dialog."""
    confirmations = Confirmations()
    monkeypatch.setattr(ToolConfirmDialog, "confirm", confirmations.confirm)
    return confirmations


@pytest.fixture(name="isolated_macro_caches")
def fixture_isolated_macro_caches(tmp_path, monkeypatch) -> None:
    """Keep the user's recent-macro and recovery caches untouched."""

    def fake_path(filename: str) -> str:
        return str(tmp_path / filename)

    for module in ("recentmacros", "macrorecovery"):
        monkeypatch.setattr(
            f"datalab.utils.{module}.Configuration.get_path",
            staticmethod(fake_path),
        )


def run_in_client_thread(coro_factory, timeout: float = 60.0) -> Any:
    """Run a coroutine in a client thread, processing the Qt events meanwhile."""
    outcome: dict[str, Any] = {}

    def target() -> None:
        try:
            outcome["value"] = asyncio.run(coro_factory())
        except BaseException as exc:  # pylint: disable=broad-exception-caught
            outcome["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    deadline = time.monotonic() + timeout
    while thread.is_alive():
        assert time.monotonic() < deadline, "MCP client timed out"
        QW.QApplication.processEvents()
        time.sleep(0.005)
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def with_session(controller: McpServerController, func, token: str | None = None):
    """Run ``func(session)`` with an initialized MCP client session."""
    url, token = controller.url, token or controller.token

    async def run() -> Any:
        headers = {"Authorization": f"Bearer {token}"}
        async with httpx.AsyncClient(headers=headers, timeout=60.0) as http:
            async with streamable_http_client(url, http_client=http) as streams:
                async with ClientSession(streams[0], streams[1]) as session:
                    await session.initialize()
                    return await func(session)

    return run_in_client_thread(run)


def call_tools(controller: McpServerController, *calls: tuple[str, dict]) -> list:
    """Call tools in one session and return their results."""

    async def run(session: ClientSession) -> list:
        return [await session.call_tool(name, args) for name, args in calls]

    return with_session(controller, run)


def call_tool(controller: McpServerController, name: str, args: dict | None = None):
    """Call one tool and return its result."""
    return call_tools(controller, (name, args or {}))[0]


def error_text(result) -> str:
    """Return the error message of a failed result."""
    assert result.isError
    return result.content[0].text


@contextmanager
def running_server(win, port: int | None = None) -> Iterator[McpServerController]:
    """Start the MCP server of ``win``, and stop it on exit."""
    controller = McpServerController(win)
    controller.start(port)
    try:
        yield controller
    finally:
        controller.stop()


def add_signal(win, title: str, x: np.ndarray, y: np.ndarray, xunit: str = "") -> str:
    """Add a signal and return its UUID."""
    win.add_signal(title, x, y, xunit=xunit)
    return get_uuid(win.signalpanel.objview.get_current_object())


async def initialize_http_session(
    client: httpx.AsyncClient, url: str
) -> dict[str, str]:
    """Initialize an MCP session and return its session header."""
    response = await client.post(
        url,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "HTTP test", "version": "1"},
            },
        },
    )
    assert response.status_code == 200
    session = {"mcp-session-id": response.headers["mcp-session-id"]}
    response = await client.post(
        url,
        headers=session,
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
    )
    assert response.status_code == 202
    return session


def test_published_tools_and_list_objects(confirmations: Confirmations) -> None:
    """The client discovers the published tools and tells apart homonyms."""
    with datalab_test_app_context(console=False) as win:
        x = np.linspace(0, 1, 100)
        uuid1 = add_signal(win, "Same title", x, np.sin(x))
        uuid2 = add_signal(win, "Same title", x, np.cos(x))
        with running_server(win) as controller:

            async def run(session: ClientSession):
                tools = (await session.list_tools()).tools
                listing = await session.call_tool("list_objects", {"panel": "signal"})
                return tools, listing

            tools, listing = with_session(controller, run)
        expected = set(build_default_registry().tools)
        assert {tool.name for tool in tools} == expected
        annotations = {tool.name: tool.annotations for tool in tools}
        assert annotations["list_objects"].readOnlyHint is True
        assert annotations["apply_operation"].readOnlyHint is False
        assert annotations["apply_operation"].openWorldHint is False
        assert annotations[MACRO_TOOL].openWorldHint is True
        assert annotations["trigger_plugin_action"].openWorldHint is True
        objects = listing.structuredContent["objects"]
        assert [obj["uuid"] for obj in objects] == [uuid1, uuid2]
        assert confirmations.calls == []  # Read-only tools are approved


@pytest.mark.parametrize("body_kind", ["empty", "content", "chunked"])
def test_http_session_termination_closes_sse(caplog, body_kind: str) -> None:
    """A valid DELETE closes the open SSE stream; refused requests leave it open."""
    with datalab_test_app_context(console=False) as win:
        with running_server(win) as controller:
            url = controller.url
            assert url is not None

            async def run() -> None:
                headers = {
                    "Authorization": f"Bearer {controller.token}",
                    "Accept": "application/json, text/event-stream",
                }
                async with httpx.AsyncClient(headers=headers, timeout=10.0) as client:

                    async def terminate(session: dict[str, str]) -> httpx.Response:
                        async def chunks() -> AsyncIterator[bytes]:
                            yield b"first "
                            yield b"second"

                        content: bytes | AsyncIterator[bytes] | None = None
                        if body_kind == "content":
                            content = b"first second"
                        elif body_kind == "chunked":
                            content = chunks()
                        response = await client.request(
                            "DELETE", url, headers=session, content=content
                        )
                        if body_kind == "chunked":
                            assert response.request.headers["transfer-encoding"] == (
                                "chunked"
                            )
                        return response

                    session = await initialize_http_session(client, url)
                    other_session = await initialize_http_session(client, url)
                    async with (
                        client.stream(
                            "GET",
                            controller.url,
                            headers={**session, "Accept": "text/event-stream"},
                        ) as stream,
                        client.stream(
                            "GET",
                            controller.url,
                            headers={**other_session, "Accept": "text/event-stream"},
                        ) as other_stream,
                    ):
                        assert stream.status_code == 200
                        assert other_stream.status_code == 200
                        response = await client.post(
                            controller.url,
                            headers=session,
                            json={"jsonrpc": "2.0", "id": 2, "method": "ping"},
                        )
                        assert response.status_code == 200
                        response = await client.delete(
                            controller.url,
                            headers={**session, "mcp-protocol-version": "invalid"},
                        )
                        assert response.status_code == 400
                        response = await client.delete(
                            controller.url,
                            headers={**session, "Authorization": "Bearer invalid"},
                        )
                        assert response.status_code == 403
                        response = await client.delete(
                            url,
                            headers=[
                                ("mcp-session-id", session["mcp-session-id"]),
                                ("origin", "https://invalid.example"),
                                ("origin", url.removesuffix("/mcp")),
                            ],
                        )
                        assert response.status_code == 403
                        async with client.stream(
                            "GET",
                            controller.url,
                            headers={**session, "Accept": "text/event-stream"},
                        ) as duplicate:
                            assert duplicate.status_code == 409
                        response = await terminate(session)
                        assert response.status_code == 200
                        await stream.aread()
                        response = await client.post(
                            controller.url,
                            headers=other_session,
                            json={"jsonrpc": "2.0", "id": 3, "method": "ping"},
                        )
                        assert response.status_code == 200
                        async with client.stream(
                            "GET",
                            controller.url,
                            headers={**other_session, "Accept": "text/event-stream"},
                        ) as duplicate:
                            assert duplicate.status_code == 409
                        response = await terminate(other_session)
                        assert response.status_code == 200
                        await other_stream.aread()
                    response = await client.post(
                        controller.url,
                        headers=session,
                        json={"jsonrpc": "2.0", "id": 3, "method": "ping"},
                    )
                    assert response.status_code == 404

            run_in_client_thread(run)
        assert "Error in standalone SSE writer" not in caplog.text


def test_oversized_termination_does_not_close_sse(monkeypatch, caplog) -> None:
    """The SDK's body limit rejects both fixed-length and chunked DELETEs."""
    if not hasattr(app_module.transport_security, "RequestBodyLimitMiddleware"):
        pytest.skip("This MCP SDK does not limit request bodies")

    manager_type = app_module.StreamableHTTPSessionManager
    limit = 1024

    def limited_manager(**kwargs):
        kwargs["max_request_body_size"] = limit
        return manager_type(**kwargs)

    monkeypatch.setattr(app_module, "StreamableHTTPSessionManager", limited_manager)
    with datalab_test_app_context(console=False) as win:
        with running_server(win) as controller:
            url = controller.url
            assert url is not None

            async def run() -> None:
                headers = {
                    "Authorization": f"Bearer {controller.token}",
                    "Accept": "application/json, text/event-stream",
                }
                async with httpx.AsyncClient(headers=headers, timeout=10.0) as client:
                    session = await initialize_http_session(client, url)
                    async with client.stream(
                        "GET",
                        url,
                        headers={**session, "Accept": "text/event-stream"},
                    ) as stream:
                        assert stream.status_code == 200

                        async def chunks() -> AsyncIterator[bytes]:
                            yield b"x" * limit
                            yield b"x"

                        for content in (b"x" * (limit + 1), chunks()):
                            response = await client.request(
                                "DELETE", url, headers=session, content=content
                            )
                            assert response.status_code == 413
                            async with client.stream(
                                "GET",
                                url,
                                headers={**session, "Accept": "text/event-stream"},
                            ) as duplicate:
                                assert duplicate.status_code == 409
                        response = await client.delete(url, headers=session)
                        assert response.status_code == 200
                        await stream.aread()

            run_in_client_thread(run)
        assert "Error in standalone SSE writer" not in caplog.text


@pytest.mark.parametrize("concurrent_method", ["GET", "DELETE"])
@pytest.mark.parametrize("headers_sent", [False, True])
def test_requests_wait_for_session_termination(
    headers_sent: bool, concurrent_method: str
) -> None:
    """Concurrent GET and DELETE requests wait for session termination."""

    async def run() -> None:
        get_started = asyncio.Event()
        delete_started = asyncio.Event()
        finish_delete = asyncio.Event()
        calls: list[str] = []
        deleted = False

        class SessionManager(app_module.StreamableHTTPSessionManager):
            def __init__(self) -> None:
                if hasattr(app_module.transport_security, "RequestBodyLimitMiddleware"):
                    self.max_request_body_size = 1024

            async def handle_request(self, scope, receive, send) -> None:
                nonlocal deleted
                calls.append(scope["method"])
                if deleted:
                    await send({"type": "http.response.start", "status": 404})
                    await send({"type": "http.response.body", "body": b""})
                elif scope["method"] == "GET":
                    get_started.set()
                    await send({"type": "http.response.start", "status": 200})
                    await asyncio.Event().wait()
                else:
                    delete_started.set()
                    await finish_delete.wait()
                    deleted = True
                    await send({"type": "http.response.start", "status": 200})
                    await send({"type": "http.response.body", "body": b""})

        settings = app_module.TransportSecuritySettings(
            enable_dns_rebinding_protection=False
        )
        endpoint = app_module._McpEndpoint(SessionManager(), settings)
        responses: list[dict] = []
        blocked_start = False

        async def receive():
            return {"type": "http.request", "body": b""}

        async def send(message) -> None:
            nonlocal blocked_start
            if (
                not headers_sent
                and not blocked_start
                and message["type"] == "http.response.start"
                and message["status"] == 200
            ):
                blocked_start = True
                await asyncio.Event().wait()
            responses.append(message)

        headers = [(b"mcp-session-id", b"session")]
        get = {"type": "http", "method": "GET", "headers": headers}
        delete = {"type": "http", "method": "DELETE", "headers": headers}
        first = asyncio.create_task(endpoint(get, receive, send))
        await asyncio.wait_for(get_started.wait(), 5)
        terminating = asyncio.create_task(endpoint(delete, receive, send))
        await asyncio.wait_for(delete_started.wait(), 5)
        assert responses[0]["status"] == (200 if headers_sent else 204)
        second = asyncio.create_task(
            endpoint(get if concurrent_method == "GET" else delete, receive, send)
        )
        await asyncio.sleep(0)
        assert calls == ["GET", "DELETE"]
        finish_delete.set()
        await asyncio.wait_for(asyncio.gather(first, terminating, second), 5)
        assert calls == ["GET", "DELETE", concurrent_method]
        assert responses[-2]["status"] == 404

    asyncio.run(run())


def test_fft_with_explicit_target(confirmations: Confirmations) -> None:
    """An operation runs on the target, after confirmation, without dialog."""
    with datalab_test_app_context(console=False) as win:
        x = np.arange(1024) / 1024.0
        target = add_signal(win, "Sine 64 Hz", x, np.sin(2 * np.pi * 64 * x))
        add_signal(win, "Other", x, np.zeros_like(x))  # Selected object
        with running_server(win) as controller:
            result = call_tool(
                controller, "apply_operation", {"name": "fft", "target_uuids": [target]}
            )
        assert not result.isError, result.content[0].text
        output = result.structuredContent
        assert [obj["uuid"] for obj in output["targets"]] == [target]
        (created,) = output["created_objects"]
        fft = win.signalpanel.objmodel[created["uuid"]]
        assert abs(fft.x[np.argmax(np.abs(fft.y))]) == pytest.approx(64.0)
        ((tool_name, arguments, source),) = confirmations.calls
        assert tool_name == "apply_operation" and source
        assert arguments["target_uuids"] == [target]


@pytest.mark.usefixtures("confirmations")
def test_fwhm_results_and_units() -> None:
    """An analysis reports its new results, read with their units."""
    with datalab_test_app_context(console=False) as win:
        x = np.arange(-20.0, 20.0, 0.02)
        uuid = add_signal(win, "Pulse", x, np.exp(-(x**2) / 8.0), xunit="ns")
        with running_server(win) as controller:
            applied, read = call_tools(
                controller,
                (
                    "apply_operation",
                    {"name": "fwhm", "parameters": {"method": "gauss"}},
                ),
                ("get_results", {"uuids": [uuid]}),
            )
        assert not applied.isError, applied.content[0].text
        assert applied.structuredContent["new_results"]
        assert applied.structuredContent["parameters"]["method"] == "gauss"
        (obj,) = read.structuredContent["objects"]
        (entry,) = obj["results"]
        assert entry["object_units"]["x"] == "ns"
        assert entry["rows"][0]["Δx"] == pytest.approx(4.70964, abs=1e-4)
        assert entry["rows"][0]["roi"] is None


def test_refusal_and_errors(confirmations: Confirmations) -> None:
    """Refused, invalid and unpublished calls are errors with their kind."""
    with datalab_test_app_context(console=False) as win:
        x = np.linspace(0, 1, 100)
        uuid = add_signal(win, "Signal", x, np.sin(x))
        confirmations.answer = False
        with running_server(win) as controller:
            refused, invalid, unknown, wrong_param, bad_uuid = call_tools(
                controller,
                ("apply_operation", {"name": "fft", "target_uuids": [uuid]}),
                ("apply_operation", {"name": "fft", "target_uuids": "x"}),
                ("no_such_tool", {}),
                ("list_objects", {"panel": "spectrum"}),
                ("apply_operation", {"name": "fft", "target_uuids": ["nope"]}),
            )
        assert error_text(refused).startswith("refused:")
        assert error_text(invalid).startswith("invalid:")
        assert error_text(unknown).startswith("unknown_tool:")
        assert error_text(wrong_param).startswith("invalid:")
        assert error_text(bad_uuid).startswith("invalid:")
        assert len(win.signalpanel.objmodel) == 1


def test_invalid_operation_parameters(confirmations: Confirmations) -> None:
    """Unknown operations and invalid parameters are refused before confirmation."""
    with datalab_test_app_context(console=False) as win:
        x = np.linspace(0, 1, 100)
        uuid = add_signal(win, "Signal", x, np.sin(x))
        with running_server(win) as controller:
            unknown, invalid, operation = call_tools(
                controller,
                ("apply_operation", {"name": "fwhm", "parameters": {"wrong": 1}}),
                (
                    "apply_operation",
                    {"name": "fwhm", "parameters": {"method": "nope"}},
                ),
                ("apply_operation", {"name": "rise_time"}),
            )
        assert "Unknown parameter 'wrong'" in error_text(unknown)
        assert "Invalid value 'nope'" in error_text(invalid)
        assert "Unknown operation 'rise_time'" in error_text(operation)
        for result in (unknown, invalid, operation):
            assert error_text(result).startswith("invalid:")
        assert not confirmations.calls
        assert not win.signalpanel.objmodel[uuid].metadata.get("Geometry_fwhm_dict")


@pytest.mark.usefixtures("confirmations")
def test_tuple_choice_from_json_list() -> None:
    """A JSON list designates the choice whose value is the tuple of its items."""
    with datalab_test_app_context(console=False) as win:
        x = np.linspace(0.0, 100.0, 2001)
        uuid = add_signal(win, "Step", x, np.clip((x - 40.0) / 10.0, 0.0, 1.0), "ns")
        with running_server(win) as controller:
            applied, read = call_tools(
                controller,
                (
                    "apply_operation",
                    {
                        "name": "extract_pulse_features",
                        "parameters": {"reference_levels": [20, 80]},
                    },
                ),
                ("get_results", {"uuids": [uuid]}),
            )
        assert not applied.isError, applied.content[0].text
        assert applied.structuredContent["parameters"]["reference_levels"] == [20, 80]
        (obj,) = read.structuredContent["objects"]
        (entry,) = obj["results"]
        assert entry["rows"][0]["rise_time"] == pytest.approx(6.0, abs=0.1)


@pytest.mark.usefixtures("confirmations")
def test_authentication_and_origin() -> None:
    """Requests without the token, or from a foreign origin, are refused."""
    with datalab_test_app_context(console=False) as win:
        with running_server(win) as controller:
            url, token = controller.url, controller.token
            port = url.split(":")[2].split("/")[0]
            body = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
            headers = {"Accept": "application/json, text/event-stream"}

            def post(**extra: str) -> int:
                return httpx.post(
                    url, json=body, headers=headers | extra, timeout=10
                ).status_code

            # 403, not 401: a 401 makes VS Code start an unsupported OAuth sign-in
            assert post() == 403
            assert post(Authorization="Bearer wrong") == 403
            bearer = f"Bearer {token}"
            assert post(Authorization=bearer, Origin="https://evil.example") == 403
            assert post(Authorization=bearer, Host=f"evil.example:{port}") == 403
            old_token = token
            new_token = controller.renew_token()
            assert new_token != old_token
            assert post(Authorization=f"Bearer {old_token}") == 403
            listing = with_session(
                controller, lambda s: s.call_tool("get_current_panel", {})
            )
            assert not listing.isError


@pytest.mark.usefixtures("confirmations")
def test_lifecycle_and_ports() -> None:
    """The server takes the next free port, stops, restarts and runs along the
    Web API server."""
    with datalab_test_app_context(console=False) as win:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
            busy.bind(("127.0.0.1", 0))
            busy.listen()
            busy_port = busy.getsockname()[1]
            with pytest.raises(RuntimeError, match="could not start"):
                McpServerController(win).start(busy_port)
        controller = McpServerController(win)
        url = controller.start()
        assert url.startswith("http://127.0.0.1:") and url.endswith("/mcp")
        controller.stop()
        assert controller.url is None and controller.token is None
        with pytest.raises(httpx.ConnectError):
            httpx.post(url, json={}, timeout=5)
        # pylint: disable=import-outside-toplevel
        from datalab.webapi import get_webapi_controller

        webapi = get_webapi_controller()
        webapi.set_main_window(win)
        webapi.start()
        try:
            controller.start()
            try:
                result = call_tool(controller, "list_objects")
                assert not result.isError
            finally:
                controller.stop()
        finally:
            webapi.stop()
            webapi.release_main_window(win)


def test_persistent_token() -> None:
    """The persistent token is kept between starts; the session token is not."""
    first = auth.get_token(persistent=True)
    assert auth.get_token(persistent=True) == first
    renewed = auth.renew_token(persistent=True)
    assert auth.get_token(persistent=True) == renewed != first
    session = auth.get_token(persistent=False)
    assert session not in (first, renewed)
    assert auth.get_token(persistent=False) != session


def test_connection_file_lifecycle() -> None:
    """Starting, renewing and stopping keep the bridge connection current."""
    with datalab_test_app_context(console=False) as win:
        controller = McpServerController(win)
        controller.start()
        path = controller.connection_file
        first = connection.read_connection(path)
        assert (first.url, first.token, first.pid) == (
            controller.url,
            controller.token,
            os.getpid(),
        )
        token = controller.renew_token()
        assert connection.read_connection(path).token == token != first.token
        controller.stop()
        assert not path.exists()


def test_stop_preserves_another_instance_connection() -> None:
    with datalab_test_app_context(console=False) as win:
        controller = McpServerController(win)
        controller.start()
        path = controller.connection_file
        replacement = connection.ConnectionInfo(
            url="http://127.0.0.1:18091/mcp",
            token="other-instance-token",
            pid=2147483647,
            version="1",
        )
        connection.write_connection(path, replacement)
        controller.stop()
        assert json.loads(path.read_text(encoding="utf-8"))["pid"] == replacement.pid


def test_connection_write_failure_stops_server(monkeypatch) -> None:
    def fail_write(_path, _info) -> None:
        raise PermissionError("test connection file failure")

    with datalab_test_app_context(console=False) as win:
        controller = McpServerController(win)
        monkeypatch.setattr(connection, "write_connection", fail_write)
        with pytest.raises(RuntimeError, match="Could not write"):
            controller.start()
        assert not controller.is_running


def test_renewal_write_failure_preserves_the_previous_token(monkeypatch) -> None:
    def fail_write(_path, _info) -> None:
        raise PermissionError("test connection file failure")

    with datalab_test_app_context(console=False) as win:
        Conf.mcp_persistent_token.set(True)
        with running_server(win) as controller:
            previous = controller.token
            monkeypatch.setattr(connection, "write_connection", fail_write)
            with pytest.raises(PermissionError, match="test connection file failure"):
                controller.renew_token()
            assert controller.token == previous
            assert (
                connection.read_connection(controller.connection_file).token == previous
            )
            assert auth.get_token(persistent=True) == previous
            assert not call_tool(controller, "list_objects").isError


def test_stdio_bridge(confirmations: Confirmations, caplog) -> None:
    """Relay discovery and calls, including a token renewal and client identity."""
    with datalab_test_app_context(console=False) as win:
        x = np.arange(64) / 64.0
        uuid = add_signal(win, "Bridge signal", x, np.sin(2 * np.pi * 8 * x))
        with running_server(win) as controller:

            async def run() -> tuple[set[str], object, object]:
                params = StdioServerParameters(
                    command=sys.executable,
                    args=[
                        "-m",
                        "datalab.mcpserver",
                        "--connection-file",
                        str(controller.connection_file),
                    ],
                    env={"PYTHONPATH": os.environ.get("PYTHONPATH", "")},
                )
                async with stdio_client(params) as streams:
                    async with ClientSession(
                        streams[0],
                        streams[1],
                        client_info=types.Implementation(
                            name="DataLab bridge test client", version="1"
                        ),
                    ) as session:
                        await session.initialize()
                        tools = {
                            tool.name for tool in (await session.list_tools()).tools
                        }
                        listing = await session.call_tool("list_objects", {})
                        controller.renew_token()
                        applied = await session.call_tool(
                            "apply_operation", {"name": "fft", "target_uuids": [uuid]}
                        )
                        return tools, listing, applied

            tools, listing, applied = run_in_client_thread(run)
        assert tools == set(build_default_registry().tools)
        assert not listing.isError
        assert not applied.isError
        assert confirmations.calls[0][2] == "DataLab bridge test client"
        assert "Error in standalone SSE writer" not in caplog.text


def test_stdio_request_during_token_renewal(monkeypatch) -> None:
    """A request racing with token renewal remains on the same connection."""
    written = threading.Event()
    release = threading.Event()
    retry_rejected = threading.Event()
    rejections = 0
    handle_request = app_module.AuthMiddleware.__call__

    async def observe_request(middleware, scope, receive, send) -> None:
        async def observe_response(message) -> None:
            nonlocal rejections
            if (
                scope["type"] == "http"
                and scope["method"] == "POST"
                and written.is_set()
                and message["type"] == "http.response.start"
                and message["status"] == 403
            ):
                rejections += 1
                if rejections >= 2:
                    retry_rejected.set()
            await send(message)

        await handle_request(middleware, scope, receive, observe_response)

    monkeypatch.setattr(app_module.AuthMiddleware, "__call__", observe_request)
    with datalab_test_app_context(console=False) as win:
        controller = McpServerController(win)
        controller.start()
        write_connection = controller._write_connection

        def pause_after_write(token: str) -> None:
            write_connection(token)
            written.set()
            if not release.wait(timeout=10):
                raise TimeoutError("Token renewal was not released")

        monkeypatch.setattr(controller, "_write_connection", pause_after_write)

        async def run() -> list[str]:
            params = StdioServerParameters(
                command=sys.executable,
                args=[
                    "-m",
                    "datalab.mcpserver",
                    "--connection-file",
                    str(controller.connection_file),
                ],
                env={"PYTHONPATH": os.environ.get("PYTHONPATH", "")},
            )
            async with stdio_client(params) as streams:
                async with ClientSession(streams[0], streams[1]) as session:
                    await session.initialize()
                    await session.list_tools()
                    renewal = asyncio.create_task(
                        asyncio.to_thread(controller.renew_token)
                    )
                    try:
                        assert await asyncio.to_thread(written.wait, 5)
                        call = asyncio.create_task(session.list_tools())
                        await asyncio.to_thread(retry_rejected.wait, 2)
                        release.set()
                        return [tool.name for tool in (await call).tools]
                    finally:
                        release.set()
                        await asyncio.wait_for(renewal, 10)

        try:
            assert "list_objects" in run_in_client_thread(run)
        finally:
            release.set()
            controller.stop()


@pytest.mark.parametrize("ping_first", [False, True])
def test_stdio_ping_before_initialization_completes(ping_first: bool) -> None:
    """A client may send a ping before the initialization response arrives."""
    with datalab_test_app_context(console=False) as win:
        with running_server(win) as controller:

            async def run() -> tuple[list[dict], int | None, str]:
                process = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "datalab.mcpserver",
                    "--connection-file",
                    str(controller.connection_file),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                assert process.stdin and process.stdout and process.stderr
                initialize = {
                    "jsonrpc": "2.0",
                    "id": 0,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "clientInfo": {"name": "Early ping client", "version": "1"},
                    },
                }
                ping = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
                responses = []

                async def receive(count: int) -> None:
                    for _index in range(count):
                        line = await asyncio.wait_for(process.stdout.readline(), 15)
                        if not line:
                            return
                        responses.append(json.loads(line))

                try:
                    if ping_first:
                        process.stdin.write((json.dumps(ping) + "\n").encode())
                        await process.stdin.drain()
                        await receive(1)
                        if responses:
                            process.stdin.write(
                                (json.dumps(initialize) + "\n").encode()
                            )
                            await process.stdin.drain()
                            await receive(1)
                    else:
                        process.stdin.write(
                            (
                                json.dumps(initialize) + "\n" + json.dumps(ping) + "\n"
                            ).encode()
                        )
                        await process.stdin.drain()
                        await receive(2)
                    if len(responses) == 2:
                        initialized = {
                            "jsonrpc": "2.0",
                            "method": "notifications/initialized",
                        }
                        pings = [
                            {"jsonrpc": "2.0", "id": index, "method": "ping"}
                            for index in range(2, 12)
                        ]
                        process.stdin.write(
                            "".join(
                                json.dumps(message) + "\n"
                                for message in [initialized, *pings]
                            ).encode()
                        )
                        await process.stdin.drain()
                        await receive(len(pings))
                finally:
                    process.stdin.close()
                    try:
                        await asyncio.wait_for(process.wait(), 10)
                    except asyncio.TimeoutError:
                        process.terminate()
                        await process.wait()
                return (
                    responses,
                    process.returncode,
                    (await process.stderr.read()).decode(),
                )

            responses, exit_code, stderr = run_in_client_thread(run, timeout=40)
            assert exit_code == 0, stderr
            assert {response["id"] for response in responses} == set(range(12))
            assert len(responses) == 12
            assert all("result" in response for response in responses)


@pytest.mark.parametrize("stop_server", [False, True])
def test_bridge_exits_when_client_or_server_stops(stop_server: bool, caplog) -> None:
    """A disconnected assistant exits cleanly; a stopped server is an error."""
    with datalab_test_app_context(console=False) as win:
        controller = McpServerController(win)
        controller.start()
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "datalab.mcpserver",
                "--connection-file",
                str(controller.connection_file),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert process.stdin is not None and process.stdout is not None
            process.stdin.write(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-06-18",
                            "capabilities": {},
                            "clientInfo": {"name": "exit test", "version": "1"},
                        },
                    }
                )
                + "\n"
            )
            process.stdin.flush()
            received: list[str] = []
            reader = threading.Thread(
                target=lambda: received.append(process.stdout.readline()), daemon=True
            )
            reader.start()
            reader.join(timeout=15)
            assert not reader.is_alive(), "Bridge did not answer initialize"
            assert json.loads(received[0])["id"] == 1
            if stop_server:
                controller.stop()
            else:
                process.stdin.close()
            assert process.wait(timeout=15) == (1 if stop_server else 0)
            assert process.stderr is not None
            stderr = process.stderr.read()
            if stop_server:
                assert "server has stopped" in stderr
            else:
                assert stderr == ""
            assert "Error in standalone SSE writer" not in caplog.text
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
            controller.stop()


def test_bridge_waits_for_server() -> None:
    with datalab_test_app_context(console=False) as win:
        controller = McpServerController(win)
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "datalab.mcpserver",
                "--connection-file",
                str(controller.connection_file),
                "--check",
                "--wait",
                "15",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            time.sleep(0.5)
            assert process.poll() is None
            controller.start()
            stdout, stderr = process.communicate(timeout=20)
            assert process.returncode == 0
            assert stdout == ""
            assert "token accepted" in stderr
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
            controller.stop()


@pytest.mark.usefixtures("confirmations")
def test_connection_dialog() -> None:
    """Both configurations are portable and never contain the server token."""
    # pylint: disable=protected-access
    with datalab_test_app_context(console=False) as win:
        actions = win.mcp_actions
        assert actions.action.isEnabled()
        # The AI Assistant panel opens the dialog too
        win.aiassistantpanel.mcp_button.click()
        dialog = actions._dialog
        assert dialog.isVisible()
        config = json.loads(dialog._config_edit.toPlainText())
        server = config["mcpServers"]["datalab"]
        assert server["type"] == "stdio"
        assert Path(server["command"]).is_absolute()
        assert Path(server["command"]).is_file()
        assert "pythonw" not in server["command"].lower()
        assert dialog._copy_config_button.isEnabled()
        dialog._toggle_server()
        controller = actions.controller
        assert controller.is_running
        config = json.loads(dialog._config_edit.toPlainText())
        assert set(config) == {"mcpServers"}
        server = config["mcpServers"]["datalab"]
        assert server["type"] == "stdio"
        assert server["args"] == ["--connection-file", str(controller.connection_file)]
        assert controller.token not in dialog._config_edit.toPlainText()
        assert "${input:" not in dialog._config_edit.toPlainText()
        dialog._method_box.setCurrentIndex(1)
        config = json.loads(dialog._config_edit.toPlainText())
        server = config["mcpServers"]["datalab"]
        assert server["type"] == "http" and server["url"] == controller.url
        assert server["headers"]["Authorization"] == "Bearer ${DATALAB_MCP_TOKEN}"
        assert controller.token not in dialog._config_edit.toPlainText()
        assert dialog._token_edit.text() == controller.token
        assert "stable token" in dialog._token_hint.text()
        dialog._autostart_box.setChecked(True)
        assert Conf.mcp_autostart.get(False)
        result = call_tool(controller, "list_objects")
        assert not result.isError
        dialog._toggle_server()
        assert not controller.is_running
        assert dialog._config_edit.toPlainText() == ""
        dialog._method_box.setCurrentIndex(0)
        assert json.loads(dialog._config_edit.toPlainText())["mcpServers"]["datalab"]
        dialog._toggle_server()
        url = controller.url
    assert not controller.is_running
    with pytest.raises(httpx.ConnectError):
        httpx.post(url, json={}, timeout=5)


def test_stdio_configuration_uses_default_path_without_arguments() -> None:
    command = bridge_command()
    assert command is not None
    config = json.loads(
        stdio_configuration(command, connection.default_connection_file())
    )
    assert config["mcpServers"]["datalab"]["args"] == []


@pytest.mark.skipif(
    sys.platform != "linux", reason="XDG configuration is Linux-specific"
)
def test_nondefault_xdg_configuration_path(monkeypatch, tmp_path) -> None:
    from datalab.config import (
        get_config_path,  # pylint: disable=import-outside-toplevel
    )

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    path = Path(get_config_path(connection.CONNECTION_FILE_NAME))
    assert path != connection.default_connection_file()
    command = bridge_command()
    assert command is not None
    config = json.loads(stdio_configuration(command, path))
    assert config["mcpServers"]["datalab"]["args"] == ["--connection-file", str(path)]


def test_http_configuration_warns_about_fallback_port() -> None:
    with datalab_test_app_context(console=False) as win:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
            busy.bind(("127.0.0.1", 0))
            busy.listen()
            preferred = busy.getsockname()[1]
            Conf.mcp_port.set(preferred)
            win.mcp_actions.show_dialog()
            dialog = win.mcp_actions._dialog
            dialog._method_box.setCurrentIndex(1)
            win.mcp_actions.controller.start()
            assert "instead of the preferred port" in dialog._token_hint.text()
            assert str(preferred) in dialog._token_hint.text()
            config = json.loads(dialog._config_edit.toPlainText())
            assert (
                config["mcpServers"]["datalab"]["url"] == win.mcp_actions.controller.url
            )


@pytest.mark.parametrize("token", ["", "short", "x" * 31, "x" * 31 + " "])
def test_invalid_environment_token_is_refused(monkeypatch, token: str) -> None:
    monkeypatch.setenv("DATALAB_MCP_TOKEN", token)
    with datalab_test_app_context(console=False) as win:
        controller = McpServerController(win)
        with pytest.raises(ValueError, match="at least 32"):
            controller.start()
        assert not controller.is_running


def test_environment_token_cannot_be_renewed(monkeypatch) -> None:
    token = "test-token-" + "x" * 32
    monkeypatch.setenv("DATALAB_MCP_TOKEN", token)
    with datalab_test_app_context(console=False) as win:
        actions = win.mcp_actions
        actions.show_dialog()
        actions.controller.start()
        assert actions.controller.token == token
        assert (
            connection.read_connection(actions.controller.connection_file).token
            == token
        )
        assert not actions._dialog._renew_button.isEnabled()
        assert "DATALAB_MCP_TOKEN" in actions._dialog._renew_button.toolTip()
        with pytest.raises(RuntimeError, match="DATALAB_MCP_TOKEN"):
            actions.controller.renew_token()


@pytest.mark.parametrize("source", ["option", "environment"])
def test_mcp_autostart(monkeypatch, source: str) -> None:
    monkeypatch.setattr(SGMXMainWindow, "execute_post_show_actions", lambda _self: None)
    with datalab_test_app_context(console=False) as win:
        if source == "option":
            Conf.mcp_autostart.set(True)
        else:
            monkeypatch.setenv("DATALAB_MCP_ENABLED", "1")
        win.execute_post_show_actions()
        assert win.mcp_actions.controller.is_running


def test_mcp_autostart_failure_is_logged(monkeypatch, caplog) -> None:
    monkeypatch.setattr(SGMXMainWindow, "execute_post_show_actions", lambda _self: None)
    monkeypatch.setenv("DATALAB_MCP_ENABLED", "1")
    with datalab_test_app_context(console=False) as win:

        def fail_start() -> None:
            raise RuntimeError("test startup failure")

        monkeypatch.setattr(win.mcp_actions.controller, "start", fail_start)
        win.execute_post_show_actions()
        assert "Failed to auto-start the MCP server" in caplog.text
        assert "test startup failure" in caplog.text


def test_mcp_autostart_without_sdk(monkeypatch, caplog) -> None:
    monkeypatch.setattr(SGMXMainWindow, "execute_post_show_actions", lambda _self: None)
    monkeypatch.setattr(main_module, "MCP_AVAILABLE", False)
    monkeypatch.setenv("DATALAB_MCP_ENABLED", "1")
    with datalab_test_app_context(console=False) as win:
        win.execute_post_show_actions()
        assert not win.mcp_actions.controller.is_running
        assert "pip install datalab-platform[mcp]" in caplog.text


def test_auto_approve(confirmations: Confirmations) -> None:
    """Read-only tools never need confirmation; the auto-approve option of the
    dialog runs the other tools without confirmation."""
    # pylint: disable=protected-access
    readonly_option = Conf.ai_auto_approve_readonly.get(True)
    Conf.ai_auto_approve_readonly.set(False)
    confirmations.answer = False
    try:
        with datalab_test_app_context(console=False) as win:
            x = np.linspace(0, 1, 100)
            uuid = add_signal(win, "Signal", x, np.sin(x))
            actions = win.mcp_actions
            actions.show_dialog()
            box = actions._dialog._auto_approve_box
            assert not box.isChecked()
            with running_server(win) as controller:
                listing, refused = call_tools(
                    controller,
                    ("list_objects", {"panel": "signal"}),
                    ("apply_operation", {"name": "fft", "target_uuids": [uuid]}),
                )
                box.setChecked(True)
                assert Conf.mcp_auto_approve.get(False)
                applied = call_tool(
                    controller,
                    "apply_operation",
                    {"name": "fft", "target_uuids": [uuid]},
                )
            assert not listing.isError
            assert error_text(refused).startswith("refused:")
            assert not applied.isError, applied.content[0].text
            assert [call[0] for call in confirmations.calls] == ["apply_operation"]
            assert len(win.signalpanel.objmodel) == 2
    finally:
        Conf.ai_auto_approve_readonly.set(readonly_option)
        Conf.mcp_auto_approve.set(False)


def run_in_event_loop(func) -> Any:
    """Run ``func()`` while the Qt event loop runs, and return its result.

    A macro run waits for the macro in a nested event loop, which returns at once
    after a previous test application has quit outside of its event loop.
    """
    outcome: dict[str, Any] = {}

    def target() -> None:
        try:
            outcome["value"] = func()
        except BaseException as exc:  # pylint: disable=broad-exception-caught
            outcome["error"] = exc
        finally:
            # Unlike quit(), exit() does not close the windows with Qt 6
            QW.QApplication.exit(0)

    QC.QTimer.singleShot(0, target)
    QW.QApplication.instance().exec_()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def test_macro_tool_follows_the_ai_option(confirmations: Confirmations) -> None:
    """The macro tool is published while AI macros are allowed, without restart."""
    with datalab_test_app_context(console=False) as win:
        with running_server(win) as controller:

            async def run(session: ClientSession) -> set[str]:
                return {tool.name for tool in (await session.list_tools()).tools}

            with Conf.ai_expose_macro_tool.context(False):
                hidden = with_session(controller, run)
                refused = call_tool(
                    controller, MACRO_TOOL, {"title": "Macro", "code": "print(1)"}
                )
            shown = with_session(controller, run)
    assert MACRO_TOOL not in hidden and MACRO_TOOL in shown
    assert error_text(refused).startswith("refused:")
    assert "Allow AI to create and run macros" in error_text(refused)
    assert confirmations.calls == []


@pytest.mark.usefixtures("isolated_macro_caches")
def test_macros(confirmations: Confirmations) -> None:
    """Macro runs are confirmed even when the calls are approved automatically;
    without running it, a macro is added to the Macro panel."""
    with datalab_test_app_context(console=False, exec_loop=False) as win:
        titles = win.macropanel.get_macro_titles()
        with running_server(win) as controller, Conf.mcp_auto_approve.context(True):
            confirmations.answer = False
            refused = call_tool(
                controller, MACRO_TOOL, {"title": "Refused", "code": "print(1)"}
            )
            added = call_tool(
                controller,
                MACRO_TOOL,
                {"title": "Written", "code": "print(2)", "autorun": False},
            )
            assert list(win.macropanel.get_macro_titles()) == [*titles, "Written"]
            confirmations.answer = True
            ran = run_in_event_loop(
                lambda: call_tool(
                    controller, MACRO_TOOL, {"title": "Answer", "code": "print(6 * 7)"}
                )
            )
        assert error_text(refused).startswith("refused:")
        assert not added.isError, added.content[0].text
        assert "_macro" not in added.structuredContent
        assert not ran.isError, ran.content[0].text
        assert ran.structuredContent["ok"], ran.structuredContent
        assert "42" in ran.structuredContent["console_output"]
        assert "_macro" not in ran.structuredContent
        assert [call[0] for call in confirmations.calls] == [MACRO_TOOL, MACRO_TOOL]


def test_load_file(confirmations: Confirmations, tmp_path: Path) -> None:
    """Files are given by absolute paths, and RAW images need import parameters:
    other calls are refused before their confirmation."""
    data = np.arange(12.0).reshape(3, 4)
    path = tmp_path / "image.npy"
    np.save(path, data)
    raw = tmp_path / "image.raw"
    raw.write_bytes(data.astype(np.uint8).tobytes())
    with datalab_test_app_context(console=False) as win:
        with running_server(win) as controller:
            relative, missing, raw_result, loaded = call_tools(
                controller,
                ("load_file", {"filename": "image.npy", "panel": "image"}),
                (
                    "load_file",
                    {"filename": str(tmp_path / "missing.npy"), "panel": "image"},
                ),
                ("load_file", {"filename": str(raw), "panel": "image"}),
                ("load_file", {"filename": str(path), "panel": "image"}),
            )
        for result in (relative, missing, raw_result):
            assert error_text(result).startswith("invalid:")
        assert "absolute path" in error_text(relative)
        assert "import_parameters" in error_text(raw_result)
        assert not loaded.isError, loaded.content[0].text
        (obj,) = loaded.structuredContent["loaded"]
        assert np.array_equal(win.imagepanel.objmodel[obj["uuid"]].data, data)
        assert [call[0] for call in confirmations.calls] == ["load_file"]


def add_plugin_actions(win) -> None:
    """Add a plugin menu to the signal panel."""
    acthandler = win.signalpanel.acthandler

    def double() -> None:
        (obj,) = win.signalpanel.objview.get_sel_objects()
        win.add_signal("Double", obj.x, 2 * obj.y)

    def fail() -> None:
        raise ValueError("Plugin failure")

    with acthandler.new_category(ActionCategory.PLUGINS):
        with acthandler.new_menu("MCP test plugin"):
            acthandler.new_action(
                "Double the signal", triggered=double, select_condition="exactly_one"
            )
            acthandler.new_action("Fail", triggered=fail, select_condition="always")


def test_plugin_actions(confirmations: Confirmations) -> None:
    """Plugin actions run on the given targets; their errors are reported."""
    with datalab_test_app_context(console=False) as win:
        add_plugin_actions(win)
        x = np.linspace(0, 1, 100)
        target = add_signal(win, "Target", x, np.sin(x))
        add_signal(win, "Other", x, np.cos(x))  # Selected object
        with running_server(win) as controller:
            listing, triggered, failed, after = call_tools(
                controller,
                ("list_plugin_actions", {"panel": "signal"}),
                (
                    "trigger_plugin_action",
                    {"action": "double the signal", "target_uuids": [target]},
                ),
                ("trigger_plugin_action", {"action": "Fail"}),
                ("list_objects", {"panel": "signal"}),
            )
        paths = {
            entry["menu_path"] for entry in listing.structuredContent["plugin_actions"]
        }
        assert {"MCP test plugin/Double the signal", "MCP test plugin/Fail"} <= paths
        assert not triggered.isError, triggered.content[0].text
        (created,) = triggered.structuredContent["created_objects"]
        assert np.allclose(win.signalpanel.objmodel[created["uuid"]].y, 2 * np.sin(x))
        assert error_text(failed).startswith("failed: ValueError: Plugin failure")
        assert not after.isError
        assert len(after.structuredContent["objects"]) == 3
        # The confirmation shows the action found and its panel
        arguments = confirmations.calls[0][1]
        assert arguments["action"] == "MCP test plugin/Double the signal"
        assert arguments["panel"] == "signal"

# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""Tests of the MCP connection file and lightweight bridge entry point."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from datalab import __version__
from datalab.config import get_config_path
from datalab.mcpserver import connection
from datalab.mcpserver.bridge import _token_auth


def test_default_connection_path(monkeypatch) -> None:
    """The reduced-environment path matches the default DataLab configuration."""
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    assert connection.default_connection_file() == Path(
        get_config_path(connection.CONNECTION_FILE_NAME)
    )


def test_connection_file_permissions_and_ownership(tmp_path) -> None:
    """Only the server which last wrote the file may remove it."""
    path = tmp_path / "connection.json"
    info = connection.ConnectionInfo(
        url="http://127.0.0.1:18090/mcp",
        token="first-token",
        pid=os.getpid(),
        version=__version__,
    )
    connection.write_connection(path, info)
    assert connection.read_connection(path) == info
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600

    replacement = connection.ConnectionInfo(
        url="http://127.0.0.1:18091/mcp",
        token="other-token",
        pid=os.getpid(),
        version=__version__,
    )
    connection.write_connection(path, replacement)
    assert not connection.remove_connection(path, info.pid, info.url)
    assert connection.read_connection(path) == replacement
    assert connection.remove_connection(path, replacement.pid, replacement.url)
    assert not path.exists()


@pytest.mark.parametrize(
    "data",
    [
        "{",
        "[]",
        json.dumps({"url": "http://127.0.0.1:18090/mcp"}),
        json.dumps(
            {
                "url": "https://127.0.0.1:18090/mcp",
                "token": "token",
                "pid": 1,
                "version": "1",
            }
        ),
        json.dumps(
            {
                "url": "http://example.com:18090/mcp",
                "token": "token",
                "pid": 1,
                "version": "1",
            }
        ),
        json.dumps(
            {
                "url": "http://127.0.0.1:18090/mcp",
                "token": "token",
                "pid": True,
                "version": "1",
            }
        ),
    ],
)
def test_invalid_connection_file_is_refused(tmp_path, data: str) -> None:
    path = tmp_path / "connection.json"
    path.write_text(data, encoding="utf-8")
    with pytest.raises(connection.ConnectionFileError):
        connection.read_connection(path)


def test_stale_connection_file_is_refused(tmp_path, monkeypatch) -> None:
    path = tmp_path / "connection.json"
    info = connection.ConnectionInfo(
        url="http://127.0.0.1:18090/mcp",
        token="token",
        pid=12345,
        version=__version__,
    )
    connection.write_connection(path, info)
    monkeypatch.setattr(connection, "is_process_running", lambda _pid: False)
    with pytest.raises(connection.ConnectionFileError, match="no longer running"):
        connection.read_connection(path)


def test_process_probe_is_non_destructive() -> None:
    assert connection.is_process_running(os.getpid())
    assert not connection.is_process_running(2147483647)


def test_posix_pid_overflow_is_stale(monkeypatch) -> None:
    def kill_out_of_range(_pid: int, _signal: int) -> None:
        raise OverflowError("pid out of range")

    with monkeypatch.context() as patch:
        patch.setattr(connection.os, "name", "posix")
        patch.setattr(connection.os, "kill", kill_out_of_range)
        assert not connection.is_process_running(0xFFFFFFFF)


def test_retry_reads_renewed_token_after_403(tmp_path) -> None:
    path = tmp_path / "connection.json"
    info = connection.ConnectionInfo(
        url="http://127.0.0.1:18090/mcp",
        token="first",
        pid=os.getpid(),
        version=__version__,
    )
    connection.write_connection(path, info)
    seen: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["Authorization"])
        if len(seen) == 1:
            connection.write_connection(
                path,
                connection.ConnectionInfo(info.url, "renewed", info.pid, info.version),
            )
            return httpx.Response(403)
        return httpx.Response(200)

    async def run() -> int:
        async with httpx.AsyncClient(
            auth=_token_auth(path, info), transport=httpx.MockTransport(handle)
        ) as client:
            return (await client.get(info.url)).status_code

    assert asyncio.run(run()) == 200
    assert seen == ["Bearer first", "Bearer renewed"]


def test_bridge_import_does_not_load_gui() -> None:
    code = (
        "import sys; import datalab.mcpserver.bridge; "
        "assert not {'qtpy', 'guidata', 'numpy', 'datalab.config'} & sys.modules.keys()"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stderr


def test_bridge_without_server(tmp_path) -> None:
    pytest.importorskip("mcp")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "datalab.mcpserver",
            "--connection-file",
            str(tmp_path / "missing.json"),
            "--check",
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode != 0
    assert result.stdout == ""
    assert "File > Connect an external assistant (MCP)..." in result.stderr
    assert "automatic start" in result.stderr


def test_bridge_reports_http_transport_errors(tmp_path) -> None:
    """A failed POST is reported without a traceback or the connection token."""
    pytest.importorskip("mcp")

    class ErrorHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(400)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(400)
            self.end_headers()

        def log_message(self, _format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), ErrorHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    path = tmp_path / "connection.json"
    token = "private-test-token"
    info = connection.ConnectionInfo(
        url=f"http://127.0.0.1:{server.server_port}/mcp",
        token=token,
        pid=os.getpid(),
        version=__version__,
    )
    connection.write_connection(path, info)
    process = subprocess.Popen(
        [sys.executable, "-m", "datalab.mcpserver", "--connection-file", str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdin is not None
        process.stdin.write(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 0,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "clientInfo": {"name": "Error test", "version": "1"},
                    },
                }
            )
            + "\n"
        )
        process.stdin.flush()
        assert process.wait(timeout=20) == 1
        stdout, stderr = process.communicate(timeout=5)
        assert stdout == ""
        assert "HTTP 400" in stderr
        assert "Traceback" not in stderr
        assert token not in stderr
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("with_ping", [False, True])
def test_bridge_exits_on_disconnect_during_initialization(
    tmp_path, with_ping: bool
) -> None:
    """A stalled initialize must not prevent the bridge noticing client EOF."""
    pytest.importorskip("mcp")
    post_received = threading.Event()
    release_post = threading.Event()

    class SlowHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(400)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            self.rfile.read(int(self.headers["Content-Length"]))
            post_received.set()
            release_post.wait(timeout=20)

        def log_message(self, _format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), SlowHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    path = tmp_path / "connection.json"
    connection.write_connection(
        path,
        connection.ConnectionInfo(
            url=f"http://127.0.0.1:{server.server_port}/mcp",
            token="test-token",
            pid=os.getpid(),
            version=__version__,
        ),
    )
    process = subprocess.Popen(
        [sys.executable, "-m", "datalab.mcpserver", "--connection-file", str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdin is not None
        initialize = {
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "Disconnect test", "version": "1"},
            },
        }
        process.stdin.write(json.dumps(initialize) + "\n")
        if with_ping:
            process.stdin.write(
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n"
            )
        process.stdin.flush()
        assert post_received.wait(timeout=10)
        process.stdin.close()
        assert process.wait(timeout=5) == 0
    finally:
        release_post.set()
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

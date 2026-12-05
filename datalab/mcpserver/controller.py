# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
Lifecycle of the MCP server: start, stop and token management.
"""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from qtpy.QtCore import QObject, Signal

from datalab import __version__
from datalab.config import Conf, get_config_path
from datalab.mcpserver import MCP_AVAILABLE, auth, connection, mcp_unavailable_message

if TYPE_CHECKING:
    from datalab.gui.main import DLMainWindow
    from datalab.mcpserver.executor import McpToolExecutor

HOST = "127.0.0.1"
DEFAULT_MCP_PORT = 18090
#: Maximum duration of the server start (seconds)
START_TIMEOUT = 10.0


def get_connection_file_path() -> Path:
    """Return the connection file in DataLab's actual configuration directory."""
    return Path(get_config_path(connection.CONNECTION_FILE_NAME))


def _environment_token() -> str | None:
    token = os.environ.get("DATALAB_MCP_TOKEN")
    if token is not None and (
        len(token) < 32
        or not token.isascii()
        or not token.isprintable()
        or any(char.isspace() for char in token)
    ):
        raise ValueError(
            "DATALAB_MCP_TOKEN must contain at least 32 printable ASCII "
            "characters without whitespace."
        )
    return token


def find_available_port(start_port: int, max_attempts: int = 100) -> int:
    """Return the first free port of the loopback interface from ``start_port``.

    Raises:
        RuntimeError: No free port in the range.
    """
    for port in range(start_port, min(start_port + max_attempts, 65536)):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind((HOST, port))
                return port
        except OSError:
            continue
    raise RuntimeError(
        f"No free port found in the range {start_port}-{start_port + max_attempts}"
    )


class McpServerController(QObject):
    """Controller of the MCP server of a DataLab main window.

    Signals:
        server_started: Emitted when the server starts (URL).
        server_stopped: Emitted when the server stops.
    """

    server_started = Signal(str)
    server_stopped = Signal()

    def __init__(self, mainwindow: DLMainWindow) -> None:
        super().__init__()
        self._mainwindow = mainwindow
        self._thread: threading.Thread | None = None
        self._uvicorn_server = None
        self._executor: McpToolExecutor | None = None
        self._url: str | None = None
        self._token: str | None = None
        self._token_lock = threading.Lock()
        self._connection_file: Path | None = None
        self._token_from_environment = False
        self._stopping = False

    @property
    def is_running(self) -> bool:
        """True if the server is running."""
        return self._url is not None

    @property
    def url(self) -> str | None:
        """URL of the MCP endpoint, or None if the server is not running."""
        return self._url

    @property
    def token(self) -> str | None:
        """Token of the server, or None if the server is not running."""
        return self._token

    @property
    def connection_file(self) -> Path:
        """Path used by the running server, or the path of its next start."""
        return self._connection_file or get_connection_file_path()

    @property
    def token_from_environment(self) -> bool:
        """Whether the token is controlled by ``DATALAB_MCP_TOKEN``."""
        if self.is_running:
            return self._token_from_environment
        return "DATALAB_MCP_TOKEN" in os.environ

    def _get_token(self) -> str:
        # Called by the server thread: a stopped server accepts no token
        with self._token_lock:
            return self._token or secrets_placeholder()

    def start(self, port: int | None = None) -> str:
        """Start the server and return the URL of its MCP endpoint.

        Args:
            port: Port to listen on. Defaults to the ``DATALAB_MCP_PORT``
             environment variable, else the first free port from the preferred
             port of the settings.

        Raises:
            RuntimeError: The server is already running, the MCP SDK is not
             installed, or the server could not start.
        """
        if self.is_running:
            raise RuntimeError("The MCP server is already running.")
        if not MCP_AVAILABLE:
            raise RuntimeError(mcp_unavailable_message())
        connection_file = get_connection_file_path()
        # pylint: disable=import-outside-toplevel
        import uvicorn

        from datalab.mcpserver.app import MCP_PATH, build_app
        from datalab.mcpserver.executor import McpToolExecutor
        from datalab.mcpserver.policy import build_mcp_registry

        if port is None:
            env_port = os.environ.get("DATALAB_MCP_PORT")
            if env_port:
                port = int(env_port)
            else:
                port = find_available_port(Conf.mcp_port.get(DEFAULT_MCP_PORT))
        env_token = _environment_token()
        token = (
            env_token
            if env_token is not None
            else auth.get_token(Conf.mcp_persistent_token.get(False))
        )
        executor = McpToolExecutor(self._mainwindow, build_mcp_registry())
        config = uvicorn.Config(
            build_app(executor, port, self._get_token),
            host=HOST,
            port=port,
            lifespan="on",
            log_level="warning",
            access_log=False,
            log_config=None,
            timeout_graceful_shutdown=2,
        )
        server = uvicorn.Server(config)
        errors: list[str] = []
        thread = threading.Thread(
            target=self._run_server,
            args=(server, errors),
            name="DataLab-MCP",
            daemon=True,
        )
        self._token = token
        thread.start()
        deadline = time.monotonic() + START_TIMEOUT
        while not server.started and thread.is_alive():
            if time.monotonic() > deadline:
                server.should_exit = True
                break
            time.sleep(0.02)
        if not server.started:
            thread.join(timeout=5.0)
            self._token = None
            detail = errors[0] if errors else f"port {port} may be in use"
            raise RuntimeError(f"The MCP server could not start ({detail}).")
        self._uvicorn_server = server
        self._thread = thread
        self._executor = executor
        self._url = f"http://{HOST}:{port}{MCP_PATH}"
        self._connection_file = connection_file
        self._token_from_environment = env_token is not None
        try:
            self._write_connection(token)
        except (OSError, connection.ConnectionFileError) as exc:
            self.stop()
            raise RuntimeError(
                f"Could not write the MCP connection file: {exc}"
            ) from exc
        self.server_started.emit(self._url)
        return self._url

    def _write_connection(self, token: str) -> None:
        assert self._url is not None
        connection.write_connection(
            self.connection_file,
            connection.ConnectionInfo(
                url=self._url, token=token, pid=os.getpid(), version=__version__
            ),
        )

    @staticmethod
    def _run_server(server, errors: list[str]) -> None:
        """Run the Uvicorn server (in the server thread)."""
        try:
            server.run()
        except BaseException as exc:  # pylint: disable=broad-exception-caught
            # Uvicorn exits (SystemExit) when it cannot bind its port
            errors.append(f"{type(exc).__name__}: {exc}")

    def stop(self) -> None:
        """Stop the server, cancelling the calls that have not started yet."""
        if not self.is_running or self._stopping:
            return
        url = self._url
        assert url is not None
        self._stopping = True
        try:
            if self._executor is not None:
                self._executor.close()
            if self._uvicorn_server is not None:
                self._uvicorn_server.should_exit = True
            if self._thread is not None:
                self._thread.join(timeout=5.0)
        finally:
            try:
                connection.remove_connection(self.connection_file, os.getpid(), url)
            except (OSError, connection.ConnectionFileError) as exc:
                logging.getLogger(__name__).warning(
                    "Could not remove the MCP connection file: %s", exc
                )
            self._thread = None
            self._uvicorn_server = None
            self._executor = None
            self._url = None
            self._token = None
            self._connection_file = None
            self._token_from_environment = False
            self._stopping = False
        self.server_stopped.emit()

    def renew_token(self) -> str:
        """Replace the token: clients using the former token are refused.

        Returns:
            The new token.
        """
        if self.token_from_environment:
            raise RuntimeError("The MCP token is set by DATALAB_MCP_TOKEN.")
        persistent = Conf.mcp_persistent_token.get(False)
        token = auth.renew_token(persistent)
        if self.is_running:
            with self._token_lock:
                # Requests must not observe the new file with the old token.
                try:
                    self._write_connection(token)
                except OSError:
                    if persistent:
                        assert self._token is not None
                        auth._write_token_file(self._token)  # pylint: disable=protected-access
                    raise
                self._token = token
        return token


def secrets_placeholder() -> str:
    """Return a random value matching no token (server stopped)."""
    return auth.generate_token()

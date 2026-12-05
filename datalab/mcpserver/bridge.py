# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""Relay MCP stdio messages to the running DataLab server."""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable, Generator
from concurrent.futures import CancelledError
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from datalab import __version__
from datalab.mcpserver import DEFAULT_CALL_TIMEOUT, connection

if TYPE_CHECKING:
    import anyio
    import httpx


class BridgeError(Exception):
    """A connection or transport error reported to the MCP client on stderr."""


def _token_auth(path: Path, expected: connection.ConnectionInfo) -> httpx.Auth:
    import httpx  # pylint: disable=import-outside-toplevel

    class FileTokenAuth(httpx.Auth):
        """Read the current token on every request and retry a 403 once."""

        def auth_flow(
            self, request: httpx.Request
        ) -> Generator[httpx.Request, httpx.Response, None]:
            def set_token() -> None:
                info = connection.read_connection(path)
                if (info.pid, info.url) != (expected.pid, expected.url):
                    raise BridgeError("The DataLab MCP connection has changed.")
                request.headers["Authorization"] = f"Bearer {info.token}"

            set_token()
            response = yield request
            if response.status_code == 403:
                set_token()
                yield request

    return FileTokenAuth()


async def _probe(path: Path) -> connection.ConnectionInfo:
    import httpx  # pylint: disable=import-outside-toplevel

    info = connection.read_connection(path)
    async with httpx.AsyncClient(
        auth=_token_auth(path, info), timeout=5.0, trust_env=False
    ) as client:
        response = await client.get(info.url, headers={"Accept": "text/event-stream"})
    if response.status_code == 403:
        raise BridgeError("The DataLab MCP server refused the token.")
    if response.status_code != 400:
        raise BridgeError(
            f"The DataLab MCP endpoint returned HTTP {response.status_code}."
        )
    return info


async def _wait_for_server(path: Path, wait: float) -> connection.ConnectionInfo:
    import anyio  # pylint: disable=import-outside-toplevel
    import httpx  # pylint: disable=import-outside-toplevel

    deadline = time.monotonic() + wait
    while True:
        try:
            return await _probe(path)
        except (
            OSError,
            connection.ConnectionFileError,
            httpx.HTTPError,
            BridgeError,
        ) as exc:
            if time.monotonic() >= deadline:
                if isinstance(exc, FileNotFoundError):
                    raise BridgeError(
                        f"No MCP connection file was found at {path}."
                    ) from exc
                if isinstance(exc, httpx.HTTPError):
                    raise BridgeError(
                        "The DataLab MCP endpoint is not reachable."
                    ) from exc
                raise BridgeError(str(exc)) from exc
            await anyio.sleep(min(0.25, max(0.0, deadline - time.monotonic())))


def _stdin_stream() -> tuple[
    anyio.AsyncFile[str], Callable[[], None], Callable[[], bool]
]:
    """Read inherited pipes on a daemon thread without blocking cancellation."""
    import anyio  # pylint: disable=import-outside-toplevel

    loop = asyncio.get_running_loop()
    stdin_fd = sys.stdin.fileno()
    queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=16)

    class Stdin(anyio.AsyncFile[str]):
        def __init__(self) -> None:
            super().__init__(sys.stdin)
            self.stopped = False
            self.error: OSError | UnicodeDecodeError | None = None

        def _put(self, value: str | None) -> None:
            if self.stopped or loop.is_closed():
                return
            put = queue.put(value)
            try:
                future = asyncio.run_coroutine_threadsafe(put, loop)
            except RuntimeError:
                put.close()
                return
            try:
                future.result()
            except CancelledError:
                return

        def read_pipe(self) -> None:
            buffer = bytearray()
            try:
                while not self.stopped:
                    chunk = os.read(stdin_fd, 65536)
                    if not chunk:
                        if buffer:
                            self._put(buffer.decode("utf-8"))
                        break
                    buffer.extend(chunk)
                    while (end := buffer.find(b"\n")) >= 0:
                        line = bytes(buffer[: end + 1])
                        del buffer[: end + 1]
                        self._put(line.decode("utf-8"))
            except (OSError, UnicodeDecodeError) as exc:
                self.error = exc
            finally:
                self._put(None)

        def stop(self) -> None:
            self.stopped = True
            if not queue.full():
                queue.put_nowait(None)

        async def __aiter__(self) -> AsyncIterator[str]:
            while not self.stopped:
                line = await queue.get()
                if self.stopped or line is None:
                    return
                yield line

    stdin = Stdin()
    threading.Thread(
        target=stdin.read_pipe, name="DataLab-MCP-stdin", daemon=True
    ).start()
    return stdin, stdin.stop, lambda: stdin.error is not None


async def _relay(path: Path, info: connection.ConnectionInfo) -> None:
    import anyio  # pylint: disable=import-outside-toplevel
    import httpx  # pylint: disable=import-outside-toplevel
    from mcp.client.streamable_http import (  # pylint: disable=import-outside-toplevel
        streamable_http_client,
    )
    from mcp.server.stdio import stdio_server  # pylint: disable=import-outside-toplevel
    from mcp.shared.message import SessionMessage  # pylint: disable=import-outside-toplevel
    from mcp.types import (  # pylint: disable=import-outside-toplevel
        JSONRPCError,
        JSONRPCMessage,
        JSONRPCRequest,
        JSONRPCResponse,
    )

    timeout = httpx.Timeout(30.0, read=DEFAULT_CALL_TIMEOUT + 30.0)
    error: BridgeError | None = None
    async with httpx.AsyncClient(
        auth=_token_auth(path, info), timeout=timeout, trust_env=False
    ) as http:
        stdin, stop_stdin, stdin_failed = _stdin_stream()
        try:
            async with stdio_server(stdin=stdin) as (client_read, client_write):
                async with streamable_http_client(
                    info.url, http_client=http
                ) as streams:
                    server_read, server_write, _get_session_id = streams
                    finished = anyio.Event()
                    initialized = anyio.Event()
                    initialize_id: int | str | None = None
                    pending_write, pending_read = anyio.create_memory_object_stream[
                        SessionMessage
                    ](16)

                    def finish(reason: str | None = None) -> None:
                        nonlocal error
                        if not finished.is_set():
                            if reason is not None:
                                error = BridgeError(reason)
                            finished.set()

                    async def from_client() -> None:
                        nonlocal initialize_id
                        try:
                            async with pending_write:
                                async for message in client_read:
                                    if isinstance(message, Exception):
                                        finish(
                                            "The assistant sent an invalid MCP message."
                                        )
                                        return
                                    request = message.message.root
                                    if (
                                        initialize_id is None
                                        and isinstance(request, JSONRPCRequest)
                                        and request.method == "ping"
                                    ):
                                        # No HTTP session exists yet.
                                        await client_write.send(
                                            SessionMessage(
                                                JSONRPCMessage(
                                                    JSONRPCResponse(
                                                        jsonrpc="2.0",
                                                        id=request.id,
                                                        result={},
                                                    )
                                                )
                                            )
                                        )
                                        continue
                                    if (
                                        initialize_id is None
                                        and isinstance(request, JSONRPCRequest)
                                        and request.method == "initialize"
                                    ):
                                        initialize_id = request.id
                                        await server_write.send(message)
                                    else:
                                        await pending_write.send(message)
                        except (anyio.BrokenResourceError, anyio.ClosedResourceError):
                            finish("The DataLab MCP transport closed unexpectedly.")
                        else:
                            finish(
                                "Could not read the assistant's standard input."
                                if stdin_failed()
                                else None
                            )

                    async def send_pending() -> None:
                        try:
                            # HTTP needs the session ID before other POST requests.
                            await initialized.wait()
                            async with pending_read:
                                async for message in pending_read:
                                    await server_write.send(message)
                        except (anyio.BrokenResourceError, anyio.ClosedResourceError):
                            finish("The DataLab MCP transport closed unexpectedly.")

                    async def from_server() -> None:
                        try:
                            async for message in server_read:
                                if isinstance(message, Exception):
                                    finish("The DataLab MCP transport failed.")
                                    return
                                response = message.message.root
                                if (
                                    isinstance(
                                        response, (JSONRPCResponse, JSONRPCError)
                                    )
                                    and response.id == initialize_id
                                ):
                                    initialized.set()
                                await client_write.send(message)
                        except (anyio.BrokenResourceError, anyio.ClosedResourceError):
                            finish("The assistant's MCP transport closed unexpectedly.")
                        else:
                            finish("The DataLab MCP transport closed unexpectedly.")

                    async def watch_server() -> None:
                        parts = urlsplit(info.url)
                        assert parts.hostname is not None and parts.port is not None
                        failures = 0
                        while True:
                            await anyio.sleep(0.5)
                            try:
                                current = connection.read_connection(path)
                                if (current.pid, current.url) != (info.pid, info.url):
                                    finish("The DataLab MCP connection has changed.")
                                    return
                                with anyio.fail_after(2.0):
                                    stream = await anyio.connect_tcp(
                                        parts.hostname, parts.port
                                    )
                                    await stream.aclose()
                                failures = 0
                            except (
                                OSError,
                                connection.ConnectionFileError,
                                TimeoutError,
                            ):
                                failures += 1
                                if failures >= 2:
                                    finish("The DataLab MCP server has stopped.")
                                    return

                    async with anyio.create_task_group() as group:
                        group.start_soon(from_client)
                        group.start_soon(send_pending)
                        group.start_soon(from_server)
                        group.start_soon(watch_server)
                        await finished.wait()
                        group.cancel_scope.cancel()
                # The HTTP transport terminates its session before stdio closes.
                await client_write.aclose()
                if error is not None:
                    stop_stdin()
                    async for _message in client_read:
                        pass
        finally:
            stop_stdin()
    if error is not None:
        raise error


async def _run(path: Path, wait: float, check: bool) -> None:
    info = await _wait_for_server(path, wait)
    if check:
        print(
            f"DataLab MCP: connection file found; process running; "
            f"endpoint reachable and token accepted ({info.url}).",
            file=sys.stderr,
        )
    else:
        await _relay(path, info)


def _wait_value(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "must be a non-negative number of seconds"
        ) from exc
    if not math.isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError("must be a non-negative number of seconds")
    return seconds


def main(argv: list[str] | None = None) -> int:
    """Run the stdio bridge, or diagnose the DataLab connection."""
    parser = argparse.ArgumentParser(
        description="Connect an MCP assistant to the running DataLab session.",
        add_help=False,
    )
    parser.add_argument("-h", "--help", action="store_true", help="show this help")
    parser.add_argument("--version", action="store_true", help="show the version")
    parser.add_argument(
        "--connection-file",
        type=Path,
        default=connection.default_connection_file(),
        metavar="PATH",
    )
    parser.add_argument("--wait", type=_wait_value, default=0.0, metavar="SECONDS")
    parser.add_argument("--check", action="store_true", help="diagnose and exit")
    args = parser.parse_args(argv)
    if args.help:
        parser.print_help(file=sys.stderr)
        return 0
    if args.version:
        print(f"DataLab MCP bridge {__version__}", file=sys.stderr)
        return 0
    try:
        import anyio  # pylint: disable=import-outside-toplevel
        import httpx  # pylint: disable=import-outside-toplevel
        import mcp  # noqa: F401  # pylint: disable=import-outside-toplevel,unused-import
    except ImportError:
        print(
            "DataLab MCP: install the MCP support with "
            "'pip install datalab-platform[mcp]'.",
            file=sys.stderr,
        )
        return 1
    if sys.version_info < (3, 11):
        from exceptiongroup import (  # pylint: disable=import-outside-toplevel
            ExceptionGroup as GroupedException,
        )
    else:
        from builtins import (  # pylint: disable=import-outside-toplevel
            ExceptionGroup as GroupedException,
        )

    error: Exception | None = None
    expected_errors = (
        BridgeError,
        connection.ConnectionFileError,
        OSError,
        httpx.HTTPError,
    )
    try:
        anyio.run(_run, args.connection_file, args.wait, args.check)
    except expected_errors as exc:
        error = exc
    except GroupedException as exc:
        matched, unexpected = exc.split(expected_errors)
        if unexpected is not None:
            raise
        assert matched is not None
        error = matched
        while isinstance(error, GroupedException):
            error = error.exceptions[0]
    if error is not None:
        if isinstance(error, httpx.HTTPStatusError):
            detail = (
                f"The DataLab MCP endpoint returned HTTP {error.response.status_code}."
            )
        elif isinstance(error, httpx.HTTPError):
            detail = "The DataLab MCP endpoint is not reachable."
        else:
            detail = str(error)
        print(
            f"DataLab MCP: {detail} Start the server with File > Connect an external "
            "assistant (MCP)... or enable its automatic start.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
ASGI application of the MCP server (Streamable HTTP transport).

The application publishes the tools of :mod:`datalab.mcpserver.policy` at the
``/mcp`` endpoint. Every request must come from the loopback interface (``Host``
and ``Origin`` headers) and carry the server token (``Authorization: Bearer``).
Refused requests get a 403 response, including those with a missing or invalid
token.
"""

from __future__ import annotations

import contextlib
import json
import secrets
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import anyio
from mcp import types
from mcp.server import transport_security
from mcp.server.lowlevel import Server
from mcp.server.streamable_http import (
    MCP_PROTOCOL_VERSION_HEADER,
    MCP_SESSION_ID_HEADER,
)
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import (
    TransportSecurityMiddleware,
    TransportSecuritySettings,
)
from mcp.shared.version import SUPPORTED_PROTOCOL_VERSIONS
from starlette.applications import Starlette
from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from datalab import __version__
from datalab.aiassistant.tools.builtin import json_safe
from datalab.mcpserver.policy import published_tools

if TYPE_CHECKING:
    from datalab.aiassistant.tools.registry import Tool, ToolResult
    from datalab.mcpserver.executor import McpToolExecutor

MCP_PATH = "/mcp"

INSTRUCTIONS = (
    "Tools of the DataLab session running on this computer (signal and image "
    "processing). Call 'list_objects' to find the UUIDs of the objects, "
    "'list_available_operations' to find the operations and their parameters, "
    "then 'apply_operation' with explicit 'target_uuids'. Analyses store their "
    "results on the objects: read them with 'get_results'. Give absolute paths "
    "to 'load_file'. Use 'list_plugin_actions' and 'trigger_plugin_action' for "
    "the features of plugins, and 'create_and_run_macro' (when available) for "
    "complex multi-step scripts, after reading 'get_api_help'. The user confirms "
    "the actions modifying the workspace in DataLab, and every macro run."
)


class ToolCallError(Exception):
    """Error of a tool call, reported to the client as an error result.

    The message starts with the kind of error (e.g. ``refused: ...``).
    """

    def __init__(self, kind: str | None, message: str | None) -> None:
        super().__init__(f"{kind or 'failed'}: {message or 'unknown error'}")
        self.kind = kind


def tool_definition(tool: Tool) -> types.Tool:
    """Return the MCP definition of a tool."""
    return types.Tool(
        name=tool.name,
        description=tool.description,
        inputSchema=tool.parameters,
        annotations=types.ToolAnnotations(
            readOnlyHint=tool.readonly, openWorldHint=tool.open_world
        ),
    )


def tool_result_content(
    result: ToolResult,
) -> tuple[list[types.TextContent | types.ImageContent], dict[str, Any]]:
    """Return the MCP content of a successful result.

    Args:
        result: Result of the tool.

    Returns:
        The content blocks (JSON text, then images) and the structured content.

    Raises:
        ToolCallError: The tool failed.
    """
    if not result.ok:
        raise ToolCallError(result.error_kind, result.error)
    data = json_safe(result.data)
    if result.images and isinstance(data, dict):
        # The note tells the AI Assistant panel where to find the image
        data.pop("note", None)
    structured = data if isinstance(data, dict) else {"result": data}
    content: list[types.TextContent | types.ImageContent] = [
        types.TextContent(type="text", text=json.dumps(data, indent=2))
    ]
    for mime_type, b64_data in result.images:
        content.append(
            types.ImageContent(type="image", data=b64_data, mimeType=mime_type)
        )
    return content, structured


def _client_name(server: Server) -> str | None:
    """Return the name of the client of the current request, if known."""
    try:
        params = server.request_context.session.client_params
    except LookupError:
        return None
    if params is None:
        return None
    return params.clientInfo.name


def build_mcp_server(executor: McpToolExecutor) -> Server:
    """Return the MCP server publishing the tools of ``executor``."""
    server = Server("DataLab", version=__version__, instructions=INSTRUCTIONS)
    registry = executor.registry

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [tool_definition(tool) for tool in published_tools(registry)]

    # The tool registry validates the arguments, as for the AI Assistant panel
    @server.call_tool(validate_input=False)
    async def call_tool(name: str, arguments: dict[str, Any]):
        result = await executor.call(name, arguments or {}, _client_name(server))
        return tool_result_content(result)

    return server


def _allowed_hosts(port: int) -> list[str]:
    return [f"127.0.0.1:{port}", f"localhost:{port}"]


def _allowed_origins(port: int) -> list[str]:
    return [f"http://{host}" for host in _allowed_hosts(port)]


class AuthMiddleware:
    """ASGI middleware checking the origin and the token of each request.

    Args:
        app: Wrapped ASGI application.
        port: Port of the server.
        get_token: Callable returning the current token (it may be renewed while
         the server runs).
    """

    def __init__(self, app, port: int, get_token: Callable[[], str]) -> None:
        self.app = app
        self.hosts = set(_allowed_hosts(port))
        self.origins = set(_allowed_origins(port))
        self.get_token = get_token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope["headers"]
        }
        response = None
        origin = headers.get("origin")
        if headers.get("host") not in self.hosts:
            response = JSONResponse({"error": "Invalid Host header"}, status_code=403)
        elif origin is not None and origin not in self.origins:
            response = JSONResponse({"error": "Origin not allowed"}, status_code=403)
        else:
            scheme, _sep, credentials = headers.get("authorization", "").partition(" ")
            if scheme.lower() != "bearer" or not secrets.compare_digest(
                credentials.strip().encode(), self.get_token().encode()
            ):
                # Not 401: MCP clients answer 401 with an OAuth sign-in, which this
                # server does not support, hiding the actual cause to the user
                response = JSONResponse(
                    {
                        "error": "Missing or invalid DataLab MCP token: enter the "
                        "current token shown by DataLab"
                    },
                    status_code=403,
                )
        if response is not None:
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


@dataclass(eq=False)
class _GetStream:
    """An HTTP GET stream belonging to one MCP session."""

    cancel: anyio.CancelScope
    done: anyio.Event
    response_started: bool = False
    response_complete: bool = False


class _McpEndpoint:
    """ASGI endpoint passing the requests to the session manager."""

    def __init__(
        self,
        session_manager: StreamableHTTPSessionManager,
        security_settings: TransportSecuritySettings,
    ) -> None:
        self.session_manager = session_manager
        self.security = TransportSecurityMiddleware(security_settings)
        self.get_streams: dict[str, set[_GetStream]] = {}
        self.closing: dict[str, anyio.Event] = {}
        self.delete_request: ASGIApp = self._handle_delete
        # MCP 1.30 limits request bodies before handling them; 1.24 has no limit.
        # Reuse the SDK's limiter before closing a GET so a rejected DELETE
        # cannot disconnect an otherwise valid stream.
        max_body_size = getattr(session_manager, "max_request_body_size", None)
        if max_body_size is not None:
            limiter = getattr(transport_security, "RequestBodyLimitMiddleware")
            self.delete_request = limiter(self._handle_delete, max_body_size)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        headers = Headers(scope=scope)
        session_id = headers.get(MCP_SESSION_ID_HEADER)
        if scope["method"] == "GET" and session_id:
            await self._wait_for_close(session_id)
            await self._handle_get(session_id, scope, receive, send)
            return
        if scope["method"] == "DELETE":
            await self.delete_request(scope, receive, send)
            return
        await self.session_manager.handle_request(scope, receive, send)

    async def _handle_delete(self, scope: Scope, receive: Receive, send: Send) -> None:
        headers = Headers(scope=scope)
        session_id = headers.get(MCP_SESSION_ID_HEADER)
        version = headers.get(MCP_PROTOCOL_VERSION_HEADER)
        # Leave invalid termination requests to the SDK without closing a stream.
        if (
            not session_id
            or (version is not None and version not in SUPPORTED_PROTOCOL_VERSIONS)
            or await self.security.validate_request(Request(scope)) is not None
        ):
            await self.session_manager.handle_request(scope, receive, send)
            return
        await self._wait_for_close(session_id)
        done = self.closing[session_id] = anyio.Event()
        # The SDK closes both ends of the GET stream on DELETE. Let its writer
        # finish first, or AnyIO 4.16 logs normal shutdown as an error.
        try:
            streams = tuple(self.get_streams.get(session_id, ()))
            for stream in streams:
                stream.cancel.cancel()
            with anyio.fail_after(5):
                for stream in streams:
                    await stream.done.wait()
            await self.session_manager.handle_request(scope, receive, send)
        finally:
            del self.closing[session_id]
            done.set()

    async def _wait_for_close(self, session_id: str) -> None:
        while session_id in self.closing:
            await self.closing[session_id].wait()

    async def _handle_get(
        self, session_id: str, scope: Scope, receive: Receive, send: Send
    ) -> None:
        stream = _GetStream(anyio.CancelScope(), anyio.Event())
        self.get_streams.setdefault(session_id, set()).add(stream)

        async def send_response(message: Message) -> None:
            await send(message)
            if message["type"] == "http.response.start":
                stream.response_started = True
            elif message["type"] == "http.response.body" and not message.get(
                "more_body", False
            ):
                stream.response_complete = True

        try:
            with stream.cancel:
                await self.session_manager.handle_request(scope, receive, send_response)
            if stream.cancel.cancel_called and not stream.response_complete:
                if not stream.response_started:
                    await send(
                        {"type": "http.response.start", "status": 204, "headers": []}
                    )
                await send(
                    {"type": "http.response.body", "body": b"", "more_body": False}
                )
        finally:
            streams = self.get_streams[session_id]
            streams.remove(stream)
            if not streams:
                del self.get_streams[session_id]
            stream.done.set()


def build_app(executor: McpToolExecutor, port: int, get_token: Callable[[], str]):
    """Return the ASGI application of the MCP server.

    A session manager runs only once: build a new application at each start.

    Args:
        executor: Executor of the tool calls.
        port: Port of the server.
        get_token: Callable returning the current token.
    """
    security_settings = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=_allowed_hosts(port),
        allowed_origins=_allowed_origins(port),
    )
    session_manager = StreamableHTTPSessionManager(
        app=build_mcp_server(executor), security_settings=security_settings
    )

    @contextlib.asynccontextmanager
    async def lifespan(_app) -> AsyncIterator[None]:
        async with session_manager.run():
            yield

    app = Starlette(
        routes=[
            Route(MCP_PATH, endpoint=_McpEndpoint(session_manager, security_settings))
        ],
        lifespan=lifespan,
    )
    return AuthMiddleware(app, port, get_token)

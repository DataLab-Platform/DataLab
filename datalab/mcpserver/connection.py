# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""Connection file shared by DataLab and its MCP stdio bridge.

This module deliberately depends only on the standard library and DataLab's
lightweight package metadata: the bridge must not load the GUI.
"""

from __future__ import annotations

import ipaddress
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator
from urllib.parse import urlsplit

from datalab import __version__

CONNECTION_FILE_NAME = "mcp_connection.json"


class ConnectionFileError(ValueError):
    """The connection file is invalid or describes a stopped DataLab."""


@dataclass(frozen=True)
class ConnectionInfo:
    """Information needed to connect to one DataLab MCP server."""

    url: str
    token: str = field(repr=False)
    pid: int
    version: str


def default_connection_file() -> Path:
    """Return the default path without relying on optional environment variables.

    A non-default configuration directory is passed explicitly to the bridge.
    """
    major = __version__.split(".", maxsplit=1)[0]
    name = "DataLab" if major == "0" else f"DataLab_v{major}"
    base = Path.home()
    if sys.platform.startswith("linux"):
        base /= ".config"
    return base / f".{name}" / CONNECTION_FILE_NAME


def _validate_url(url: str) -> None:
    try:
        parts = urlsplit(url)
        hostname, port = parts.hostname, parts.port
        is_loopback = hostname == "localhost" or (
            hostname is not None and ipaddress.ip_address(hostname).is_loopback
        )
    except ValueError as exc:
        raise ConnectionFileError("Invalid MCP connection URL.") from exc
    if (
        parts.scheme != "http"
        or not is_loopback
        or not port
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
    ):
        raise ConnectionFileError("The MCP connection URL must be a loopback HTTP URL.")


def _parse_connection(data: object) -> ConnectionInfo:
    if not isinstance(data, dict):
        raise ConnectionFileError("Invalid MCP connection file.")
    url, token, pid, version = (
        data.get("url"),
        data.get("token"),
        data.get("pid"),
        data.get("version"),
    )
    if (
        not isinstance(url, str)
        or not isinstance(token, str)
        or not token
        or not isinstance(pid, int)
        or isinstance(pid, bool)
        or pid <= 0
        or pid > 0xFFFFFFFF
        or not isinstance(version, str)
        or not version
    ):
        raise ConnectionFileError("Invalid MCP connection file.")
    _validate_url(url)
    return ConnectionInfo(url=url, token=token, pid=pid, version=version)


def is_process_running(pid: int) -> bool:
    """Return whether ``pid`` is running, without modifying that process."""
    if os.name == "nt":
        # os.kill(pid, 0) terminates a process on Windows.
        import ctypes  # pylint: disable=import-outside-toplevel
        from ctypes import wintypes  # pylint: disable=import-outside-toplevel

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.DWORD),
        )
        kernel.GetExitCodeProcess.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle.restype = wintypes.BOOL
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            error = ctypes.get_last_error()
            if error == 87:  # ERROR_INVALID_PARAMETER: no such process
                return False
            if error == 5:  # ERROR_ACCESS_DENIED: the process exists
                return True
            raise ctypes.WinError(error)
        try:
            exit_code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                raise ctypes.WinError(ctypes.get_last_error())
            return exit_code.value == 259  # STILL_ACTIVE
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, OverflowError):
        return False
    except PermissionError:
        return True
    return True


def _load_connection(path: Path) -> ConnectionInfo:
    try:
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConnectionFileError("Invalid MCP connection file.") from exc
    return _parse_connection(data)


def read_connection(path: Path) -> ConnectionInfo:
    """Read and validate the connection, rejecting stale process IDs."""
    info = _load_connection(path)
    if not is_process_running(info.pid):
        raise ConnectionFileError("The DataLab process is no longer running.")
    return info


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    """Serialize writes and ownership-checked removal across DataLab processes."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(descriptor, "r+b") as lock:
        if os.name == "nt":
            import msvcrt  # pylint: disable=import-outside-toplevel

            if os.fstat(lock.fileno()).st_size == 0:
                lock.write(b"\0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl  # pylint: disable=import-outside-toplevel

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def write_connection(path: Path, info: ConnectionInfo) -> None:
    """Atomically write a user-readable-only connection file."""
    _parse_connection(asdict(info))
    with _locked(path):
        descriptor, temporary = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(asdict(info), stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def remove_connection(path: Path, pid: int, url: str) -> bool:
    """Remove the file only if it still describes the given server."""
    with _locked(path):
        try:
            info = _load_connection(path)
        except FileNotFoundError:
            return False
        if info.pid != pid or info.url != url:
            return False
        path.unlink()
        return True

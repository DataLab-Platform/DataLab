# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
GUI of the MCP server: menu action and connection dialog.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from guidata.configtools import get_icon
from guidata.qthelpers import create_action
from qtpy import QtCore as QC
from qtpy import QtWidgets as QW

from datalab.config import APP_NAME, IS_FROZEN, Conf, _
from datalab.mcpserver import MCP_AVAILABLE, connection, mcp_unavailable_message
from datalab.mcpserver.controller import DEFAULT_MCP_PORT, McpServerController

if TYPE_CHECKING:
    from datalab.gui.main import DLMainWindow


def bridge_command() -> Path | None:
    """Return the installed console bridge next to the current executable."""
    name = "DataLab-mcp" if IS_FROZEN else "datalab-mcp"
    if os.name == "nt":
        name += ".exe"
    command = Path(sys.executable).absolute().parent / name
    if command.is_file() and os.access(command, os.X_OK):
        return command
    return None


def stdio_configuration(command: Path, connection_file: Path) -> str:
    """Return a portable stdio configuration, without a URL or token."""
    args = []
    if os.path.normcase(str(connection_file.absolute())) != os.path.normcase(
        str(connection.default_connection_file().absolute())
    ):
        args = ["--connection-file", str(connection_file.absolute())]
    return json.dumps(
        {
            "mcpServers": {
                "datalab": {
                    "type": "stdio",
                    "command": str(command),
                    "args": args,
                    "tools": ["*"],
                }
            }
        },
        indent=2,
    )


def http_configuration(url: str) -> str:
    """Return a portable HTTP configuration using an environment token."""
    return json.dumps(
        {
            "mcpServers": {
                "datalab": {
                    "type": "http",
                    "url": url,
                    "headers": {"Authorization": "Bearer ${DATALAB_MCP_TOKEN}"},
                    "tools": ["*"],
                }
            }
        },
        indent=2,
    )


class McpConnectionDialog(QW.QDialog):
    """Dialog controlling the MCP server and showing how to connect to it."""

    def __init__(self, controller: McpServerController, parent: QW.QWidget) -> None:
        super().__init__(parent)
        self._controller = controller
        self.setWindowTitle(_("Connect an external assistant"))
        self.setWindowIcon(get_icon("ai-assistant.svg"))
        self.setMinimumWidth(560)
        layout = QW.QVBoxLayout(self)

        intro = QW.QLabel(
            _(
                "The MCP server lets an external assistant (e.g. VS Code Copilot) "
                "use the tools of the AI Assistant on this DataLab session. It "
                "listens on this computer only and needs the token below. Unless "
                "you approve its calls automatically, you confirm every action "
                "modifying the workspace, as in the AI Assistant panel. You always "
                "confirm macro runs."
            ),
            self,
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        status_layout = QW.QHBoxLayout()
        self._status_label = QW.QLabel(self)
        status_layout.addWidget(self._status_label, 1)
        self._start_stop_button = QW.QPushButton(self)
        self._start_stop_button.clicked.connect(self._toggle_server)
        status_layout.addWidget(self._start_stop_button)
        layout.addLayout(status_layout)

        form = QW.QFormLayout()
        self._url_edit = QW.QLineEdit(self)
        self._url_edit.setReadOnly(True)
        form.addRow(_("URL:"), self._with_button(self._url_edit, self._copy_url))
        self._token_edit = QW.QLineEdit(self)
        self._token_edit.setReadOnly(True)
        self._token_edit.setEchoMode(QW.QLineEdit.Password)
        token_widget = self._with_button(self._token_edit, self._copy_token)
        self._renew_button = QW.QPushButton(_("Renew"), self)
        self._renew_button.setToolTip(
            _("Replace the token: the assistants using the former token are refused")
        )
        self._renew_button.clicked.connect(self._renew_token)
        token_widget.layout().addWidget(self._renew_button)
        form.addRow(_("Token:"), token_widget)
        self._show_token_box = QW.QCheckBox(_("Show token"), self)
        self._show_token_box.toggled.connect(
            lambda state: self._token_edit.setEchoMode(
                QW.QLineEdit.Normal if state else QW.QLineEdit.Password
            )
        )
        form.addRow("", self._show_token_box)
        layout.addLayout(form)

        method_layout = QW.QHBoxLayout()
        method_layout.addWidget(QW.QLabel(_("Connection method:"), self))
        self._method_box = QW.QComboBox(self)
        self._method_box.addItem(_("Stdio bridge (recommended)"), "stdio")
        self._method_box.addItem(_("HTTP with environment token"), "http")
        self._method_box.currentIndexChanged.connect(self.update_state)
        method_layout.addWidget(self._method_box, 1)
        layout.addLayout(method_layout)
        self._config_edit = QW.QPlainTextEdit(self)
        self._config_edit.setReadOnly(True)
        self._config_edit.setMinimumHeight(220)
        layout.addWidget(self._config_edit)

        self._token_hint = QW.QLabel(self)
        self._token_hint.setWordWrap(True)
        layout.addWidget(self._token_hint)

        destination = QW.QLabel(
            _(
                "VS Code: save this in .mcp.json at the workspace root, or use "
                "MCP: Add Server > Copilot Global for your user configuration."
            ),
            self,
        )
        destination.setWordWrap(True)
        layout.addWidget(destination)

        self._autostart_box = QW.QCheckBox(
            _("Start the MCP server automatically when DataLab opens"), self
        )
        self._autostart_box.toggled.connect(Conf.mcp_autostart.set)
        layout.addWidget(self._autostart_box)

        self._auto_approve_box = QW.QCheckBox(
            _("Approve the calls automatically (except macro runs)"), self
        )
        self._auto_approve_box.setToolTip(
            _(
                "Run the tool calls of external assistants without confirmation, "
                "including those modifying the workspace, except macro runs"
            )
        )
        self._auto_approve_box.toggled.connect(Conf.mcp_auto_approve.set)
        layout.addWidget(self._auto_approve_box)

        button_box = QW.QDialogButtonBox(self)
        self._copy_config_button = button_box.addButton(
            _("Copy configuration"), QW.QDialogButtonBox.ActionRole
        )
        self._copy_config_button.clicked.connect(self._copy_configuration)
        close_button = button_box.addButton(QW.QDialogButtonBox.Close)
        close_button.clicked.connect(self.accept)
        layout.addWidget(button_box)

        controller.server_started.connect(self.update_state)
        controller.server_stopped.connect(self.update_state)
        self.update_state()

    def _with_button(self, edit: QW.QLineEdit, slot) -> QW.QWidget:
        """Return a widget with ``edit`` and a copy button calling ``slot``."""
        widget = QW.QWidget(self)
        layout = QW.QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit, 1)
        button = QW.QToolButton(widget)
        button.setIcon(get_icon("copy_connection_info.svg"))
        button.setToolTip(_("Copy to clipboard"))
        button.clicked.connect(slot)
        layout.addWidget(button)
        return widget

    def update_state(self, *_args) -> None:
        """Update the dialog from the state of the server."""
        running = self._controller.is_running
        if running:
            self._status_label.setText(_("Status: running"))
            self._start_stop_button.setText(_("Stop server"))
        else:
            self._status_label.setText(_("Status: not running"))
            self._start_stop_button.setText(_("Start server"))
        self._url_edit.setText(self._controller.url or "")
        self._token_edit.setText(self._controller.token or "")
        for widget in (self._url_edit, self._token_edit):
            widget.setEnabled(running)
        from_environment = self._controller.token_from_environment
        self._renew_button.setEnabled(running and not from_environment)
        self._renew_button.setToolTip(
            _("The token is set by DATALAB_MCP_TOKEN and cannot be renewed here.")
            if from_environment
            else _(
                "Replace the token: the assistants using the former token are refused"
            )
        )
        if self._method_box.currentData() == "stdio":
            command = bridge_command()
            config = (
                stdio_configuration(command, self._controller.connection_file)
                if command is not None
                else ""
            )
            hint = (
                _(
                    "The bridge reads the connection file and follows token and port "
                    "changes. Start DataLab on the same computer as the assistant."
                )
                if command is not None
                else _(
                    "The datalab-mcp console command was not found next to the Python "
                    "interpreter. Reinstall DataLab with its MCP extra."
                )
            )
        else:
            hint = _(
                "HTTP needs a stable token: set DATALAB_MCP_TOKEN for both DataLab "
                "and the assistant, or use the persistent token and set the same "
                "value in the assistant's environment."
            )
            url = self._controller.url
            config = http_configuration(url) if url else ""
            if url:
                preferred = int(
                    os.environ.get("DATALAB_MCP_PORT")
                    or Conf.mcp_port.get(DEFAULT_MCP_PORT)
                )
                actual = urlsplit(url).port
                if actual != preferred:
                    hint += " " + _(
                        "The server is using port %(actual)s instead of the preferred "
                        "port %(preferred)s; its URL may change on restart."
                    ) % {"actual": actual, "preferred": preferred}
            else:
                hint += " " + _("Start the server to obtain its HTTP configuration.")
        self._config_edit.setPlainText(config)
        self._copy_config_button.setEnabled(bool(config))
        self._token_hint.setText(hint)
        # The option may have been changed in the settings meanwhile
        with QC.QSignalBlocker(self._autostart_box):
            self._autostart_box.setChecked(bool(Conf.mcp_autostart.get(False)))
        with QC.QSignalBlocker(self._auto_approve_box):
            self._auto_approve_box.setChecked(bool(Conf.mcp_auto_approve.get(False)))

    def _toggle_server(self) -> None:
        """Start or stop the server."""
        if self._controller.is_running:
            self._controller.stop()
            return
        try:
            self._controller.start()
        except Exception as exc:  # pylint: disable=broad-exception-caught
            QW.QMessageBox.critical(self, APP_NAME, str(exc))

    def _copy_url(self) -> None:
        QW.QApplication.clipboard().setText(self._controller.url or "")

    def _copy_token(self) -> None:
        QW.QApplication.clipboard().setText(self._controller.token or "")

    def _copy_configuration(self) -> None:
        QW.QApplication.clipboard().setText(self._config_edit.toPlainText())

    def _renew_token(self) -> None:
        """Renew the token after confirmation."""
        answer = QW.QMessageBox.question(
            self,
            APP_NAME,
            _(
                "The connected assistants will be refused until they use the new "
                "token. Renew the token?"
            ),
        )
        if answer == QW.QMessageBox.Yes:
            try:
                self._controller.renew_token()
            except (OSError, RuntimeError) as exc:
                QW.QMessageBox.critical(self, APP_NAME, str(exc))
            else:
                self.update_state()


class McpActions:
    """Menu action and dialog of the MCP server of a DataLab main window."""

    def __init__(self, main_window: DLMainWindow) -> None:
        self._main_window = main_window
        self.controller = McpServerController(main_window)
        self._dialog: McpConnectionDialog | None = None
        self.action = create_action(
            main_window,
            _("Connect an external assistant (MCP)..."),
            icon=get_icon("ai-assistant.svg"),
            triggered=self.show_dialog,
            tip=_(
                "Let an external assistant (e.g. VS Code Copilot) use the tools "
                "of the AI Assistant on this session"
            ),
        )
        if not MCP_AVAILABLE:
            self.action.setEnabled(False)
            self.action.setToolTip(mcp_unavailable_message(_))

    def show_dialog(self) -> None:
        """Show the connection dialog."""
        if self._dialog is None:
            self._dialog = McpConnectionDialog(self.controller, self._main_window)
        else:
            self._dialog.update_state()
        self._dialog.show()
        self._dialog.raise_()
        self._dialog.activateWindow()

    def cleanup(self) -> None:
        """Stop the server and close the dialog (main window closing)."""
        self.controller.stop()
        if self._dialog is not None:
            self._dialog.close()
            self._dialog = None

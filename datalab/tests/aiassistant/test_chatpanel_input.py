# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""Keyboard input in the AI Assistant chat panel."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from unittest.mock import Mock

import pytest
from qtpy import QtCore as QC
from qtpy import QtGui as QG
from qtpy.QtTest import QTest

from datalab.aiassistant.widgets import chatpanel
from datalab.tests import datalab_test_app_context


@pytest.fixture
def panel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[chatpanel.AIAssistantPanel, None, None]:
    """Keep conversation and prompt history separate from the user's data."""
    monkeypatch.setattr(chatpanel, "get_config_path", lambda name: str(tmp_path / name))
    with datalab_test_app_context(console=False, exec_loop=False) as win:
        try:
            yield win.aiassistantpanel
        finally:
            # Qt retains QTest's synthetic modifiers until a modifier-free event.
            QTest.keyRelease(win.aiassistantpanel.input_edit, QC.Qt.Key_Control)


@pytest.mark.parametrize("key", [QC.Qt.Key_Return, QC.Qt.Key_Enter])
@pytest.mark.parametrize("control", [False, True])
def test_enter_sends_prompt(panel, monkeypatch, key, control) -> None:
    """Both Enter keys send, with or without the existing Ctrl shortcut."""
    send = Mock()
    monkeypatch.setattr(panel, "_on_send", send)
    panel.input_edit.setPlainText("First line\nSecond line")
    panel.input_edit.moveCursor(QG.QTextCursor.End)
    modifiers = QC.Qt.ControlModifier if control else QC.Qt.NoModifier
    if key == QC.Qt.Key_Enter:
        modifiers |= QC.Qt.KeypadModifier

    QTest.keyClick(panel.input_edit, key, modifiers)

    send.assert_called_once_with()
    assert panel.input_edit.toPlainText() == "First line\nSecond line"


@pytest.mark.parametrize("key", [QC.Qt.Key_Return, QC.Qt.Key_Enter])
@pytest.mark.parametrize("control", [False, True])
def test_shift_enter_inserts_newline(panel, monkeypatch, key, control) -> None:
    """Shift takes precedence over Ctrl and never submits the draft."""
    send = Mock()
    monkeypatch.setattr(panel, "_on_send", send)
    panel.input_edit.setPlainText("First line")
    panel.input_edit.moveCursor(QG.QTextCursor.End)
    modifiers = QC.Qt.ShiftModifier
    if control:
        modifiers |= QC.Qt.ControlModifier
    if key == QC.Qt.Key_Enter:
        modifiers |= QC.Qt.KeypadModifier

    QTest.keyClick(panel.input_edit, key, modifiers)

    send.assert_not_called()
    assert panel.input_edit.toPlainText() == "First line\n"


def test_alt_enter_does_not_send(panel, monkeypatch) -> None:
    """Alt+Enter is not an additional send shortcut."""
    send = Mock()
    monkeypatch.setattr(panel, "_on_send", send)
    panel.input_edit.setPlainText("Draft")

    QTest.keyClick(panel.input_edit, QC.Qt.Key_Return, QC.Qt.AltModifier)

    send.assert_not_called()


def test_multiline_draft_survives_history_navigation(panel) -> None:
    """History restores a multiline draft edited with Shift+Enter."""
    panel._input_history.add("Previous prompt")
    panel.input_edit.setPlainText("Draft")
    panel.input_edit.moveCursor(QG.QTextCursor.End)
    QTest.keyClick(panel.input_edit, QC.Qt.Key_Return, QC.Qt.ShiftModifier)
    QTest.keyClicks(panel.input_edit, "Second line")

    QTest.keyClick(panel.input_edit, QC.Qt.Key_Up, QC.Qt.ControlModifier)
    assert panel.input_edit.toPlainText() == "Previous prompt"
    QTest.keyClick(panel.input_edit, QC.Qt.Key_Down, QC.Qt.ControlModifier)
    assert panel.input_edit.toPlainText() == "Draft\nSecond line"

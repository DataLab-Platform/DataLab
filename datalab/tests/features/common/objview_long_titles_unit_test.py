# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
Long titles in the object lists.

Titles wider than the signal and image lists make them scroll horizontally: the
lists keep this horizontal position when the current item changes, and the
tooltip of each item gives its whole title. Tooltips show titles and metadata as
is, even when they contain HTML special characters.
"""

# pylint: disable=invalid-name  # Allows short reference names like x, y, ...

from __future__ import annotations

import numpy as np
from qtpy import QtCore as QC
from qtpy import QtGui as QG
from qtpy import QtWidgets as QW
from qtpy.QtTest import QTest
from sigima.objects import SignalObj, create_signal

from datalab.gui.objectview import SimpleObjectTree
from datalab.gui.panel.base import BaseDataPanel
from datalab.objectmodel import get_title_reference, get_uuid
from datalab.tests import datalab_test_app_context

LONG_TITLE = "sample=A42_exposure=10ms_gain=12dB_temperature=21.4C_" * 8


def add_signals(panel: BaseDataPanel, *titles: str) -> list[SignalObj]:
    """Add signals to the current group of a panel"""
    x = np.linspace(0.0, 1.0, 20)
    signals = [create_signal(title, x, x) for title in titles]
    for signal in signals:
        panel.add_object(signal)
    return signals


def item_rect(view: SimpleObjectTree, obj: SignalObj) -> QC.QRect:
    """Return the rectangle of the item of an object, in viewport coordinates"""
    return view.visualItemRect(view.get_item_from_id(get_uuid(obj)))


def is_row_visible(view: SimpleObjectTree, obj: SignalObj) -> bool:
    """Return True if the row of the item of an object is vertically visible"""
    rect = item_rect(view, obj)
    return rect.top() >= 0 and rect.bottom() < view.viewport().height()


def test_horizontal_position_kept_when_current_item_changes() -> None:
    """Changing the current item scrolls vertically to it, but keeps the horizontal
    position of the list: by program, by a click (Qt scrolls to the clicked item
    once the double-click interval has elapsed) and with the arrow keys."""
    with datalab_test_app_context(console=False) as win:
        view = win.signalpanel.objview
        signals = add_signals(
            win.signalpanel, *(f"{LONG_TITLE}{index}" for index in range(30))
        )
        QW.QApplication.processEvents()  # Update the scroll bar ranges
        hbar, vbar = view.horizontalScrollBar(), view.verticalScrollBar()
        assert hbar.maximum() > 0 and vbar.maximum() > 0
        hbar.setValue(hbar.maximum() // 2)
        position = hbar.value()
        # By program: the first object is scrolled into view
        assert not is_row_visible(view, signals[0])
        view.set_current_item_id(get_uuid(signals[0]))
        assert is_row_visible(view, signals[0])
        assert hbar.value() == position
        # By a click
        click_pos = QC.QPoint(10, item_rect(view, signals[1]).center().y())
        QTest.mouseClick(view.viewport(), QC.Qt.LeftButton, QC.Qt.NoModifier, click_pos)
        QTest.qWait(QW.QApplication.doubleClickInterval() + 200)
        assert view.get_current_item_id() == get_uuid(signals[1])
        assert hbar.value() == position
        # With the arrow keys
        QTest.keyClick(view, QC.Qt.Key_Down)
        assert view.get_current_item_id() == get_uuid(signals[2])
        assert hbar.value() == position


def test_tooltip_starts_with_whole_title() -> None:
    """The tooltip of each object and group starts with its whole title, shown as
    is even when it contains HTML special characters."""
    with datalab_test_app_context(console=False) as win:
        panel = win.signalpanel
        view = panel.objview
        (sig,) = add_signals(panel, f"<A&B> {LONG_TITLE}")
        group = panel.add_group(f"Group <G&H> {LONG_TITLE}")
        for obj in (sig, group):
            doc = QG.QTextDocument()
            doc.setHtml(view.get_item_from_id(get_uuid(obj)).toolTip(0))
            assert doc.toPlainText().splitlines()[0] == obj.title


def test_tooltip_shows_html_special_characters() -> None:
    """The tooltip of each object shows the titles of its source objects and its
    metadata items as is, even when they contain HTML special characters."""
    with datalab_test_app_context(console=False) as win:
        panel = win.signalpanel
        view = panel.objview
        x = np.linspace(0.0, 1.0, 20)
        src = create_signal("A <B> & C", x, x)
        src.metadata.update({"note": "<none>", "a<b>": "x & y"})
        panel.add_object(src)
        reference = get_title_reference(src)
        (dst,) = add_signals(panel, f"derivative({reference})")

        def tooltip_lines(obj: SignalObj) -> list[str]:
            doc = QG.QTextDocument()
            doc.setHtml(view.get_item_from_id(get_uuid(obj)).toolTip(0))
            return doc.toPlainText().splitlines()

        src_lines = tooltip_lines(src)
        assert "note: <none>" in src_lines
        assert "a<b>: x & y" in src_lines
        assert any(
            line.startswith(f"{reference} → A <B> & C") for line in tooltip_lines(dst)
        )

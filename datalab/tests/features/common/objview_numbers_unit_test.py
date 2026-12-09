# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
Numbers and references of objects and groups in the object lists, and in the
internal console.

Each signal, image and group item shows its number left of its title: ``dl[3]``
(or ``get_object(3)``) returns the object numbered 3 in the current panel, and
``select_groups([1])`` selects the group numbered G1. Its ``#UUID8`` reference is
shown below its title (or after it, on the same line, or not at all). In the
internal console, ``dl`` lists the number, ``#UUID8`` reference and title of each
object, and ``dl["#1a2b3c4d"]`` returns the object shown with this reference.
"""

# pylint: disable=invalid-name  # Allows short reference names like x, y, ...

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from qtpy import QtCore as QC
from qtpy import QtGui as QG
from sigima.objects import SignalObj, create_image, create_signal

from datalab.config import Conf
from datalab.gui.objectview import ObjectView, SimpleObjectTree
from datalab.gui.panel.base import BaseDataPanel
from datalab.objectmodel import get_short_uuid, get_title_reference, get_uuid
from datalab.tests import datalab_test_app_context
from datalab.utils.qthelpers import view_item_option


def add_signals(panel: BaseDataPanel, *titles: str) -> list[SignalObj]:
    """Add signals to the current group of a panel"""
    x = np.linspace(0.0, 1.0, 20)
    signals = [create_signal(title, x, x) for title in titles]
    for signal in signals:
        panel.add_object(signal)
    return signals


def index_of(view: SimpleObjectTree, uuid: str) -> QC.QModelIndex:
    """Return the model index of the item of an object or group"""
    return view.indexFromItem(view.get_item_from_id(uuid))


def shown_numbers(view: SimpleObjectTree) -> list[str]:
    """Return the numbers shown by the items of a tree, in tree order"""
    return [
        view.get_number_text(view.indexFromItem(item)) for item in view.iter_items()
    ]


class RecordingPainter(QG.QPainter):
    """Painter recording the texts drawn with it, and their bounding rectangles"""

    def __init__(self, device: QG.QPaintDevice) -> None:
        super().__init__(device)
        self.texts: list[str] = []
        self.rects: list[QC.QRect] = []

    def drawText(self, *args) -> None:  # pylint: disable=arguments-differ
        """Record the text and its bounding rectangle, then draw it"""
        self.texts.append(args[-1])
        self.rects.append(self.boundingRect(*args))
        super().drawText(*args)


def paint_item(view: ObjectView, uuid: str) -> tuple[RecordingPainter, QC.QRect]:
    """Paint an item, and return the painter (whose recorded texts are the ones
    drawn as plain texts: the title is drawn as a rich text document) and the
    rectangle of the item"""
    index = index_of(view, uuid)
    option = view_item_option(view)
    option.rect = view.visualRect(index)
    image = QG.QImage(option.rect.size() + QC.QSize(1, 1), QG.QImage.Format_ARGB32)
    painter = RecordingPainter(image)
    try:
        view.title_delegate.paint(painter, option, index)
    finally:
        painter.end()
    return painter, option.rect


def painted_number(view: ObjectView, uuid: str) -> list[str]:
    """Paint an item, and return the texts drawn as plain texts"""
    return paint_item(view, uuid)[0].texts


def reference_positions(view: ObjectView, uuid: str) -> list[int]:
    """Return the viewport X coordinates where the first line of the title of an
    item shows a clickable reference"""
    rect = view.visualRect(index_of(view, uuid))
    y = rect.top() + view.fontMetrics().height() // 2
    return [
        x
        for x in range(rect.left(), rect.right())
        if view.title_reference_at(QC.QPoint(x, y)) is not None
    ]


def test_numbers_follow_object_positions() -> None:
    """Objects are numbered across groups (as ``get_object``), groups G1 to Gn, and
    the numbers follow removals and moves."""
    with datalab_test_app_context(console=False) as win:
        panel = win.signalpanel
        view = panel.objview
        sig1, sig2 = add_signals(panel, "Signal 1", "Signal 2")
        panel.add_group("Group 2", select=True)
        (sig3,) = add_signals(panel, "Signal 3")
        assert view.are_numbers_visible()
        assert shown_numbers(view) == ["G1", "1", "2", "G2", "3"]
        assert win.get_object(3) is sig3
        assert painted_number(view, get_uuid(sig3)) == ["3"]
        # Numbers are vertically centered on the icons, which are centered on the
        # items (whose titles are followed by their #UUID8 reference)
        group_uuid = get_uuid(panel.objmodel.get_groups()[0])
        for uuid in (get_uuid(sig3), group_uuid):
            painter, item_rect = paint_item(view, uuid)
            assert abs(painter.rects[0].center().y() - item_rect.center().y()) <= 1
        # Removing an object renumbers the following ones
        view.select_objects([sig1])
        panel.remove_object(force=True)
        assert shown_numbers(view) == ["G1", "1", "G2", "2"]
        assert painted_number(view, get_uuid(sig3)) == ["2"]
        # Moving an object renumbers the objects too
        view.select_objects([sig3])
        view.move_up()
        assert panel.objmodel.get_object_ids() == [get_uuid(sig2), get_uuid(sig3)]
        assert shown_numbers(view) == ["G1", "1", "2", "G2"]
        assert win.get_object(2) is sig3


def test_title_references_after_numbers() -> None:
    """Numbers are drawn before the icons: titles, and their clickable references,
    are shifted by the space of the numbers."""
    with datalab_test_app_context(console=False) as win:
        panel = win.signalpanel
        view = panel.objview
        (sig1,) = add_signals(panel, "Signal 1")
        (result,) = add_signals(panel, f"derivative({get_title_reference(sig1)})")
        space = view.title_delegate.number_space()
        assert space > 0
        with_numbers = reference_positions(view, get_uuid(result))
        view.set_numbers_visible(False)
        assert view.title_delegate.number_space() == 0
        assert painted_number(view, get_uuid(result)) == []
        without_numbers = reference_positions(view, get_uuid(result))
        assert without_numbers
        assert with_numbers == [x + space for x in without_numbers]


def test_numbers_setting() -> None:
    """The setting hides the numbers, in the panels and in object dialogs."""
    with Conf.show_object_numbers.context(False):
        with datalab_test_app_context(console=False) as win:
            view = win.signalpanel.objview
            assert not view.are_numbers_visible()
            assert view.title_delegate.number_space() == 0
            assert not SimpleObjectTree(None, view.objmodel).are_numbers_visible()
            add_signals(win.signalpanel, "Signal 1")

            def enable_numbers(*_args) -> list[str]:
                Conf.show_object_numbers.set(True)
                return ["show_object_numbers"]

            with patch("datalab.gui.main.edit_settings", side_effect=enable_numbers):
                win.show_settings()
            assert view.are_numbers_visible()
            assert win.imagepanel.objview.are_numbers_visible()
            assert view.title_delegate.number_space() > 0


def row_height(view: SimpleObjectTree, uuid: str) -> int:
    """Return the height of the row of the item of an object or group"""
    return view.visualRect(index_of(view, uuid)).height()


def test_references_after_titles_keep_one_line_per_item() -> None:
    """The ``#UUID8`` reference of each item is shown below its title by default
    (two lines per item); shown after the title, items take one line, as if the
    reference was hidden. The tooltip always gives the reference."""
    with datalab_test_app_context(console=False) as win:
        panel = win.signalpanel
        view = panel.objview
        group = panel.add_group("Group", select=True)
        (sig,) = add_signals(panel, "Signal 1")
        uuids = (get_uuid(group), get_uuid(sig))
        assert view.get_reference_position() == "below"
        two_lines = [row_height(view, uuid) for uuid in uuids]
        view.set_reference_position("after")
        one_line = [row_height(view, uuid) for uuid in uuids]
        line_spacing = view.fontMetrics().lineSpacing()
        assert all(
            two >= one + line_spacing // 2 for one, two in zip(one_line, two_lines)
        )
        view.set_reference_position("hidden")
        assert [row_height(view, uuid) for uuid in uuids] == one_line
        for obj in (sig, group):
            tooltip = view.get_item_from_id(get_uuid(obj)).toolTip(0)
            assert f"#{get_title_reference(obj)}" in tooltip
        with pytest.raises(ValueError):
            view.set_reference_position("left")


def test_reference_position_setting() -> None:
    """The setting applies to the panels, live, and to object dialogs."""
    with Conf.object_reference_position.context("after"):
        with datalab_test_app_context(console=False) as win:
            view = win.signalpanel.objview
            (sig,) = add_signals(win.signalpanel, "Signal 1")
            assert view.get_reference_position() == "after"
            one_line = row_height(view, get_uuid(sig))
            tree = SimpleObjectTree(None, view.objmodel)
            assert tree.get_reference_position() == "after"

            def show_below(*_args) -> list[str]:
                Conf.object_reference_position.set("below")
                return ["object_reference_position"]

            with patch("datalab.gui.main.edit_settings", side_effect=show_below):
                win.show_settings()
            for panel in (win.signalpanel, win.imagepanel):
                assert panel.objview.get_reference_position() == "below"
            assert row_height(view, get_uuid(sig)) > one_line


def test_console_lists_numbers_and_references() -> None:
    """``dl`` lists the number, reference and title of the objects of the current
    panel, in the order of their numbers."""
    with datalab_test_app_context(console=False) as win:
        signals = add_signals(win.signalpanel, "Signal 1", "Signal 2")
        win.signalpanel.add_group("Group 2", select=True)
        signals += add_signals(win.signalpanel, "Signal 3")
        lines = repr(win).splitlines()[1:]
        assert lines == [
            f"  {number}  #{get_short_uuid(sig)}  {sig.title}"
            for number, sig in enumerate(signals, start=1)
        ]


def test_get_object_from_reference() -> None:
    """``dl["#1a2b3c4d"]`` (``#`` is optional) returns the object shown with this
    reference, from any panel unless one is given; a reference shared by several
    objects is refused."""
    with datalab_test_app_context(console=False) as win:
        _sig1, sig2 = add_signals(win.signalpanel, "Signal 1", "Signal 2")
        image = create_image("Image", np.zeros((8, 8)))
        win.imagepanel.add_object(image)
        win.set_current_panel("signal")
        assert win[f"#{get_short_uuid(sig2)}"] is sig2
        assert win[get_short_uuid(sig2)] is sig2
        image_reference = f"#{get_short_uuid(image)}"
        assert win[image_reference] is image
        assert win.get_object(image_reference, panel="image") is image
        with pytest.raises(KeyError):
            win.get_object(image_reference, panel="signal")
        # Objects whose UUIDs only differ after their 8-character reference
        x = np.linspace(0.0, 1.0, 20)
        for index in (1, 2):
            twin = create_signal(f"Twin {index}", x, x)
            twin.set_metadata_option(
                "uuid", f"deadbeef-0000-4000-8000-00000000000{index}"
            )
            win.signalpanel.add_object(twin)
        with pytest.raises(ValueError, match="ambiguous"):
            win.get_object("#deadbeef")

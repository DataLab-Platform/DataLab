# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""Signal ROI application test"""

# pylint: disable=invalid-name  # Allows short reference names like x, y, ...
# guitest: show

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import sigima.params as sigima_param
from guidata import qthelpers
from qtpy import QtCore as QC
from sigima.objects import SignalROI, create_signal, create_signal_roi
from sigima.tests.data import create_paracetamol_signal

from datalab.config import Conf
from datalab.env import execenv
from datalab.gui.panel import base as panelbase
from datalab.tests import datalab_test_app_context, helpers

if TYPE_CHECKING:
    from datalab.gui.panel.signal import SignalPanel

SIZE = 200

# Signal ROIs:
SROI1 = [26, 41]
SROI2 = [125, 146]


def __run_signal_computations(panel: SignalPanel):
    """Test all signal features related to ROI"""
    panel.processor.run_feature("fwhm", sigima_param.FWHMParam())
    panel.processor.run_feature("fw1e2")
    panel.processor.run_feature("histogram", sigima_param.HistogramParam())
    roi = SignalROI()
    panel.processor.compute_roi_extraction(roi)


def test_signal_roi_app(screenshots: bool = False) -> None:
    """Run Signal ROI application test scenario

    Args:
        screenshots: If True, take screenshots during the test.
    """
    with datalab_test_app_context(console=False) as win:
        execenv.print("Signal ROI application test:")
        panel = win.signalpanel
        sig1 = create_paracetamol_signal(SIZE)
        panel.add_object(sig1)
        __run_signal_computations(panel)
        sig2 = create_paracetamol_signal(SIZE)
        sig2.roi = create_signal_roi([SROI1, SROI2], indices=True)
        for singleobj in (False, True):
            with Conf.extract_roi_singleobj.context(singleobj):
                sig2_i = sig2.copy()
                panel.add_object(sig2_i)
                helpers.print_obj_data_dimensions(sig2_i, indent=1)
                panel.processor.edit_roi_graphically()
                if screenshots:
                    win.statusBar().hide()
                    win.take_screenshot("s_roi_signal")
                __run_signal_computations(panel)


def _accept_dialog(dialog):
    dialog.accept()
    return dialog.result()


def test_signal_roi_numerical_edits_preserve_unedited_samples(monkeypatch) -> None:
    """Accepting rounded fields must not change the stored bounds or selection."""
    x = np.arange(11.0) + 0.04
    with datalab_test_app_context(exec_loop=False, console=False) as win:
        signal = create_signal("offset grid", x, x)
        roi = create_signal_roi([2, 6], indices=True)
        roi.add_roi(create_signal_roi([x[6], x[9]], title="physical"))
        signal.roi = roi
        win.signalpanel.add_object(signal)
        edit = win.signalpanel.processor.edit_roi_numerically

        monkeypatch.setattr(qthelpers, "exec_dialog", _accept_dialog)
        edit()
        assert signal.roi == roi
        np.testing.assert_array_equal(signal.get_data(0)[0], x[2:6])
        np.testing.assert_array_equal(signal.get_data(1)[0], x[6:10])

        def change_one_bound(dialog):
            fields = {
                field.item.item.get_name(): field.edit
                for field in dialog.edit_layout[1].get_terminal_widgets()
            }
            assert (float(fields["xmin"].text()), float(fields["xmax"].text())) == (
                6.0,
                9.0,
            )
            fields["xmin"].setText("7.5")
            return _accept_dialog(dialog)

        monkeypatch.setattr(qthelpers, "exec_dialog", change_one_bound)
        edit()
        assert signal.roi[0] == roi[0]
        assert signal.roi[1].coords.tolist() == [7.5, x[9]]
        np.testing.assert_array_equal(signal.get_data(1)[0], x[8:10])


@pytest.mark.parametrize("stop", [6, 3], ids=["segment", "single-sample"])
def test_signal_roi_graphical_edit_keeps_moved_index_segment(monkeypatch, stop) -> None:
    """Drag the center line on a descending grid and accept the real ROI editor."""
    x = -(np.arange(11.0) + 0.04)

    def move_and_accept(editor):
        (item,) = editor.get_roi_items()
        x0, x1, y = item.shape.get_handles_pos()
        if stop == 3:
            _, edge_handle, _, _ = item.hit_test(QC.QPointF(x0, y))
            assert edge_handle in (0, 1)
        click = QC.QPointF((x0 + x1) / 2, editor.get_plot().canvas().rect().top())
        _, handle, _, _ = item.hit_test(click)
        assert handle == 2  # Center line, not an endpoint.
        center = sum(item.get_range()) / 2
        for position in np.linspace(center, center - 0.75, 76)[1:]:
            item.move_point_to(handle, (position, 0))
        assert editor.modified
        return _accept_dialog(editor)

    with datalab_test_app_context(exec_loop=False, console=False) as win:
        panel = win.signalpanel
        signal = create_signal("descending grid", x, x)
        signal.roi = create_signal_roi([2, stop], indices=True)
        panel.add_object(signal)
        monkeypatch.setattr(panelbase, "exec_dialog", move_and_accept)
        monkeypatch.setattr(qthelpers, "exec_dialog", _accept_dialog)
        with execenv.context(unattended=False):
            panel.processor.edit_roi_graphically()
        assert signal.roi[0].indices
        assert signal.roi[0].coords.tolist() == [3, stop + 1]
        np.testing.assert_array_equal(signal.get_data(0)[0], x[3 : stop + 1])


@pytest.mark.skip(reason="This test is only for manual testing")
def test_signal_roi_basic_app():
    """Run Signal ROI basic application test scenario"""
    with datalab_test_app_context(console=False) as win:
        panel = win.signalpanel
        sig1 = create_paracetamol_signal(SIZE)
        panel.add_object(sig1)
        panel.processor.edit_roi_graphically()


if __name__ == "__main__":
    test_signal_roi_basic_app()
    test_signal_roi_app(screenshots=False)

# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
Unit tests for applying properties to several selected objects:

- Data containing NaN or infinite values is not seen as modified: applying another
  property (e.g. the LUT range) keeps the data of each object
- Data and metadata changes apply only to the current object (the object shown in
  the Properties panel), not to the other selected objects
- Clicking on "Apply" applies the properties once
"""

# guitest: show

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from sigima.objects import ImageObj, create_image, create_signal

from datalab.env import execenv
from datalab.gui.panel.base import BaseDataPanel
from datalab.objectmodel import get_uuid
from datalab.tests import datalab_test_app_context


def _add_images_with_non_finite_values(panel: BaseDataPanel) -> list[ImageObj]:
    """Add two different images containing NaN and infinite values, and select both
    (the second image being the current object)

    Args:
        panel: Image panel

    Returns:
        Images added to the panel
    """
    images = []
    for index in range(2):
        data = np.linspace(0.0, 1.0 + index, 400).reshape(20, 20)
        data[0, :3] = np.nan, np.inf, -np.inf
        images.append(create_image(f"Image {index + 1}", data))
        panel.add_object(images[-1])
    panel.objview.select_objects(images)
    assert panel.objview.get_current_object() is images[-1]
    return images


def _apply_properties(panel: BaseDataPanel, **values: Any) -> None:
    """Edit properties in the Properties panel, then click on "Apply"

    Args:
        panel: Signal or image panel
        values: New values of the properties
    """
    properties = panel.objprop.properties
    for name, value in values.items():
        setattr(properties.dataset, name, value)
    properties.get()  # Show the new values in the Properties panel
    properties.set()  # Action of the "Apply" button


def test_apply_lut_range_to_images_with_non_finite_values() -> None:
    """Applying a LUT range to images with NaN and infinite values keeps their data"""
    with datalab_test_app_context(console=False) as win:
        panel = win.imagepanel
        images = _add_images_with_non_finite_values(panel)
        original_data = [image.data.copy() for image in images]
        modified = []
        panel.SIG_OBJECT_MODIFIED.connect(lambda: modified.append(True))
        _apply_properties(panel, zscalemin=0.2, zscalemax=0.8)
        for image, data in zip(images, original_data):
            np.testing.assert_array_equal(image.data, data)
            assert (image.zscalemin, image.zscalemax) == (0.2, 0.8)
        assert images[0].data is not images[1].data
        assert len(modified) == 1


def test_apply_axis_title_to_signals_with_nan() -> None:
    """Applying an axis title to signals with NaN values keeps their data"""
    with datalab_test_app_context(console=False) as win:
        panel = win.signalpanel
        signals = []
        for index in range(2):
            x = np.linspace(0.0, 10.0, 100)
            y = np.sin(x) + index
            y[10] = np.nan
            signals.append(create_signal(f"Signal {index + 1}", x, y))
            panel.add_object(signals[-1])
        original_xydata = [signal.xydata.copy() for signal in signals]
        panel.objview.select_objects(signals)
        _apply_properties(panel, xlabel="Wavelength", xunit="nm")
        for signal, xydata in zip(signals, original_xydata):
            np.testing.assert_array_equal(signal.xydata, xydata)
            assert (signal.xlabel, signal.xunit) == ("Wavelength", "nm")


@pytest.mark.parametrize("in_place", [False, True], ids=["new_array", "in_place"])
def test_edit_data_of_current_image(in_place: bool) -> None:
    """Editing data with several images selected modifies the current image only"""
    with datalab_test_app_context(console=False) as win:
        panel = win.imagepanel
        other, current = _add_images_with_non_finite_values(panel)
        other_data = other.data.copy()
        dataset = panel.objprop.properties.dataset
        if in_place:
            # The array editor of the Properties panel modifies the data in place
            dataset.data[5, 5] = 42.0
            _apply_properties(panel)
        else:
            data = dataset.data.copy()
            data[5, 5] = 42.0
            _apply_properties(panel, data=data)
        assert current.data[5, 5] == 42.0
        np.testing.assert_array_equal(other.data, other_data)
        assert other.data is not current.data


def test_edit_metadata_of_current_object() -> None:
    """Editing metadata with several objects selected modifies the current one only"""
    with datalab_test_app_context(console=False) as win:
        panel = win.imagepanel
        images = _add_images_with_non_finite_values(panel)
        other, current = images
        uuids = [get_uuid(image) for image in images]
        # The metadata editor of the Properties panel returns a modified copy
        metadata = dict(panel.objprop.properties.dataset.metadata)
        metadata["comment"] = "edited"
        _apply_properties(panel, metadata=metadata)
        assert current.metadata["comment"] == "edited"
        assert "comment" not in other.metadata
        assert [get_uuid(image) for image in images] == uuids
        for image in images:
            assert image.metadata["__number"] == panel.objmodel.get_number(image)


if __name__ == "__main__":
    execenv.unattended = True  # Auto-close dialogs and event loops (standalone run)
    test_apply_lut_range_to_images_with_non_finite_values()
    test_apply_axis_title_to_signals_with_nan()
    test_edit_data_of_current_image(in_place=False)
    test_edit_data_of_current_image(in_place=True)
    test_edit_metadata_of_current_object()

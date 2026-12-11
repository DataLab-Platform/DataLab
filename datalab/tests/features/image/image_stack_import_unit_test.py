# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""Image stack import unit tests: image selection dialog and import parameters."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import tifffile
from sigima.io import (
    ImageStackImportParam,
    RawImageImportParam,
    get_image_stack_info,
    read_images,
)

from datalab.gui.panel import image as panel_image
from datalab.gui.panel.image import (
    STACK_INVALID_SELECTION,
    ImagePanel,
    create_stack_import_gui_param,
    format_memory_size,
    get_stack_import_param,
    get_stack_selection_summary,
    inspect_image_stacks,
)

try:
    import nibabel as nib
except ImportError:
    nib = None

requires_nibabel = pytest.mark.skipif(nib is None, reason="NiBabel is not installed")


def save_nifti(filename, shape: tuple[int, ...], dtype=np.int16) -> str:
    """Save a NIfTI file whose voxels are their linear index."""
    data = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(filename))
    return str(filename)


def save_tiff(filename, pages: int) -> str:
    """Save a grayscale TIFF file of ``pages`` pages of 3 × 2 pixels."""
    data = np.arange(pages * 6, dtype=np.uint16).reshape(pages, 2, 3)
    tifffile.imwrite(
        str(filename), data if pages > 1 else data[0], photometric="minisblack"
    )
    return str(filename)


def make_panel(**methods) -> SimpleNamespace:
    """Return a panel stub on which ``ImagePanel`` methods may be called."""
    panel = SimpleNamespace(parentWidget=lambda: None, **methods)
    panel._inspect_image_stacks = inspect_image_stacks
    panel.edit_stack_import_parameters = lambda files: (
        ImagePanel.edit_stack_import_parameters(panel, files)
    )
    return panel


@pytest.mark.parametrize(
    "nbytes, expected",
    [
        (512, "512 B"),
        (1536, "1.5 KiB"),
        (3 * 1024**2, "3.0 MiB"),
        (2**40, "1024.0 GiB"),
    ],
)
def test_format_memory_size(nbytes: int, expected: str) -> None:
    """Memory sizes are shown with binary units."""
    assert format_memory_size(nbytes) == expected


def test_only_multi_image_files_are_inspected(tmp_path) -> None:
    """Single images, other formats and unreadable files are left out."""
    stack = save_tiff(tmp_path / "stack.tif", 4)
    single = save_tiff(tmp_path / "single.tif", 1)
    broken = tmp_path / "broken.tif"
    broken.write_bytes(b"not a TIFF file")
    files = [stack, single, str(broken), str(tmp_path / "a.raw")]
    infos = inspect_image_stacks(files)
    assert list(infos) == [stack]
    assert infos[stack].slice_count == 4


@requires_nibabel
def test_nifti_selection_dialog(tmp_path) -> None:
    """The dialog of a NIfTI volume preselects its central slice."""
    info = get_image_stack_info(save_nifti(tmp_path / "vol.nii.gz", (4, 3, 5)))
    param = create_stack_import_gui_param(info)

    assert (param.first_slice, param.last_slice) == (2, 2)
    assert "vol.nii.gz" in param.get_title()
    assert "NIfTI-1 file of 5 slices (0 to 4) of 4 × 3 pixels" in param.get_comment()
    assert param.selection == get_stack_selection_summary(info, 2, 2)
    assert "1 image(s) selected (about 24 B in memory)" in param.selection

    selection_item = next(
        item for item in param.get_items() if item.get_name() == "selection"
    )
    invalid = get_stack_selection_summary(info, 3, 1)
    assert invalid.startswith(STACK_INVALID_SELECTION)
    assert not selection_item.check_value(invalid)
    assert selection_item.check_value(get_stack_selection_summary(info, 0, 4))
    assert get_stack_selection_summary(info, 0, 5).startswith(STACK_INVALID_SELECTION)

    param.first_slice, param.last_slice = 1, 3
    result = get_stack_import_param(param)
    assert isinstance(result, ImageStackImportParam)
    assert (result.first_slice, result.last_slice) == (1, 3)


def test_tiff_selection_dialog(tmp_path) -> None:
    """The dialog of a TIFF stack preselects all its pages."""
    info = get_image_stack_info(save_tiff(tmp_path / "stack.tif", 4))
    param = create_stack_import_gui_param(info)
    assert (param.first_slice, param.last_slice) == (0, 3)
    assert "TIFF file of 4 pages (0 to 3) of 3 × 2 pixels" in param.get_comment()
    assert "4 image(s) selected (about 48 B in memory)" in param.selection
    assert "decoded in full" not in param.get_comment()
    fallback = create_stack_import_gui_param(replace(info, partial_read=False))
    assert "decoded in full (about 48 B of image data)" in fallback.get_comment()


def test_stack_dialogs_are_shown_once_per_stack(tmp_path) -> None:
    """Each stack has its own dialog; single images and cancelled stacks have none."""
    single = save_tiff(tmp_path / "a.tif", 1)
    stack1 = save_tiff(tmp_path / "b.tif", 5)
    stack2 = save_tiff(tmp_path / "c.tiff", 6)
    other = str(tmp_path / "d.png")
    shown: list[str] = []

    def create_param(info):
        param = create_stack_import_gui_param(info)
        shown.append(info.filename)

        def edit(parent=None):
            del parent
            param.first_slice, param.last_slice = 0, 1
            return info.filename == stack1  # The second dialog is cancelled

        param.edit = edit
        return param

    panel = make_panel()
    with (
        patch.object(panel_image, "execenv", SimpleNamespace(unattended=False)),
        patch.object(panel_image, "create_stack_import_gui_param", create_param),
    ):
        pairs = ImagePanel.edit_import_parameters(
            panel, [single, stack1, stack2, other]
        )

    assert shown == [stack1, stack2]
    assert [fname for fname, _param in pairs] == [single, stack1, other]
    assert pairs[0][1] is None and pairs[2][1] is None
    assert (pairs[1][1].first_slice, pairs[1][1].last_slice) == (0, 1)


def test_unattended_stacks_get_no_parameters(tmp_path) -> None:
    """Without a dialog, stacks get no parameters: all their images are read."""
    stack = save_tiff(tmp_path / "stack.tif", 5)
    panel = make_panel()
    with (
        patch.object(panel_image, "execenv", SimpleNamespace(unattended=True)),
        patch.object(panel_image, "create_stack_import_gui_param") as create_param,
    ):
        assert ImagePanel.edit_import_parameters(panel, [stack]) == [(stack, None)]
    create_param.assert_not_called()


def test_common_parameters_apply_to_their_kind(tmp_path) -> None:
    """Common parameters apply to the files of their kind only."""
    single = save_tiff(tmp_path / "a.tif", 1)
    stack = save_tiff(tmp_path / "b.tif", 5)
    broken = tmp_path / "c.tif"
    broken.write_bytes(b"not a TIFF file")
    raw = str(tmp_path / "d.raw")
    files = [single, stack, str(broken), raw]
    panel = make_panel()

    stack_param = ImageStackImportParam.create(first_slice=1, last_slice=2)
    pairs = dict(ImagePanel.edit_import_parameters(panel, files, stack_param))
    assert pairs[single] is None and pairs[raw] is None
    assert pairs[str(broken)] is None  # Reading the file reports the error
    assert pairs[stack].last_slice == 2 and pairs[stack] is not stack_param

    raw_param = RawImageImportParam.create(width=3, height=2)
    pairs = dict(ImagePanel.edit_import_parameters(panel, files, raw_param))
    assert pairs[raw].width == 3
    assert pairs[single] is None and pairs[stack] is None

    with pytest.raises(TypeError, match="ImageStackImportParam"):
        ImagePanel.edit_import_parameters(panel, files, object())


def test_multi_image_files_are_grouped_by_default(tmp_path) -> None:
    """Only the images of multi-image files get a group of their own by default."""
    stack = save_tiff(tmp_path / "a.tif", 3)
    single = save_tiff(tmp_path / "b.tif", 1)
    images = read_images(stack)
    assert ImagePanel.groups_file_objects(None, stack, images)
    assert not ImagePanel.groups_file_objects(None, single, read_images(single))
    # A serialized image may retain its original stack metadata.
    assert not ImagePanel.groups_file_objects(None, str(tmp_path / "c.h5ima"), images)

# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
.. Image panel (see parent package :mod:`datalab.gui.panel`)
"""

# pylint: disable=invalid-name  # Allows short reference names like x, y, ...

from __future__ import annotations

import copy
import functools
import logging
import os.path as osp
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Literal, Type
from weakref import ReferenceType, ref

import guidata.dataset as gds
import numpy as np
from guidata.configtools import get_icon
from guidata.dataset import update_dataset
from guidata.qthelpers import create_action, exec_dialog
from plotpy.interfaces import IVoiImageItemType
from plotpy.plot import BasePlot, BasePlotOptions
from plotpy.tools import (
    AnnotatedCircleTool,
    AnnotatedEllipseTool,
    AnnotatedPointTool,
    AnnotatedRectangleTool,
    AnnotatedSegmentTool,
    LabelTool,
)
from qtpy import QtWidgets as QW
from sigima.io import (
    ImageExportOptionSpec,
    ImageExportParam,
    ImageStackImportParam,
    ImageStackInfo,
    RawImageImportParam,
    get_image_export_capabilities,
    get_image_stack_info,
    get_supported_export_dtypes,
    prepare_image_export_preview,
    prepare_image_for_export,
    validate_image_export_configuration,
    write_image,
)
from sigima.io.base import IOAction
from sigima.io.image import ImageIORegistry
from sigima.io.image.base import STACK_METADATA_KEY, ImageStackFormatBase
from sigima.objects import ImageDatatypes, ImageObj, ImageROI, NewImageParam
from sigima.params import BrightnessContrastParam
from sigima.worker import CallbackWorkerProtocol

from datalab.adapters_plotpy import create_adapter_from_object
from datalab.config import Conf, _
from datalab.env import execenv
from datalab.gui import roieditor
from datalab.gui.actionhandler import ImageActionHandler
from datalab.gui.newobject import create_image_gui
from datalab.gui.panel.base import BaseDataPanel
from datalab.gui.plothandler import ImagePlotHandler
from datalab.gui.processor.image import ImageProcessor
from datalab.gui.processor.preview import PreviewController
from datalab.objectmodel import get_uuid
from datalab.utils.qthelpers import CallbackWorker, qt_long_callback
from datalab.widgets.processingpreview import ProcessingPreviewDialog

if TYPE_CHECKING:
    from plotpy.plot import BasePlot

    from datalab.gui.docks import DockablePlotWidget


IMAGE_EXPORT_OPTION_LABELS = {
    "compress_level": _("Compression level"),
    "compression": _("Compression"),
    "compression_level": _("Compression level"),
    "do_compression": _("MAT compression"),
    "quality": _("Quality"),
    "subsampling": _("Subsampling"),
    "progressive": _("Progressive"),
    "optimize": _("Optimize"),
    "smooth": _("Smoothing"),
    "quality_mode": _("Quality mode"),
    "quality_layers": _("Quality layers"),
    "irreversible": _("Irreversible"),
    "progression": _("Progression order"),
    "num_resolutions": _("Number of resolutions"),
    "tile_size": _("Tile size"),
    "plt": _("PLT markers"),
    "predictor": _("Predictor"),
    "rows_per_strip": _("Rows per strip"),
    "resolution": _("Resolution"),
    "resolution_unit": _("Resolution unit"),
    "photometric": _("Photometric interpretation"),
    "delimiter": _("Delimiter"),
    "precision": _("Precision"),
}

IMAGE_EXPORT_CHOICE_LABELS = {
    "none": _("None"),
    "rates": _("Rates"),
    "lzw": "LZW",
    "deflate": _("Deflate"),
    "zstd": _("Zstandard"),
    "jpeg": "JPEG",
    "whitespace": _("Whitespace"),
    "tab": _("Tab"),
    "comma": _("Comma"),
    "semicolon": _("Semicolon"),
    "inch": _("Inch"),
    "centimeter": _("Centimeter"),
    "horizontal": _("Horizontal"),
    "floatingpoint": _("Floating-point"),
    "minisblack": _("Black is zero"),
    "miniswhite": _("White is zero"),
}


# Format options only taken into account for some values of another (choice) option:
# they are inactive (and ignored) otherwise. These rules mirror the constraints
# checked by :func:`sigima.io.validate_image_export_configuration`.
IMAGE_EXPORT_OPTION_DEPENDENCIES: dict[
    str, dict[str, tuple[str, Callable[[object], bool]]]
] = {
    "tif": {
        "compression_level": (
            "compression",
            lambda value: value in ("deflate", "zstd", "jpeg"),
        ),
        "predictor": ("compression", lambda value: value in ("deflate", "lzw", "zstd")),
    },
}

IMAGE_EXPORT_OPTION_HELP = {
    "tif": {
        "compression": _("JPEG compression requires 8-bit data (uint8)"),
        "compression_level": _(
            "Deflate: 0 to 9, Zstandard: 1 to 22, JPEG: 1 to 100.<br>"
            "Leave empty to use the default level."
        ),
        "predictor": _(
            "Horizontal: integer data only.<br>Floating-point: floating data only."
        ),
        "rows_per_strip": _("Cannot be combined with tile size"),
        "tile_size": _(
            "Height and width, multiples of 16.<br>"
            "Cannot be combined with rows per strip."
        ),
    },
    "jp2": {
        "num_resolutions": _(
            "Leave empty to use the default value.<br>"
            "The maximum depends on the image (or tile) size."
        ),
    },
}

# Options whose valid range depends on another option: no automatic slider
IMAGE_EXPORT_OPTIONS_WITHOUT_SLIDER = {("tif", "compression_level")}


def get_image_export_dtype_choices(
    param: ImageExportGUIParam, _item: gds.ChoiceItem, _value: str
) -> list[tuple[str, str, None]]:
    """Return target dtype choices supported by the selected image format."""
    return [
        (dtype, _("Automatic") if dtype == "auto" else dtype, None)
        for dtype in param.supported_dtypes
    ]


class ImageExportGUIParam(ImageExportParam, title=_("Image export")):
    """Image export parameters restricted to the selected file format."""

    supported_dtypes: tuple[str, ...] = ("auto",)
    format_extension = ""
    format_option_specs: tuple[ImageExportOptionSpec, ...] = ()
    target_dtype = gds.ChoiceItem(
        _("Target data type"), get_image_export_dtype_choices, default="auto"
    )
    gamma = gds.FloatItem(
        _("Gamma"), default=None, min=0.01, check=False, allow_none=True
    ).set_prop(
        "display",
        active=gds.FuncProp(
            ImageExportParam.normalization_prop, lambda value: value != "none"
        ),
    )
    invert = gds.BoolItem(_("Invert"), default=False).set_prop(
        "display",
        active=gds.FuncProp(
            ImageExportParam.normalization_prop, lambda value: value != "none"
        ),
    )

    def is_item_active(self, name: str) -> bool:
        """Return True if the item named ``name`` is taken into account."""
        item = next(item for item in self.get_items() if item.get_name() == name)
        return bool(item.get_prop_value("display", self, "active", True))

    def get_format_options(self) -> dict[str, object]:
        """Return writer options exposed by this format parameter class.

        Inactive options are replaced by their default value, as they are not
        taken into account for the current values of the other options.
        """
        options = {}
        for spec in self.format_option_specs:
            if not self.is_item_active(spec.key):
                options[spec.key] = spec.default
                continue
            value = getattr(self, spec.key)
            if spec.value_kind in ("int_pair", "float_pair", "float_list"):
                value = serialize_image_export_sequence(value, spec)
            options[spec.key] = value
        return options

    def to_export_param(self) -> ImageExportParam:
        """Return backend export parameters from the current GUI values.

        Inactive parameters (e.g. gamma without normalization) are reset to their
        default value, as they are not taken into account.

        Returns:
            Backend image export parameters

        Raises:
            ValueError: If a format option value is invalid
        """
        param = ImageExportParam()
        update_dataset(param, self)
        for item in param.get_items():
            name = item.get_name()
            if not self.is_item_active(name):
                setattr(param, name, item.get_default())
        param.format_options = self.get_format_options()
        return param


def get_image_export_choice_label(value: object) -> str:
    """Return a translated human-readable label for an option choice."""
    return IMAGE_EXPORT_CHOICE_LABELS.get(value, str(value))


def serialize_image_export_sequence(
    value: object, spec: ImageExportOptionSpec
) -> tuple[int, int] | tuple[float, float] | list[float] | None:
    """Serialize a pair or list option from its editable GUI representation."""
    if value is None or (isinstance(value, str) and not value.strip()):
        if spec.allow_none:
            return None
        label = IMAGE_EXPORT_OPTION_LABELS[spec.key]
        raise ValueError(_("%s may not be empty") % label)
    if isinstance(value, str):
        values = [part.strip() for part in value.split(",")]
    else:
        values = list(value)
    if spec.value_kind in ("int_pair", "float_pair") and len(values) != 2:
        label = IMAGE_EXPORT_OPTION_LABELS[spec.key]
        raise ValueError(_("%s must contain 2 values") % label)
    try:
        if spec.value_kind == "int_pair":
            return tuple(int(item) for item in values)
        converted = [float(item) for item in values]
    except (TypeError, ValueError) as exc:
        label = IMAGE_EXPORT_OPTION_LABELS[spec.key]
        raise ValueError(_("%s contains invalid numbers") % label) from exc
    if spec.value_kind == "float_pair":
        return tuple(converted)
    return converted


def create_image_export_option_item(
    spec: ImageExportOptionSpec, extension: str = ""
) -> gds.DataItem:
    """Create a guidata item for an image export capability option.

    Args:
        spec: Option specification
        extension: Canonical format extension, used for format-specific help

    Returns:
        Data item editing the option
    """
    item = _create_image_export_option_item(spec)
    help_text = IMAGE_EXPORT_OPTION_HELP.get(extension, {}).get(spec.key)
    if help_text:
        item.set_help(help_text)
    if (extension, spec.key) in IMAGE_EXPORT_OPTIONS_WITHOUT_SLIDER:
        item.set_prop("display", auto_slider=False)
    return item


def _create_image_export_option_item(spec: ImageExportOptionSpec) -> gds.DataItem:
    """Create the guidata item matching an option value kind."""
    label = IMAGE_EXPORT_OPTION_LABELS[spec.key]
    if spec.value_kind == "bool":
        return gds.BoolItem(label, default=spec.default, allow_none=spec.allow_none)
    if spec.value_kind == "int":
        return gds.IntItem(
            label,
            default=spec.default,
            min=spec.minimum,
            max=spec.maximum,
            nonzero=spec.minimum == 0 and not spec.minimum_inclusive,
            allow_none=spec.allow_none,
        )
    if spec.value_kind == "float":
        return gds.FloatItem(
            label,
            default=spec.default,
            min=spec.minimum,
            max=spec.maximum,
            nonzero=spec.minimum == 0 and not spec.minimum_inclusive,
            allow_none=spec.allow_none,
        )
    if spec.value_kind == "choice":
        choices = [
            (choice, get_image_export_choice_label(choice)) for choice in spec.choices
        ]
        return gds.ChoiceItem(
            label, choices, default=spec.default, allow_none=spec.allow_none
        )
    if spec.value_kind in ("int_pair", "float_pair", "float_list"):
        default = (
            ""
            if spec.default is None
            else ", ".join(str(value) for value in spec.default)
        )
        return gds.StringItem(label, default=default)
    if spec.value_kind == "string":
        return gds.StringItem(label, default=spec.default, allow_none=spec.allow_none)
    raise AssertionError(f"Unknown image export option kind: {spec.value_kind!r}")


IMAGE_EXPORT_PARAM_CLASSES: dict[str, type[ImageExportGUIParam]] = {}


def get_image_export_param_class(filename: str) -> type[ImageExportGUIParam]:
    """Return the cached GUI parameter class for an export format."""
    capabilities = get_image_export_capabilities(filename)
    canonical_extension = capabilities.canonical_extension
    paramclass = IMAGE_EXPORT_PARAM_CLASSES.get(canonical_extension)
    if paramclass is None:
        class_name = "".join(
            character
            for character in capabilities.format_name.title()
            if character.isalnum()
        )
        class_attributes = {
            "__doc__": f"{capabilities.format_name} export parameters.",
            "format_option_specs": capabilities.option_specs,
        }
        items = {
            spec.key: create_image_export_option_item(spec, canonical_extension)
            for spec in capabilities.option_specs
        }
        dependencies = IMAGE_EXPORT_OPTION_DEPENDENCIES.get(canonical_extension, {})
        store_props: dict[str, gds.GetAttrProp] = {}
        for key, (controller, predicate) in dependencies.items():
            if controller not in store_props:
                store_props[controller] = gds.GetAttrProp(controller)
                items[controller].set_prop("display", store=store_props[controller])
            items[key].set_prop(
                "display", active=gds.FuncProp(store_props[controller], predicate)
            )
        class_attributes.update(items)
        paramclass = type(
            f"{class_name}ImageExportGUIParam",
            (ImageExportGUIParam,),
            class_attributes,
        )
        IMAGE_EXPORT_PARAM_CLASSES[canonical_extension] = paramclass
    return paramclass


def is_raw_image_file(filename: str) -> bool:
    """Return True if the file is a headerless RAW image requiring parameters.

    Args:
        filename: File name.

    Returns:
        True if the file has a ``.raw`` extension.
    """
    return osp.splitext(filename)[1].lower() == ".raw"


def inspect_image_stacks(
    filenames: list[str], worker: CallbackWorkerProtocol | None = None
) -> dict[str, ImageStackInfo] | None:
    """Describe the multi-image files, decoding pixels only where necessary.

    Args:
        filenames: File names.
        worker: Optional progress and cancellation callback.

    Returns:
        Description of each file holding several images. Files holding a single
        image, files of other formats and files whose description fails are left
        out: reading them reports any error, like any other unreadable file.
        None if inspection was cancelled.
    """
    infos: dict[str, ImageStackInfo] = {}
    for index, fname in enumerate(filenames, start=1):
        if worker is not None and worker.was_canceled():
            return None
        try:
            info = get_image_stack_info(fname)
        except NotImplementedError:
            pass  # Unrecognized files are handled by the normal load path.
        except (OSError, ValueError, ImportError, RuntimeError) as exc:
            logging.getLogger(__name__).debug("Cannot inspect %s: %s", fname, exc)
        else:
            if info is not None and info.is_stack:
                infos[fname] = info
        if worker is not None:
            if worker.was_canceled():
                return None
            worker.set_progress(index / len(filenames))
    return infos


def format_memory_size(nbytes: int) -> str:
    """Return a memory size with a binary unit, e.g. ``"1.5 MiB"``.

    Args:
        nbytes: Size in bytes.

    Returns:
        Formatted size.
    """
    size = float(nbytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024.0 or unit == "GiB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    raise AssertionError("unreachable")


#: Prefix of the selection summary of an invalid image selection
STACK_INVALID_SELECTION = "⚠"


def get_stack_selection_summary(info: ImageStackInfo, first: int, last: int) -> str:
    """Return the summary of an image selection shown by the stack import dialog.

    Args:
        info: Description of the multi-image file.
        first: First selected image index.
        last: Last selected image index (included).

    Returns:
        Number of selected images and indicative memory size, or a message
        starting with :data:`STACK_INVALID_SELECTION` if the selection is invalid.
    """
    last_index = info.slice_count - 1
    if not 0 <= first <= last <= last_index:
        return (
            STACK_INVALID_SELECTION
            + " "
            + (_("indices must satisfy 0 ≤ first ≤ last ≤ %d") % last_index)
        )
    count = last - first + 1
    return _("%d image(s) selected (about %s in memory)") % (
        count,
        format_memory_size(count * info.slice_nbytes),
    )


def create_stack_import_gui_param(info: ImageStackInfo) -> gds.DataSet:
    """Create the image selection dialog parameters of a multi-image file.

    The dialog describes the file, preselects the images suggested by its format
    (e.g. the central slice of a NIfTI volume, or all the pages of a TIFF stack)
    and updates the number of selected images and their memory size. Its OK button
    is disabled while the selection is invalid.

    Args:
        info: Description of the multi-image file.

    Returns:
        Dialog parameters, converted with :func:`get_stack_import_param`.
    """
    last_index = info.slice_count - 1
    first, last = info.default_selection

    def update_summary(instance: gds.DataSet, _item=None, _value=None) -> None:
        instance.selection = get_stack_selection_summary(
            info, instance.first_slice, instance.last_slice
        )

    attributes = {
        "first_slice": gds.IntItem(
            _("First image"), default=first, min=0, max=last_index
        ).set_prop("display", callback=update_summary),
        "last_slice": gds.IntItem(
            _("Last image"), default=last, min=0, max=last_index
        ).set_prop("display", callback=update_summary),
        "selection": gds.TextItem(
            _("Selection"),
            default=get_stack_selection_summary(info, first, last),
            regexp=f"^(?!{STACK_INVALID_SELECTION})",
        ).set_prop("display", readonly=True),
    }
    paramclass = type("ImageStackImportGUIParam", (gds.DataSet,), attributes)
    param = paramclass(
        title=f"{_('Image stack import')} - {osp.basename(info.filename)}"
    )
    comment = _("%s file of %d %s (0 to %d) of %d × %d pixels, data type %s.") % (
        info.format_name,
        info.slice_count,
        info.axis_label,
        last_index,
        info.width,
        info.height,
        info.data_dtype,
    )
    if info.spatial_unit:
        comment += " " + _("Spatial unit: %s.") % info.spatial_unit
    if info.details:
        comment += " " + info.details
    if not info.partial_read:
        comment += "<br>" + _(
            "This file is decoded in full (about %s of image data) before "
            "keeping only the selected images."
        ) % format_memory_size(info.slice_count * info.slice_nbytes)
    comment += (
        "<br>"
        + _(
            "Select the images to import, in the order of the file. Each image is "
            "imported with the data type %s: the memory size is indicative, "
            "processing may need more."
        )
        % info.image_dtype
    )
    param.set_comment(comment)
    return param


def get_stack_import_param(param: gds.DataSet) -> ImageStackImportParam:
    """Return the import parameters of an image selection dialog.

    Args:
        param: Parameters created by :func:`create_stack_import_gui_param`.

    Returns:
        Image stack import parameters, as recorded by the history.
    """
    return ImageStackImportParam.create(
        first_slice=param.first_slice, last_slice=param.last_slice
    )


def create_image_export_gui_param(obj: ImageObj, filename: str) -> ImageExportGUIParam:
    """Create format-aware image export parameters with practical defaults.

    Args:
        obj: Source image
        filename: Destination file name

    Returns:
        Image export GUI parameters
    """
    capabilities = get_image_export_capabilities(filename)
    paramclass = get_image_export_param_class(filename)
    param = paramclass()
    param.format_extension = capabilities.canonical_extension
    param.supported_dtypes = get_supported_export_dtypes(filename)
    source_dtype = np.dtype(obj.data.dtype)
    concrete_dtypes = param.supported_dtypes[1:]
    source_is_supported = source_dtype.name in concrete_dtypes
    forces_integer_conversion = concrete_dtypes and all(
        np.issubdtype(np.dtype(dtype), np.integer) for dtype in concrete_dtypes
    )
    if (
        not capabilities.raw_preserving
        and not source_is_supported
        and forces_integer_conversion
    ):
        param.normalization = "minmax"
        param.behavior = "rescale"
        param.target_dtype = "auto"
    return param


def compute_image_export_preview(
    source: ImageObj, param: ImageExportParam, filename: str
) -> ImageObj:
    """Return the image as it will be read back from the exported file.

    This function runs in the preview process, so its arguments must be picklable.

    Args:
        source: Image to export
        param: Image export parameters
        filename: Destination file name

    Returns:
        Copy of the source image holding the exported data, displayed in gray levels
    """
    result = source.copy()
    result.data = prepare_image_export_preview(source.data, filename, param)
    # The source display bounds do not apply to rescaled or converted data
    result.zscalemin = result.zscalemax = None
    result.set_metadata_option("colormap", "gray")
    result.set_metadata_option("invert_colormap", False)
    return result


def format_image_export_error(message: str) -> str:
    """Return only the error message of an expected export validation error.

    Validation errors raised by Sigima (``ValueError``/``TypeError``) explain the
    invalid configuration: the traceback is only kept for unexpected errors.

    Args:
        message: Error message or formatted traceback

    Returns:
        Message to display
    """
    lines = [line for line in message.strip().splitlines() if line.strip()]
    if lines:
        for prefix in ("ValueError: ", "TypeError: "):
            if lines[-1].startswith(prefix):
                return lines[-1][len(prefix) :]
    return message


class ImageExportDialog(ProcessingPreviewDialog):
    """Format-aware image export dialog with a live preview of the exported data."""

    def __init__(
        self,
        parent: QW.QWidget | None,
        obj: ImageObj,
        filename: str,
        param: ImageExportGUIParam,
        controller_factory: Callable = PreviewController,
    ) -> None:
        self.obj = obj
        self.filename = filename
        super().__init__(
            param,
            functools.partial(compute_image_export_preview, filename=filename),
            [obj],
            parent,
            controller_factory,
        )
        self.setWindowTitle(_("Export image"))
        self.setWindowIcon(get_icon("plotpy:export.svg"))
        self.preview.prepare_param = self.to_export_param
        self.preview.format_error = format_image_export_error
        self.preview.enabled.setChecked(True)

    @staticmethod
    def to_export_param(guiparam: ImageExportGUIParam) -> ImageExportParam:
        """Return backend export parameters from GUI parameters.

        Args:
            guiparam: Format-specific GUI parameters

        Returns:
            Backend image export parameters

        Raises:
            ValueError: If a format option value is invalid
        """
        return guiparam.to_export_param()

    def get_export_param(self) -> ImageExportParam:
        """Return backend parameters from the current GUI values."""
        return self.to_export_param(self.instance)

    def accept(self) -> None:
        """Validate the export configuration before accepting."""
        if not self.edit_layout.check_all_values():
            QW.QMessageBox.warning(
                self,
                _("Export image"),
                _("Some required entries are incorrect."),
            )
            return
        self.edit_layout.accept_changes()
        try:
            param = self.get_export_param()
            prepared = prepare_image_for_export(self.obj.data, self.filename, param)
            validate_image_export_configuration(
                self.filename, prepared.dtype, param.format_options, prepared.shape
            )
        except (TypeError, ValueError) as exc:
            QW.QMessageBox.warning(self, _("Export image"), str(exc))
            return
        super().accept()


class ImagePanel(BaseDataPanel[ImageObj, ImageROI, roieditor.ImageROIEditor]):
    """Object handling the item list, the selected item properties and plot,
    specialized for Image objects"""

    PANEL_STR = _("Image Panel")
    PANEL_STR_ID = "image"
    PARAMCLASS = ImageObj
    MINDIALOGSIZE = (800, 800)

    # The following tools are used to create annotations on images. The annotation
    # items are created using PlotPy's default settings. Those appearance settings
    # may be modified in the configuration (see `datalab.config`).
    ANNOTATION_TOOLS = (
        AnnotatedCircleTool,
        AnnotatedSegmentTool,
        AnnotatedRectangleTool,
        AnnotatedPointTool,
        AnnotatedEllipseTool,
        LabelTool,
    )

    IO_REGISTRY = ImageIORegistry
    H5_PREFIX = "DataLab_Ima"

    # pylint: disable=duplicate-code

    @staticmethod
    def get_roi_class() -> Type[ImageROI]:
        """Return ROI class"""
        return ImageROI

    @staticmethod
    def get_roieditor_class() -> Type[roieditor.ImageROIEditor]:
        """Return ROI editor class"""
        return roieditor.ImageROIEditor

    def edit_import_parameters(
        self, filenames: list[str], param: gds.DataSet | None = None
    ) -> list[tuple[str, gds.DataSet | None]] | None:
        """Return files to import with their RAW or image stack import parameters.

        When several RAW files are imported, the user first chooses whether the same
        parameters apply to all of them (a single dialog) or not (one dialog per
        file). The images of each multi-image file (slices of a NIfTI volume, pages
        of a TIFF stack, frames of a SIF file...) are selected in a dialog of their
        own; files holding a single image need no parameters.

        A file whose description fails is kept without parameters: reading it then
        reports the error, like any other unreadable file.

        Args:
            filenames: File names to import.
            param: Optional RAW or image stack import parameters applied to every
             file of the matching kind, without showing any dialog (e.g. remote
             control). The other files get no parameters: RAW files then fail to
             be read, and multi-image files are read entirely.

        Returns:
            File names with aligned import parameters, without the files whose
            dialog was cancelled, or None if the whole import was cancelled.

        Raises:
            TypeError: If ``param`` is neither a RAW nor an image stack import
             parameter set.
        """
        raw_files = [fname for fname in filenames if is_raw_image_file(fname)]
        other_files = [fname for fname in filenames if fname not in raw_files]
        raw_params: dict[str, RawImageImportParam | None] = {}
        stack_params: dict[str, ImageStackImportParam | None] = {}
        if param is not None:
            if isinstance(param, RawImageImportParam):
                raw_params = {fname: copy.deepcopy(param) for fname in raw_files}
            elif isinstance(param, ImageStackImportParam):
                raw_params = dict.fromkeys(raw_files)
                infos = self._inspect_image_stacks(other_files)
                if infos is None:
                    return None
                stack_params = {fname: copy.deepcopy(param) for fname in infos}
            else:
                raise TypeError(
                    "Image import parameters must be RawImageImportParam or "
                    f"ImageStackImportParam, got {type(param).__name__}"
                )
        else:
            if raw_files:
                raw_params = self.edit_raw_import_parameters(raw_files)
                if raw_params is None:
                    return None
            stack_params = self.edit_stack_import_parameters(other_files)
            if stack_params is None:
                return None
        result: list[tuple[str, gds.DataSet | None]] = []
        for fname in filenames:
            if fname in raw_files:
                if fname in raw_params:
                    result.append((fname, raw_params[fname]))
            elif fname in stack_params:
                if stack_params[fname] is not None:
                    result.append((fname, stack_params[fname]))
            else:
                result.append((fname, None))
        return result

    def _inspect_image_stacks(
        self, filenames: list[str]
    ) -> dict[str, ImageStackInfo] | None:
        """Run stack inspection outside the GUI thread."""
        if not filenames:
            return {}
        worker = CallbackWorker(inspect_image_stacks, filenames=filenames)
        return qt_long_callback(self, _("Inspecting image files"), worker, True)

    def edit_stack_import_parameters(
        self, filenames: list[str]
    ) -> dict[str, ImageStackImportParam | None] | None:
        """Select the images of each multi-image file, in one dialog per file.

        In unattended mode, no dialog is shown and every image is read.

        Args:
            filenames: File names, possibly holding a single image.

        Returns:
            Parameters of the multi-image files: None for the files whose dialog
            was cancelled, which are not read. In unattended mode, the result is
            empty, so that every image is read. None if inspection was cancelled.
        """
        stack_params: dict[str, ImageStackImportParam | None] = {}
        if execenv.unattended:
            return stack_params
        infos = self._inspect_image_stacks(filenames)
        if infos is None:
            return None
        for fname, info in infos.items():
            guiparam = create_stack_import_gui_param(info)
            if guiparam.edit(parent=self.parentWidget()):
                stack_params[fname] = get_stack_import_param(guiparam)
            else:
                stack_params[fname] = None
        return stack_params

    def groups_file_objects(self, filename: str, objects: Sequence[ImageObj]) -> bool:
        """Return True if the objects read from a file are grouped by default.

        The images read from a multi-image file (e.g. the slices of a NIfTI volume)
        are grouped under the file name, when more than one image is read, unless
        the ``group_multi_image_files`` option is disabled.

        Args:
            filename: File name.
            objects: Images read from the file.

        Returns:
            True for images from a stack reader marked as stack members, if the
            option is enabled.
        """
        if not Conf.group_multi_image_files.get():
            return False
        try:
            fmt = ImageIORegistry.get_format(filename, IOAction.LOAD)
        except NotImplementedError:
            return False
        return (
            isinstance(fmt, ImageStackFormatBase)
            and bool(objects)
            and all(STACK_METADATA_KEY in obj.metadata for obj in objects)
        )

    def edit_raw_import_parameters(
        self, raw_files: list[str]
    ) -> dict[str, RawImageImportParam] | None:
        """Edit RAW image import parameters, once for all files or per file.

        Args:
            raw_files: RAW file names.

        Returns:
            Parameters of the confirmed files, or None if the import was cancelled.
        """
        same_for_all = True
        if len(raw_files) > 1 and not execenv.unattended:
            answer = QW.QMessageBox.question(
                self.parentWidget(),
                _("RAW image import"),
                _(
                    "%d RAW files are about to be imported.<br><br>"
                    "Do you want to apply the same import parameters to all of them?"
                    "<br><br>Choose <i>No</i> to set the parameters of each file."
                )
                % len(raw_files),
                QW.QMessageBox.Yes | QW.QMessageBox.No | QW.QMessageBox.Cancel,
                QW.QMessageBox.Yes,
            )
            if answer == QW.QMessageBox.Cancel:
                return None
            same_for_all = answer == QW.QMessageBox.Yes
        param = RawImageImportParam()
        if same_for_all:
            if len(raw_files) == 1:
                title = f"{_('RAW image import')} - {osp.basename(raw_files[0])}"
            else:
                title = _("RAW image import (%d files)") % len(raw_files)
            param.set_title(title)
            if not param.edit(parent=self.parentWidget()):
                return {}
            return {fname: copy.deepcopy(param) for fname in raw_files}
        raw_params: dict[str, RawImageImportParam] = {}
        for index, fname in enumerate(raw_files):
            param.set_title(
                f"{_('RAW image import')} - {osp.basename(fname)} "
                f"({index + 1}/{len(raw_files)})"
            )
            # Each dialog starts from the values confirmed for the previous file
            if param.edit(parent=self.parentWidget()):
                raw_params[fname] = copy.deepcopy(param)
        return raw_params

    def apply_import_parameters(
        self, objs: list[ImageObj], param: gds.DataSet | None
    ) -> None:
        """Apply RAW display semantics without changing imported values.

        Args:
            objs: Imported image objects.
            param: Optional format-specific import parameters.
        """
        if isinstance(param, RawImageImportParam) and param.white_is_zero:
            for obj in objs:
                obj.set_metadata_option("colormap", "gray")
                obj.set_metadata_option("invert_colormap", True)

    def edit_export_parameters(
        self, obj: ImageObj, filename: str
    ) -> tuple[bool, ImageExportParam | None]:
        """Edit image export parameters for the selected file format.

        Args:
            obj: Image to export
            filename: Destination file name

        Returns:
            A tuple containing the confirmation state and export parameters
        """
        try:
            guiparam = create_image_export_gui_param(obj, filename)
        except ValueError:
            return True, None
        if np.iscomplexobj(obj.data) and "complex128" not in guiparam.supported_dtypes:
            QW.QMessageBox.warning(
                self.parentWidget(),
                _("Export image"),
                _(
                    "Complex images cannot be exported to %s files.<br><br>"
                    "Use one of the NumPy, MAT-File, text, CSV or HDF5 image formats."
                )
                % get_image_export_capabilities(filename).format_name,
            )
            return False, None
        controller_factory = functools.partial(
            PreviewController, executor_cache=self.mainwindow.preview_executor_cache
        )
        dialog = ImageExportDialog(
            self.parentWidget(), obj, filename, guiparam, controller_factory
        )
        try:
            if not exec_dialog(dialog):
                return False, None
            return True, dialog.get_export_param()
        finally:
            dialog.preview.close_preview()
            dialog.deleteLater()

    def write_object_to_file(
        self,
        obj: ImageObj,
        filename: str,
        param: ImageExportParam | None = None,
    ) -> None:
        """Write an image with optional format-aware export parameters.

        Args:
            obj: Image to export
            filename: Destination file name
            param: Optional image export parameters
        """
        write_image(filename, obj, param)

    def __init__(
        self,
        parent: QW.QWidget,
        dockableplotwidget: DockablePlotWidget,
        panel_toolbar: QW.QToolBar,
    ) -> None:
        super().__init__(parent)
        self.dockableplotwidget = dockableplotwidget
        self.image_plot_layout: Literal["spatial", "grid"] = "spatial"
        self.image_layout_bar = QW.QWidget(dockableplotwidget)
        bar_layout = QW.QHBoxLayout(self.image_layout_bar)
        bar_layout.setContentsMargins(0, 0, 0, 0)
        self.image_layout_buttons = QW.QButtonGroup(self.image_layout_bar)
        self.grid_layout_button = QW.QPushButton(_("Grid"), self.image_layout_bar)
        self.spatial_layout_button = QW.QPushButton(_("Spatial"), self.image_layout_bar)
        self.grid_layout_button.setToolTip(
            _("Display selected images in a grid of independent plots")
        )
        self.spatial_layout_button.setToolTip(
            _("Display selected images in their physical positions")
        )
        for button in (self.grid_layout_button, self.spatial_layout_button):
            button.setCheckable(True)
            self.image_layout_buttons.addButton(button)
            bar_layout.addWidget(button)
        bar_layout.addStretch()
        self.spatial_layout_button.setChecked(True)
        self.grid_layout_button.clicked.connect(
            lambda: self.set_image_plot_layout("grid")
        )
        self.spatial_layout_button.clicked.connect(
            lambda: self.set_image_plot_layout("spatial")
        )
        self.image_layout_bar.hide()
        dockableplotwidget.view_layout.insertWidget(0, self.image_layout_bar)
        self._contrast_sync_in_progress = False
        self._contrast_editors: dict[
            str, list[ReferenceType[roieditor.ImageROIEditor]]
        ] = {}
        self.plothandler = ImagePlotHandler(self, dockableplotwidget.plotwidget)
        self.processor = ImageProcessor(self, dockableplotwidget.plotwidget)
        view_toolbar = dockableplotwidget.toolbar
        self.acthandler = ImageActionHandler(self, panel_toolbar, view_toolbar)

    def setup_panel(self) -> None:
        """Set up histogram processing and synchronize the multi-plot view."""
        super().setup_panel()
        contrast = self.plothandler.plotwidget.contrast
        self.contrast_to_image_action = create_action(
            contrast,
            _("Create image"),
            icon=get_icon("new_ima.svg"),
            triggered=self.create_image_from_contrast_range,
        )
        contrast.toolbar.addAction(self.contrast_to_image_action)
        self.SIG_REFRESH_PLOT.connect(self._update_contrast_action)
        self.SIG_REFRESH_PLOT.connect(self._refresh_image_plot_layout)
        plot = self.plothandler.plot
        plot.SIG_ACTIVE_ITEM_CHANGED.connect(self._update_contrast_action)
        plot.SIG_ITEM_SELECTION_CHANGED.connect(self._update_contrast_action)
        contrast.histogram.SIG_RANGE_CHANGED.connect(self._update_contrast_action)
        self._update_contrast_action()

    def set_image_plot_layout(self, layout: Literal["spatial", "grid"]) -> None:
        """Set the layout used to display multiple selected images."""
        self.image_plot_layout = layout
        if layout == "grid":
            self.grid_layout_button.setChecked(True)
        else:
            self.spatial_layout_button.setChecked(True)
        self.refresh_plot("selected", force=True)

    def _refresh_image_plot_layout(
        self,
        _what: str,
        _update_items: bool,
        force: bool,
        _only_visible: bool,
        _only_existing: bool,
    ) -> None:
        """Update the docked multi-image view after plot or selection changes."""
        oids = self.objview.get_sel_object_uuids(include_groups=True)
        self.image_layout_bar.setVisible(len(oids) >= 2)
        if not self.plothandler.auto_refresh_enabled and not force:
            return
        if self.image_plot_layout == "spatial":
            self.dockableplotwidget.show_main_plot_view()
            return

        current_obj = self.objview.get_current_object()
        if current_obj is not None:
            current_oid = get_uuid(current_obj)
            if current_oid in oids:
                oids = [current_oid, *(oid for oid in oids if oid != current_oid)]
        if len(oids) < 2:
            self.dockableplotwidget.show_main_plot_view()
            return

        objects = self.objmodel.get_objects(oids)
        num_cols = min(len(objects), 4)
        placements = []
        for index, obj in enumerate(objects):
            title = self.mainwindow.render_object_title(obj.title)
            xlabel = obj.xlabel or "X"
            ylabel = obj.ylabel or "Y"
            if obj.xunit:
                xlabel = f"{xlabel} ({obj.xunit})"
            if obj.yunit:
                ylabel = f"{ylabel} ({obj.yunit})"
            options = BasePlotOptions(
                title=title,
                xlabel=xlabel,
                ylabel=ylabel,
                type="image",
            )
            if obj.is_uniform_coords:
                options.aspect_ratio = obj.dx / obj.dy
                options.lock_aspect_ratio = True
            plot = BasePlot(options=options)
            adapter = create_adapter_from_object(obj)
            item = adapter.make_item()
            item.param.label = title
            item.param.update_item(item)
            item.set_readonly(True)
            plot.add_item(item, z=0)
            if obj.roi is not None:
                roi_adapter = create_adapter_from_object(obj.roi)
                for roi_item in roi_adapter.iterate_roi_items(
                    obj,
                    fmt=adapter.get_obj_option("format"),
                    lbl=adapter.get_obj_option("showlabel"),
                    editable=False,
                ):
                    plot.add_item(roi_item)
            self.add_readonly_annotations_to_plot(obj, plot)

            placements.append(
                (index // num_cols, index % num_cols, str(index + 1), plot)
            )

        self.dockableplotwidget.show_multi_plot_view(
            placements, [[obj] for obj in objects]
        )

    def _contrast_range_problem(self, bounds: tuple[float, float]) -> str | None:
        """Explain why the displayed bounds cannot be used for this selection."""
        sources = (
            self.objview.get_sel_objects(include_groups=True)
            if self.objmodel and self.objview.selectedItems()
            else []
        )
        if not sources:
            return _("Select one or more images.")
        if any(np.iscomplexobj(obj.data) for obj in sources):
            return _(
                "Select only real-valued images; complex images cannot be processed."
            )
        if not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
            return _(
                "The minimum must be lower than the maximum and both must be finite."
            )
        histogram = self.plothandler.plotwidget.contrast.histogram
        active = self.plothandler.plot.get_last_active_item(IVoiImageItemType)
        if (
            active is None
            or not active.isVisible()
            or self.plothandler.get_obj_from_item(active) not in sources
            or self.plothandler.is_update_pending(active)
            or not any(item is active for item, _curve in histogram.tracked_items_gen())
            or active.get_lut_range() != bounds
        ):
            return _("Refresh the image view to use the selected images' histogram.")
        return None

    def _update_contrast_action(self) -> tuple[float, float] | None:
        """Synchronize the toolbar and return the input window only if usable."""
        bounds = self.plothandler.plotwidget.contrast.histogram.range.get_range()
        problem = self._contrast_range_problem(bounds)
        action = self.contrast_to_image_action
        action.setEnabled(problem is None)
        action.setToolTip(
            problem
            or _(
                "Create a new image for each selected image "
                "using the histogram bounds.\n"
                "The bounds are applied linearly, without copying the display scale."
            )
        )
        return bounds if problem is None else None

    def create_image_from_contrast_range(self) -> None:
        """Process all selected real images using the visible histogram range."""
        bounds = self._update_contrast_action()
        if bounds is None:
            self.SIG_STATUS_MESSAGE.emit(self.contrast_to_image_action.toolTip(), 5000)
            return
        param = BrightnessContrastParam.create(minimum=bounds[0], maximum=bounds[1])
        self.processor.run_feature("adjust_brightness_contrast", param, edit=False)

    def register_contrast_editor(
        self, obj: ImageObj, editor: roieditor.ImageROIEditor
    ) -> None:
        """Register an image ROI editor for contrast synchronization."""
        obj_uuid = get_uuid(obj)
        editors = self._contrast_editors.setdefault(obj_uuid, [])
        for editor_ref in list(editors):
            current_editor = editor_ref()
            if current_editor is None:
                editors.remove(editor_ref)
            elif current_editor is editor:
                return
        editors.append(ref(editor))
        item = self.plothandler.get(obj_uuid)
        if item is not None:
            zmin, zmax = item.get_lut_range()
            editor.apply_shared_contrast(zmin, zmax)

    def _update_contrast_panel_range(self, zmin: float, zmax: float) -> None:
        """Update contrast panel range without re-emitting LUT signals."""
        contrast = self.plothandler.plotwidget.manager.get_contrast_panel()
        if contrast is None:
            return
        contrast.histogram.range.set_range(zmin, zmax, dosignal=False)
        contrast.histogram.replot()
        self._update_contrast_action()

    def _update_object_contrast_state(
        self, obj: ImageObj, zmin: float, zmax: float, update_panel: bool = False
    ) -> None:
        """Update object and current panel state for a contrast change."""
        obj.zscalemin, obj.zscalemax = zmin, zmax
        if obj is self.objview.get_current_object():
            self.objprop.update_properties_from(obj)
            if update_panel:
                self._update_contrast_panel_range(zmin, zmax)

    def apply_shared_contrast(
        self,
        obj: ImageObj,
        zmin: float,
        zmax: float,
        source: roieditor.ImageROIEditor | None = None,
    ) -> None:
        """Apply a contrast change coming from another view."""
        del source  # unused: kept for API symmetry with _notify_contrast_editors
        self._update_object_contrast_state(obj, zmin, zmax, update_panel=True)
        item = self.plothandler.get(get_uuid(obj))
        if item is None:
            return
        if item.get_lut_range() == (zmin, zmax):
            return
        self._contrast_sync_in_progress = True
        try:
            item.set_lut_range((zmin, zmax))
            plot = self.plothandler.plot
            plot.update_colormap_axis(item)
            plot.notify_colormap_changed()
        finally:
            self._contrast_sync_in_progress = False

    def _notify_contrast_editors(
        self,
        obj: ImageObj,
        zmin: float,
        zmax: float,
        source: roieditor.ImageROIEditor | None = None,
    ) -> None:
        """Propagate a contrast change to all ROI editors of an image."""
        obj_uuid = get_uuid(obj)
        editors = self._contrast_editors.get(obj_uuid)
        if not editors:
            return
        alive_editors: list[ReferenceType[roieditor.ImageROIEditor]] = []
        for editor_ref in editors:
            editor = editor_ref()
            if editor is None:
                continue
            alive_editors.append(editor_ref)
            if editor is not source:
                editor.apply_shared_contrast(zmin, zmax)
        if alive_editors:
            self._contrast_editors[obj_uuid] = alive_editors
        else:
            self._contrast_editors.pop(obj_uuid, None)

    def _get_lut_changed_objects(
        self, plot: BasePlot
    ) -> list[tuple[ImageObj, float, float]]:
        """Return image objects affected by a LUT change on the plot."""
        changed_objects: list[tuple[ImageObj, float, float]] = []
        items = plot.get_selected_items(item_type=IVoiImageItemType)
        if not items:
            active_item = plot.get_last_active_item(IVoiImageItemType)
            items = [] if active_item is None else [active_item]
        for item in items:
            obj = self.plothandler.get_obj_from_item(item)
            if not isinstance(obj, ImageObj):
                continue
            zmin, zmax = item.get_lut_range()
            changed_objects.append((obj, zmin, zmax))
        return changed_objects

    # ------Refreshing GUI--------------------------------------------------------------
    def plot_lut_changed(self, plot: BasePlot) -> None:
        """The LUT of the plot has changed: updating image objects accordingly

        Args:
            plot: Plot object
        """
        for obj, zmin, zmax in self._get_lut_changed_objects(plot):
            self._update_object_contrast_state(obj, zmin, zmax, update_panel=True)
            if not self._contrast_sync_in_progress:
                self._notify_contrast_editors(obj, zmin, zmax)

    # ------Creating, adding, removing objects------------------------------------------
    def get_newparam_from_current(
        self, newparam: NewImageParam | None = None, title: str | None = None
    ) -> NewImageParam | None:
        """Get new object parameters from the current object.

        Args:
            newparam (guidata.dataset.DataSet): new object parameters.
             If None, create a new one.
            title: new object title. If None, use the current object title, or the
             default title.

        Returns:
            New object parameters
        """
        curobj: ImageObj = self.objview.get_current_object()
        if newparam is None:
            newparam = NewImageParam()
        if title is not None:
            newparam.title = title
        if curobj is not None and Conf.use_image_dims.get(True):
            # Use current image dimensions for new image:
            newparam.height, newparam.width = curobj.data.shape
            newparam.dtype = ImageDatatypes.from_numpy_dtype(curobj.data.dtype)
        return newparam

    def new_object(
        self,
        param: NewImageParam | None = None,
        edit: bool = False,
        add_to_panel: bool = True,
    ) -> ImageObj | None:
        """Create a new object (image).

        Args:
            param (guidata.dataset.DataSet): new object parameters
            edit (bool): Open a dialog box to edit parameters (default: False).
             When False, the object is created with default parameters and creation
             parameters are stored in metadata for interactive editing.
            add_to_panel (bool): Add the object to the panel (default: True)

        Returns:
            New object
        """
        if not self.mainwindow.confirm_memory_state():
            return None
        param = self.get_newparam_from_current(param)
        image = create_image_gui(param, edit=edit, parent=self.parentWidget())
        if image is None:
            return None
        action = self.mainwindow.historypanel.add_ui_entry(
            _("New image"),
            target="imagepanel",
            method_name="new_object",
            save_state=False,
            param=param,
            add_to_panel=add_to_panel,
        )
        if add_to_panel:
            self.add_object(image)
            if action is not None:
                self.mainwindow.historypanel.register_action_outputs(
                    action, [get_uuid(image)]
                )
        return image

    def toggle_show_contrast(self, state: bool) -> None:
        """Toggle show contrast option"""
        Conf.show_contrast.set(state)
        self.refresh_plot("selected", True, False)

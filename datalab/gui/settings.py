# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
Settings
========

The :mod:`datalab.gui.settings` module provides the DataLab settings dialog
and related classes.
"""

# pylint: disable=invalid-name  # Allows short reference names like x, y, ...

from __future__ import annotations

from typing import Any, Generator

import guidata.dataset as gds
from guidata.dataset import restore_dataset, update_dataset
from guidata.dataset.qtwidgets import DataSetGroupEditDialog
from guidata.qthelpers import exec_dialog
from plotpy.styles import BaseImageParam
from qtpy import QtWidgets as QW

from datalab.config import Conf, _


class MainSettings(gds.DataSet):
    """DataLab main settings"""

    g0 = gds.BeginGroup(_("Settings for main window and general features"))
    color_mode = gds.ChoiceItem(
        _("Color mode"),
        zip(Conf.color_mode.choices, Conf.color_mode.choices),
        help=_("Color mode for the application"),
    )
    welcome_on_startup = gds.BoolItem(
        "",
        _("Show welcome page when the current panel is empty"),
        help=_(
            "The welcome page gathers the main actions to get started "
            "(create or open data, guided tour, documentation...). It is shown "
            "at startup and whenever the current signal or image panel is empty."
        ),
    )
    welcome_application_rows = gds.IntItem(
        _("Welcome page application rows"),
        default=2,
        min=1,
        max=10,
        help=_(
            "Maximum number of application tile rows on the welcome page. Other "
            "applications remain available from the Applications panel."
        ),
    )
    process_isolation_enabled = gds.BoolItem(
        "",
        _("Process isolation"),
        help=_(
            "With process isolation, each computation is run in a separate process,"
            "<br>which prevents the application from freezing during long computations."
        ),
    )
    rpc_server_enabled = gds.BoolItem(
        "",
        _("RPC server"),
        help=_(
            "RPC server is used to communicate with external applications,"
            "<br>like your own scripts (e.g. from Spyder or Jupyter) or other software."
        ),
    )
    webapi_localhost_no_token = gds.BoolItem(
        "",
        _("Web API localhost bypass"),
        help=_(
            "When enabled (default), connections from localhost (127.0.0.1) to the "
            "<br>Web API do not require authentication. This simplifies notebook "
            "<br>integration when DataLab-Kernel runs on the same machine."
            "<br>While the Web API server is running, any local application and any "
            "<br>web page open in your browser can then access your data "
            "without a token."
            "<br>Disable for stricter security if needed."
        ),
    )
    available_memory_threshold = gds.IntItem(
        _("Memory threshold"),
        default=0,
        unit=_("MB"),
        help=_(
            "Memory threshold below which a warning is displayed "
            "before loading any new data"
        ),
    )
    _g0 = gds.EndGroup("")

    g1 = gds.BeginGroup(_("Signal and image lists"))
    show_delete_button_on_hover = gds.BoolItem(
        "",
        _("Show delete button when hovering list items"),
        help=_(
            "Show a delete button at the right of the signal, image or group under "
            "the mouse cursor in the signal and image lists"
        ),
        default=True,
    )
    show_object_numbers = gds.BoolItem(
        "",
        _("Show object numbers in lists"),
        help=_(
            "Show the number of each signal, image and group at the left of its "
            "title in the signal and image lists (e.g. 3 for the object returned by "
            "dl[3] in the internal console, and G1 for the first group)"
        ),
        default=True,
    )
    object_reference_position = gds.ChoiceItem(
        _("Object references in lists"),
        zip(
            Conf.object_reference_position.choices,
            [_("Below the title"), _("After the title"), _("Hidden")],
        ),
        help=_(
            "Position of the #UUID8 reference of each signal, image and group in "
            "the signal and image lists. Showing it after the title keeps one line "
            "per item; the reference is always given by the item tooltip."
        ),
    )
    _g1 = gds.EndGroup("")


class ConsoleSettings(gds.DataSet):
    """DataLab console settings"""

    g0 = gds.BeginGroup(
        _("Settings for internal console, used for debugging or advanced users")
    )
    console_enabled = gds.BoolItem("", _("Console enabled"))
    show_console_on_error = gds.BoolItem(
        "",
        _("Show console on error"),
        help=_(
            "If enabled, the console will be shown when an error occurs in the "
            "application. This is useful for debugging purposes as it allows to "
            "see the error traceback."
        ),
    )
    external_editor_path = gds.StringItem(_("External editor path"), "")
    external_editor_args = gds.StringItem(_("External editor arguments"), "")
    _g0 = gds.EndGroup("")


class IOSettings(gds.DataSet):
    """DataLab I/O settings"""

    g0 = gds.BeginGroup(_("Settings for I/O operations"))
    h5_clear_workspace = gds.BoolItem(
        "",
        _("Clear workspace before loading HDF5 file"),
        help=_(
            "If enabled, the current workspace will be cleared before loading a "
            "new HDF5 file.\n"
            "If disabled, when importing DataLab workspace files, only objects with "
            "conflicting identifiers will have their processing history lost "
            "(features like 'Show source' and 'Recompute' will not work for those "
            "objects). Non-conflicting objects will preserve their processing history."
        ),
    )
    h5_clear_workspace_ask = gds.BoolItem("", _("Ask before clearing workspace"))
    h5_fullpath_in_title = gds.BoolItem(
        "",
        _("HDF5 full path in title"),
        help=_(
            "If enabled, the full path of the HDF5 data set will be used as the title "
            "for the signal/image object.<br>"
            "If disabled, only the name of the data set will be used as the title."
        ),
    )
    h5_fname_in_title = gds.BoolItem(
        "",
        _("HDF5 file name in title"),
        help=_(
            "If enabled, the name of the HDF5 file will be used as a suffix in the "
            "title of the signal/image object."
        ),
    )
    group_multi_image_files = gds.BoolItem(
        "",
        _("Group the images of multi-image files"),
        help=_(
            "If enabled, the images read from a multi-image file (e.g. the slices "
            "of a NIfTI volume or the pages of a TIFF stack) are added to a new "
            "group named after the file."
        ),
    )
    _g0 = gds.EndGroup("")


class ProcSettings(gds.DataSet):
    """DataLab processing settings"""

    g0 = gds.BeginGroup(_("Settings for computations"))
    operation_mode = gds.ChoiceItem(
        _("Operation mode"),
        zip(Conf.operation_mode.choices, Conf.operation_mode.choices),
        help=_(
            "Operation mode for computations taking <i>N</i> inputs:"
            "<ul><li><b>single</b>: single operand mode</li>"
            "<li><b>pairwise</b>: pairwise operation mode</li></ul>"
            "<br>Computations taking <i>N</i> inputs are the ones where:"
            "<ul><li>N(>=2) objects in %s 1 object out</li>"
            "<li>N(>=1) objects + 1 object in %s N objects out</li></ul>"
        )
        % ("→", "→"),
    )
    result_title_mode = gds.ChoiceItem(
        _("References in result titles"),
        zip(
            Conf.result_title_mode.choices,
            [_("Source UUID"), _("Source title")],
        ),
        help=_(
            "Display source references in generated titles as short UUIDs or "
            "as the current source titles. This setting does not change the "
            "stored UUID references."
        ),
    )
    use_signal_bounds = gds.BoolItem(
        _("Use current signal bounds"),
        _("New signals"),
        help=_(
            "If enabled, when creating a new signal, the xmin and xmax values will be "
            "initialized from the current signal's bounds.<br>"
            "If disabled, the default values from the New Signal dialog will be used."
        ),
    )
    use_image_dims = gds.BoolItem(
        _("Use current image dimensions"),
        _("New images"),
        help=_(
            "If enabled, when creating a new image, the width and height values will "
            "be initialized from the current image's dimensions.<br>"
            "If disabled, the default values from the New Image dialog will be used."
        ),
    )
    fft_shift_enabled = gds.BoolItem(
        "",
        _("FFT shift"),
        help=_(
            "Enable FFT shift to center the zero-frequency component in the frequency "
            "spectrum for easier visualization and analysis."
        ),
    )
    auto_normalize_kernel = gds.BoolItem(
        _("Auto-normalize convolution/deconvolution kernel"),
        _("Convolution"),
        help=_(
            "If enabled, convolution and deconvolution kernels will be automatically "
            "normalized for signal and image processing operations to preserve signal "
            "energy and image intensity."
        ),
    )
    extract_roi_singleobj = gds.BoolItem(
        _("Extract multiple ROIs in a single object"),
        _("ROI extraction"),
        help=_(
            "If enabled, multiple ROIs will be extracted into a single object.<br>"
            "If disabled, each ROI will be extracted into a separate object."
        ),
    )
    ignore_warnings = gds.BoolItem(
        _("Ignore warnings during computations"),
        _("Warnings"),
        help=_("If enabled, warnings during computations will be ignored."),
    )
    xarray_compat_behavior = gds.ChoiceItem(
        _("X-axis"),
        zip(
            Conf.xarray_compat_behavior.choices,
            [_("Ask before interpolation"), _("Interpolate systematically")],
        ),
        help=_(
            "Behavior when X-axis arrays are incompatible in multi-signal computations:"
            "<ul><li><b>Ask</b>: display confirmation dialog (default)</li>"
            "<li><b>Interpolate</b>: automatically interpolate signals</li></ul>"
        ),
    )
    _g0 = gds.EndGroup("")
    g1 = gds.BeginGroup(_("History sessions"))
    history_new_session_behavior = gds.ChoiceItem(
        _("New object or file"),
        zip(
            Conf.history_new_session_behavior.choices,
            [
                _("Ask"),
                _("Always start a new session"),
                _("Continue in the current session"),
            ],
        ),
        help=_(
            "Behavior when a new object or file is added to a populated history "
            "session."
        ),
    )
    history_plugin_new_session_behavior = gds.ChoiceItem(
        _("Plugin-created object"),
        zip(
            Conf.history_plugin_new_session_behavior.choices,
            [
                _("Ask"),
                _("Always start a new session"),
                _("Continue in the current session"),
            ],
        ),
        help=_("Behavior when a plugin adds an object to a populated history session."),
    )
    history_plugin_multiload_behavior = gds.ChoiceItem(
        _("Plugin multi-load"),
        zip(
            Conf.history_plugin_multiload_behavior.choices,
            [
                _("Ask once"),
                _("Start a new session"),
                _("Continue in the current session"),
            ],
        ),
        help=_(
            "Behavior when a plugin loads multiple objects into a populated history "
            "session."
        ),
    )
    _g1 = gds.EndGroup("")
    g2 = gds.BeginGroup(_("Settings for results management"))
    keep_results = gds.BoolItem(
        _("Keep results in metadata after computation"),
        _("Keep results"),
        help=_(
            "If enabled, the results of a previous analysis will be kept in object's "
            "metadata after the computation.<br>"
            "If disabled, the results will be removed from the object's metadata."
            "<br><br>"
            "This option is disabled by default because keeping analysis results may "
            "be confusing as those results could be outdated following the "
            "computation."
        ),
    )
    show_result_dialog = gds.BoolItem(
        _("Show results dialog automatically after processing"),
        _("Show results"),
        help=_(
            "If enabled, the results dialog will be shown automatically after each "
            "processing operation producing results.<br>"
            "If disabled, the results dialog will not be shown automatically."
        ),
    )
    _g2 = gds.EndGroup("")


class ImageDefaultSettings(BaseImageParam):
    """Image visualization default settings"""

    _multiselection = True  # Hide label (not clean because it's not the intended use)


#  pylint:disable=unused-argument
def edit_default_image_settings(
    dataset: gds.DataSet, item: gds.DataItem, value: Any, parent: QW.QWidget
) -> bool:
    """Edit default image settings.

    Args:
        dataset: dataset
        item: Data item
        value: Value
        parent: Parent widget

    Returns:
        True if the settings were edited
    """
    param = ImageDefaultSettings(_("Default image visualization settings"))
    ima_def_dict = Conf.get_sigima_defaults("ima")
    update_dataset(param, ima_def_dict)
    if param.edit(parent=parent):
        restore_dataset(param, ima_def_dict)
        Conf.set_sigima_defaults("ima", ima_def_dict)
        return True
    return False


#  pylint:disable=unused-argument
def edit_dataset_settings(
    dataset: gds.DataSet, item: gds.DataItem, param: gds.DataSet, parent: QW.QWidget
) -> gds.DataSet:
    """Edit dataset-like settings

    Args:
        dataset: dataset
        item: Data item
        param: The DataSet instance from config, or None if not set
        parent: Parent widget

    Returns:
        The modified dataset, or None if cancelled
    """
    assert param is not None, "Should not be None"
    param.set_title(_("Visualization settings"))
    param.edit(parent=parent)
    return param


class ViewSettings(gds.DataSet):
    """DataLab Visualization settings"""

    _view_tabs = gds.BeginTabGroup("")

    g0 = gds.BeginGroup(_("Common"))
    plot_toolbar_position = gds.ImageChoiceItem(
        _("Plot toolbar position"),
        (
            ("top", _("Top (above plot)"), "libre-gui-arrow-up.svg"),
            ("bottom", _("Bottom (below plot)"), "libre-gui-arrow-down.svg"),
            ("left", _("Left (of plot)"), "libre-gui-arrow-left.svg"),
            ("right", _("Right (of plot)"), "libre-gui-arrow-right.svg"),
        ),
    )
    ignore_title_insertion_msg = gds.BoolItem(
        "",
        _("Ignore title insertion message"),
        help=_(
            "Ignore information message when inserting object title as annotation label"
        ),
        default=False,
    )
    _g0 = gds.EndGroup("")

    g1 = gds.BeginGroup(_("Signals")).set_prop("display", icon="sigimax:signal.svg")
    _prop_ads = gds.ValueProp(False)
    sig_linewidth = gds.FloatItem(
        _("Default line width"),
        default=1.0,
        min=0.1,
        help=_("Default line width for curves representing signals"),
    )
    sig_linewidth_perfs_threshold = gds.IntItem(
        _("Performance threshold"),
        default=1000,
        min=100,
        help=_(
            "Number of points threshold for line width limitation.\n"
            "For signals with more than this number of points, "
            "line width is automatically limited to 1.0 for performance reasons.\n\n"
            "That's because the Qt raster engine experiences significant rendering "
            "slowdowns with thick lines on large datasets."
        ),
    )
    sig_autodownsampling = gds.BoolItem(
        "",
        _("Use auto downsampling"),
        help=_("Use auto downsampling for large signals"),
    ).set_prop("display", store=_prop_ads)
    sig_autodownsampling_maxpoints = gds.IntItem(
        _("Downsampling max points"),
        default=100000,
        min=1000,
        help=_(
            "Maximum number of points displayed for a signal: signals with more "
            "points are downsampled for display only (data are not modified)"
        ),
    ).set_prop("display", active=_prop_ads)
    sig_autoscale_margin_percent = gds.FloatItem(
        _("Autoscale margin"),
        unit=_("%"),
        default=0.2,
        min=0.0,
        max=50.0,
        help=_(
            "Percentage of margin to add around data when auto-scaling signal "
            "plots.<br>A value of 0.2&#37; adds a small margin for better "
            "visualization.<br>Set to 0&#37; for no margin (exact data bounds)."
        ),
    )
    sig_datetime_format_s = gds.StringItem(
        _("DateTime format (s/min/h)"),
        default="%H:%M:%S",
        help=_(
            "Format string for datetime X-axis labels when using standard time "
            "units (s, min, h).<br>Uses Python's strftime format codes "
            "(e.g., %H:%M:%S for hours:minutes:seconds)."
        ),
    )
    sig_datetime_format_ms = gds.StringItem(
        _("DateTime format (ms/μs/ns)"),
        default="%H:%M:%S.%f",
        help=_(
            "Format string for datetime X-axis labels when using sub-second time "
            "units (ms, μs, ns).<br>Uses Python's strftime format codes "
            "(e.g., %H:%M:%S.%f for hours:minutes:seconds.microseconds)."
        ),
    )
    sig_shape_param = gds.ButtonItem(
        _("Results: edit shape styles"), edit_dataset_settings, icon="shapes.svg"
    )
    sig_marker_param = gds.ButtonItem(
        _("Results: edit marker styles"), edit_dataset_settings, icon="markers.svg"
    )
    _g1 = gds.EndGroup("")

    g2 = gds.BeginGroup(_("Images")).set_prop("display", icon="sigimax:image.svg")
    ima_aspect_ratio_1_1 = gds.BoolItem(
        "",
        _("Lock aspect ratio to 1:1"),
        help=_(
            "If enabled, the aspect ratio of the image will be locked to 1:1.<br>"
            "If disabled, the aspect ratio will be determined by the physical pixel "
            "size (this is the default and recommended setting)."
        ),
    )
    ima_eliminate_outliers = gds.FloatItem(
        _("Eliminate outliers"),
        unit=_("%"),
        default=2.0,
        min=0.0,
        max=100.0,
        help=_(
            "Adjust contrast by clipping a percentage of the histogram mass<br>"
            "at both ends, without changing the image data.<br>"
            "<i>Recommended values are below 1%</i>"
        ),
    )
    ima_autoscale_margin_percent = gds.FloatItem(
        _("Autoscale margin"),
        unit=_("%"),
        default=0.2,
        min=0.0,
        max=50.0,
        help=_(
            "Percentage of margin to add around data when auto-scaling image "
            "plots.<br>A value of 0.2&#37; adds a small margin for better "
            "visualization.<br>Set to 0&#37; for no margin (exact data bounds)."
        ),
    )
    ima_defaults = gds.ButtonItem(
        _("Default image visualization settings"),
        edit_default_image_settings,
        icon="sigimax:image.svg",
        default=False,
    )
    ima_shape_param = gds.ButtonItem(
        _("Results: edit shape styles"), edit_dataset_settings, icon="shapes.svg"
    )
    ima_marker_param = gds.ButtonItem(
        _("Results: edit marker styles"), edit_dataset_settings, icon="markers.svg"
    )
    _g2 = gds.EndGroup("")

    g3 = gds.BeginGroup(_("Results")).set_prop("display", icon="show_results.svg")
    max_shapes_to_draw = gds.IntItem(
        _("Maximum shapes to draw"),
        default=1000,
        min=1,
        help=_("Maximum number of geometry shapes to draw on plot."),
    )
    max_cells_in_label = gds.IntItem(
        _("Maximum cells in label"),
        default=100,
        min=1,
        help=_(
            "Maximum number of table cells (rows × columns) to display "
            "in merged result label on plot."
        ),
    )
    max_cols_in_label = gds.IntItem(
        _("Maximum columns in label"),
        default=15,
        min=1,
        help=_("Maximum number of columns to display in merged result label."),
    )
    show_result_label = gds.BoolItem(
        _("Show the merged result label by default"),
        _("Result label"),
        default=True,
        help=_(
            "Show the merged result label on the plot by default. "
            "Can be toggled per-object using the checkbox in the Properties panel."
        ),
    )
    show_marker_labels_in_table = gds.BoolItem(
        _("Show marker labels in result tables"),
        _("Marker labels"),
        default=True,
        help=_(
            "Prepend a marker-label column to result tables for marker results "
            "(XY/X/Y markers), so each row can be matched with the corresponding "
            "cross or dashed cursor drawn on the plot. XY markers use numeric "
            "labels (#1, #2, ...), axis markers use letters (a, b, c, ...)."
        ),
    )
    _g3 = gds.EndGroup("")

    _end_view_tabs = gds.EndTabGroup("")


def _ai_provider_choices(*_args: Any) -> list[tuple[str, str]]:
    """Return the list of available AI providers as ChoiceItem entries.

    Used as a deferred callable for :class:`AISettings.provider`'s
    ``choices``, so the AI assistant package is only imported when the
    Settings dialog is actually built.
    """
    # pylint: disable-next=import-outside-toplevel
    from datalab.aiassistant.providers import PROVIDERS  # noqa: WPS433

    return [(name, name, None) for name in PROVIDERS]


def _ai_refresh_parent(parent: QW.QWidget | None) -> None:
    """Walk ``parent`` up looking for a guidata layout and refresh its widgets.

    Used after a ButtonItem callback mutates several sibling fields, so the
    UI reflects the change without requiring the user to reopen the dialog.
    Silently no-ops when the layout cannot be located (worst case: the user
    sees the updated values only after closing/reopening Preferences).
    """
    widget = parent
    while widget is not None:
        layout = getattr(widget, "edit", None)
        update = getattr(layout, "update_widgets", None)
        if callable(update):
            try:
                update()
            except Exception:  # pylint: disable=broad-except
                pass
            return
        widget = widget.parent()


def _ai_load_preset(
    dataset: gds.DataSet,
    _item: Any,
    _value: Any,
    parent: QW.QWidget | None,
) -> bool:
    """Pop a list of OpenAI-compatible presets and apply the chosen one."""
    # pylint: disable-next=import-outside-toplevel
    from datalab.aiassistant.presets import (  # noqa: WPS433
        BASE_URL_PRESETS,
        detect_preset,
    )

    labels = [p.label for p in BASE_URL_PRESETS]
    current = detect_preset(getattr(dataset, "base_url", "") or "")
    current_index = (
        next((i for i, p in enumerate(BASE_URL_PRESETS) if p.key == current.key), 0)
        if current is not None
        else 0
    )
    label, ok = QW.QInputDialog.getItem(
        parent,
        _("Load preset"),
        _("Choose an OpenAI-compatible endpoint preset:"),
        labels,
        current_index,
        False,
    )
    if not ok:
        return False
    preset = next(p for p in BASE_URL_PRESETS if p.label == label)
    dataset.base_url = preset.base_url
    dataset.model = preset.default_model
    _ai_refresh_parent(parent)
    return True


def _ai_test_connection(
    dataset: gds.DataSet,
    _item: Any,
    _value: Any,
    parent: QW.QWidget | None,
) -> bool:
    """Probe the configured endpoint and display the outcome in a dialog."""
    # pylint: disable-next=import-outside-toplevel
    from datalab.aiassistant.presets import test_connection  # noqa: WPS433

    # pylint: disable-next=import-outside-toplevel
    from datalab.aiassistant.providers import get_provider  # noqa: WPS433

    base_url = (getattr(dataset, "base_url", "") or "").strip()
    configured_key = (getattr(dataset, "api_key", "") or "").strip()
    # Apply the same env-var fallback as the live provider so users who set
    # OPENAI_API_KEY (recommended) are not forced to also paste the key into
    # the dialog just to test the connection.
    try:
        provider_cls = get_provider(str(getattr(dataset, "provider", "openai")))
        api_key = provider_cls.resolve_api_key(configured_key)
    except Exception:  # pylint: disable=broad-except
        api_key = configured_key
    # Cap probe timeout at 10 s so the modal dialog never feels stuck.
    timeout = min(float(getattr(dataset, "timeout", 10.0) or 10.0), 10.0)
    result = test_connection(base_url, api_key, timeout=timeout)
    title = _("AI Assistant — connection test")
    box = QW.QMessageBox(parent)
    box.setWindowTitle(title)
    box.setIcon(
        QW.QMessageBox.Icon.Information if result.ok else QW.QMessageBox.Icon.Warning
    )
    box.setText(result.message)
    if result.details:
        box.setDetailedText(result.details)
    box.setStandardButtons(QW.QMessageBox.StandardButton.Ok)
    box.exec()
    return result.ok


class AISettings(gds.DataSet):
    """DataLab AI Assistant settings"""

    provider = gds.ChoiceItem(
        _("Provider"),
        _ai_provider_choices,
        default="openai",
        help=_(
            "Use 'mock' to test the AI assistant pipeline offline without "
            "any API key (scripted replies based on simple keywords)."
        ),
    )
    model = gds.StringItem(_("Model"), default="gpt-4o-mini")
    api_key = gds.StringItem(
        _("API key"),
        default="",
        notempty=False,
        help=_(
            "Your provider API key. Stored in the DataLab INI file in plain "
            "text — keep this file private.\n\n"
            "Recommended: leave this field empty and set the provider's "
            "standard environment variable instead (e.g. OPENAI_API_KEY for "
            "OpenAI). This avoids writing the secret to disk and lets the "
            "same credential be shared with other tools."
        ),
    )
    base_url = gds.StringItem(
        _("Base URL (optional)"),
        default="",
        notempty=False,
        help=_("Override for OpenAI-compatible endpoints. Leave empty for default."),
    )
    load_preset = gds.ButtonItem(
        _("Load preset..."),
        _ai_load_preset,
        icon="libre-gui-settings.svg",
        help=_(
            "Pre-fill the Base URL and Model fields with a known OpenAI-"
            "compatible endpoint (OpenAI cloud, Ollama, LM Studio, llama.cpp, "
            "vLLM)."
        ),
    )
    test_connection = gds.ButtonItem(
        _("Test connection"),
        _ai_test_connection,
        icon="libre-gui-link.svg",
        help=_(
            "Probe the configured endpoint (GET /models) to verify the URL, "
            "API key and network reachability. Does not consume any token."
        ),
    )
    temperature = gds.FloatItem(
        _("Temperature"), default=0.2, min=0.0, max=2.0, step=0.1
    )
    timeout = gds.FloatItem(_("HTTP timeout (s)"), default=60.0, min=5.0, max=600.0)
    max_iterations = gds.IntItem(
        _("Max tool-call iterations"), default=8, min=1, max=64
    )
    max_history_messages = gds.IntItem(
        _("Max history messages (0 = unlimited)"),
        default=0,
        min=0,
        max=1024,
        help=_(
            "Cap the number of past messages (user + assistant + tool) sent "
            "to the provider on each request. Useful with local models "
            "that have a small context window (e.g. n_ctx=4096 on "
            "llama.cpp): if the conversation grows beyond the model's "
            "context, the server returns HTTP 400. Set to 0 to disable "
            "the cap. The system prompt and the current user turn are "
            "always preserved."
        ),
    )
    auto_approve_readonly = gds.BoolItem(
        _("Auto-approve read-only inspection tools"), default=True
    )
    expose_macro_tool = gds.BoolItem(
        _("Allow AI to create and run macros (Python code)"),
        default=True,
        help=_(
            "When enabled, the AI assistant may create and execute Python "
            "macros with full access to DataLab through the RemoteProxy API. "
            "Each macro execution still requires explicit user confirmation.\n\n"
            "Disable this option if you do not want the AI to be able to "
            "propose arbitrary code execution at all (the macro tool is then "
            "hidden from the model entirely)."
        ),
    )


# Names of all options exposed by :class:`AISettings`. Used to detect whether
# the AI assistant configuration was modified through the global Settings
# dialog (so callers can rebuild the AI controller).
AI_OPTION_NAMES: frozenset[str] = frozenset(
    item.get_name() for item in AISettings().get_items()
)


# Generator yielding (param, field name, dataset option) tuples
#: Settings tabs of the options shown in another tab than the one of their
#: category: the category remains the INI section of the option, so that the
#: values stored by previous versions are kept
SETTINGS_TABS: dict[str, str] = {
    "show_delete_button_on_hover": "main",
    "show_object_numbers": "main",
    "object_reference_position": "main",
}


def _iter_conf(
    paramdict: dict[str, gds.DataSet],
) -> Generator[tuple[gds.DataSet, str, str], None, None]:
    """Iterate over configuration parameters"""
    options = Conf
    for category, field_names in options.fields_by_category().items():
        for field_name in field_names:
            param = paramdict.get(SETTINGS_TABS.get(field_name, category))
            if param is None:
                continue
            option = options.get_field_ui_key(field_name)
            if option is None:
                continue
            if hasattr(param, option):
                yield param, field_name, option


def conf_to_datasets(paramdict: dict[str, gds.DataSet]) -> None:
    """Convert DataLab configuration to datasets"""
    for param, field_name, option in _iter_conf(paramdict):
        value = getattr(Conf, field_name).get()
        setattr(param, option, value)
    _sync_display_stores(paramdict)


def _sync_display_stores(paramdict: dict[str, gds.DataSet]) -> None:
    """Set the stored values activating dataset items from the datasets' values.

    A checkbox with a ``display.store`` property (e.g. "Use auto downsampling")
    activates other items through a value shared by all instances of its dataset.
    guidata before 3.17.3 only updates this value when the checkbox changes state
    (PlotPyStack/guidata#158): a dialog opening with the box unchecked kept the
    other items active.

    Args:
        paramdict: Datasets of the settings tabs
    """
    for param in paramdict.values():
        for item in param.get_items():
            store = item.get_prop("display", "store", None)
            if store is not None:
                store.set(param, item, item.get_value(param))


def datasets_to_conf(paramdict: dict[str, gds.DataSet]) -> None:
    """Convert datasets to DataLab configuration"""
    for param, field_name, option in _iter_conf(paramdict):
        value = getattr(param, option)
        getattr(Conf, field_name).set(value)


RESTART_OPTIONS = (
    ("process_isolation_enabled", _("Process isolation enable status")),
    ("rpc_server_enabled", _("RPC server enable status")),
    ("console_enabled", _("Console enable status")),
)


def get_restart_items_values(paramdict: dict[str, gds.DataSet]) -> list:
    """Get restart items values"""
    values = []
    for option, _name in RESTART_OPTIONS:
        for param, _field_name, _option in _iter_conf(paramdict):
            if option == _option:
                values.append(getattr(param, option))
    return values


def get_all_values(paramdict: dict[str, gds.DataSet]) -> list:
    """Get all values"""
    values = []
    for param, _field_name, _option in _iter_conf(paramdict):
        value = getattr(param, _option)
        if isinstance(value, gds.DataSet):
            # For dataset-like options, get a serializable representation
            value = gds.dataset_to_json(value)
        values.append(value)
    return values


def get_all_options(paramdict: dict[str, gds.DataSet]) -> list:
    """Get all options"""
    options = []
    for _param, _field_name, _option in _iter_conf(paramdict):
        options.append(_option)
    return options


def create_dataset_dict() -> dict[str, gds.DataSet]:
    """Create a dictionary of datasets for each settings tab, populate it from Conf."""
    # Local import to keep the AI assistant package optional and avoid loading
    # its provider stack until the Settings dialog is actually opened.
    # pylint: disable-next=import-outside-toplevel
    from datalab.aiassistant.providers import PROVIDERS  # noqa: WPS433

    # Tolerate stale config values (e.g. an unknown provider name from a
    # previous DataLab version) so :class:`AISettings`' ChoiceItem does not
    # raise when populated from Conf.
    provider = str(Conf.ai_provider.get("openai"))
    if provider not in PROVIDERS:
        Conf.ai_provider.set("openai")

    paramdict = {
        "main": MainSettings(_("General"), icon="libre-gui-settings.svg"),
        "proc": ProcSettings(_("Processing"), icon="libre-tech-ram.svg"),
        "view": ViewSettings(_("Visualization"), icon="visualization.svg"),
        "io": IOSettings(_("I/O"), icon="io.svg"),
        "ai": AISettings(_("AI Assistant"), icon="ai-assistant.svg"),
        "console": ConsoleSettings(_("Console"), icon="console.svg"),
    }
    conf_to_datasets(paramdict)
    return paramdict


def edit_settings(parent: QW.QWidget, tab: str | None = None) -> list[str]:
    """Edit DataLab settings

    Args:
        parent: Parent widget
        tab: Key of the settings tab to show first (e.g. "ai"), or None for
         the first tab

    Returns:
        List of changed option names
    """
    paramdict = create_dataset_dict()
    before = get_restart_items_values(paramdict)
    all_values_before = get_all_values(paramdict)

    params = gds.DataSetGroup(paramdict.values(), title=_("Settings"))
    dialog = DataSetGroupEditDialog(instance=params, parent=parent)
    if tab is not None:
        dialog.findChild(QW.QTabWidget).setCurrentIndex(list(paramdict).index(tab))
    changed_options = []
    if exec_dialog(dialog):
        after = get_restart_items_values(paramdict)
        if before != after:
            # List the options that were changed
            changed = [
                item[1]
                for item, value in zip(RESTART_OPTIONS, before)
                if value != after[RESTART_OPTIONS.index(item)]
            ]
            # Show a message box to inform the user that a restart is required
            QW.QMessageBox.information(
                parent,
                _("Restart required"),
                _(
                    "The following options have been changed:\n\n"
                    "- %s\n\n"
                    "A restart is required for these changes to take effect."
                )
                % "\n- ".join(changed),
            )
        datasets_to_conf(paramdict)
        all_values_after = get_all_values(paramdict)
        all_options = get_all_options(paramdict)
        if all_values_before != all_values_after:
            changed_options = [
                option
                for option, value in zip(all_options, all_values_before)
                if value != all_values_after[all_options.index(option)]
            ]

        # Check for image default settings changes
        for vis_defaults in ("ima_defaults",):
            if getattr(paramdict["view"], vis_defaults):
                changed_options.append(vis_defaults)

    return changed_options

# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""Help texts for the plugin creation wizard."""

from __future__ import annotations

from datalab.config import _

PLUGIN_IDENTITY_DESCRIPTION = _(
    "This assistant creates a Python plugin skeleton. "
    "Complete the TODO sections in the generated file, then select "
    "Plugins > Reload plugins to try your changes."
)

PLUGIN_TYPE_DESCRIPTION = _(
    "Choose at least one type. Processing, analysis and file formats "
    "can be combined. Choose an empty plugin for custom menu actions."
)

EMPTY_PLUGIN_DESCRIPTION = _("Add menu commands whose behavior you implement.")

PROCESSING_DESCRIPTION = _("Transform each selected object into a new signal or image.")

ANALYSIS_DESCRIPTION = _("Compute tabular results for each selected signal or image.")

FILE_FORMAT_DESCRIPTION = _("Add support for reading and writing a custom file format.")

ACTIONS_DESCRIPTION = _(
    "Choose Signal, Image or both for each action, file format or custom dialog. "
    "Actions can use an optional parameter set."
)

PARAMETER_SETS_DESCRIPTION = _(
    "A parameter set defines the input fields shown before an action "
    "runs. Add fields to its empty class in the generated file. "
    "Several actions can share a set; choose None to run without "
    "a parameter dialog. Renaming or deleting a set updates the "
    "action selectors."
)

CUSTOM_DIALOG_DESCRIPTION = _(
    "Adds a separate menu command opening an empty window to "
    "customize in Python, independent of the parameter sets."
)

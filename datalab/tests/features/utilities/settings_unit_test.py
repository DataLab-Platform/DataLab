# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""
DataLab settings test
"""

# guitest: show

import guidata.dataset as gds
from guidata.dataset.qtwidgets import DataSetGroupEditDialog
from guidata.qthelpers import qt_app_context
from qtpy import QtWidgets as QW

from datalab.config import Conf, _
from datalab.env import execenv
from datalab.gui import settings as settings_module
from datalab.gui.settings import (
    ProcSettings,
    ViewSettings,
    conf_to_datasets,
    create_dataset_dict,
    datasets_to_conf,
    edit_settings,
)
from datalab.utils import qthelpers as qth


def test_edit_settings():
    """Test edit settings"""
    with qt_app_context():
        changed = edit_settings(None)
        execenv.print(changed)


def test_auto_downsampling_fields_inactive_when_loaded_disabled() -> None:
    """Auto-downsampling fields are inactive as soon as disabled settings are loaded.

    The value activating them is shared by all dialogs: it must follow the loaded
    setting even when a previous dialog left it enabled, whatever the guidata
    version.
    """
    original = Conf.sig_autodownsampling.get()
    try:
        for enabled in (False, True, False):
            ViewSettings._prop_ads.set(None, None, not enabled)
            Conf.sig_autodownsampling.set(enabled)
            settings = create_dataset_dict()["view"]
            assert settings.sig_autodownsampling is enabled
            item = ViewSettings.sig_autodownsampling_maxpoints
            active = item.get_prop_value("display", settings, "active", True)
            assert bool(active) is enabled
    finally:
        Conf.sig_autodownsampling.set(original)


def test_edit_settings_shows_requested_tab(monkeypatch) -> None:
    """The settings dialog can open on a given tab, e.g. from the AI panel."""
    shown = []

    def fake_exec_dialog(dialog: QW.QDialog) -> int:
        shown.append(dialog.findChild(QW.QTabWidget).currentIndex())
        return 0

    monkeypatch.setattr(settings_module, "exec_dialog", fake_exec_dialog)
    with qt_app_context(exec_loop=False):
        assert edit_settings(None, "ai") == []
        assert edit_settings(None) == []
    assert shown == [list(create_dataset_dict()).index("ai"), 0]


def test_proc_history_policy_settings_round_trip() -> None:
    """Load and save history policies through generic settings machinery."""
    option_names = (
        "history_new_session_behavior",
        "history_plugin_new_session_behavior",
        "history_plugin_multiload_behavior",
    )
    original_values = tuple(getattr(Conf, name).get() for name in option_names)
    loaded_values = ("yes", "ask", "no")
    saved_values = ("no", "yes", "ask")

    try:
        for name, value in zip(option_names, loaded_values):
            getattr(Conf, name).set(value)

        settings = ProcSettings()
        paramdict = {"proc": settings}
        conf_to_datasets(paramdict)
        assert tuple(getattr(settings, name) for name in option_names) == loaded_values

        for name, value in zip(option_names, saved_values):
            setattr(settings, name, value)
        datasets_to_conf(paramdict)
        assert tuple(getattr(Conf, name).get() for name in option_names) == saved_values
    finally:
        for name, value in zip(option_names, original_values):
            getattr(Conf, name).set(value)


def test_list_settings_in_general_tab_keep_their_storage() -> None:
    """The settings of the signal and image lists are shown in the General tab,
    while they remain stored in the [view] section of the configuration (where
    previous versions stored the delete button option)."""
    names = (
        "show_delete_button_on_hover",
        "show_object_numbers",
        "object_reference_position",
    )
    original_values = tuple(getattr(Conf, name).get() for name in names)
    try:
        for name, value in zip(names, (False, False, "after")):
            getattr(Conf, name).set(value)
        paramdict = create_dataset_dict()
        main, view = paramdict["main"], paramdict["view"]
        assert tuple(getattr(main, name) for name in names) == (False, False, "after")
        assert not any(hasattr(view, name) for name in names)
        for name, value in zip(names, (True, True, "hidden")):
            setattr(main, name, value)
        datasets_to_conf(paramdict)
        assert tuple(getattr(Conf, name).get() for name in names) == (
            True,
            True,
            "hidden",
        )
        assert all(getattr(Conf, name).category == "view" for name in names)
    finally:
        for name, value in zip(names, original_values):
            getattr(Conf, name).set(value)


def capture_settings_screenshots():
    """Capture screenshots of each settings tab

    Note: Screenshot filenames are language-independent (use English names)
    to ensure consistency across different language builds.
    """
    with qt_app_context(exec_loop=False):
        paramdict = create_dataset_dict()
        params = gds.DataSetGroup(paramdict.values(), title=_("Settings"))
        names = list(paramdict.keys())

        # Define fixed sub-tab names for View settings (language-independent)
        # These correspond to the order of BeginGroup items in ViewSettings
        view_subtab_names = ["common", "signals", "images", "results"]

        # Create the dialog manually so we can access the tab widget
        dialog = DataSetGroupEditDialog(
            instance=params,
            icon="",
            parent=None,
            apply=None,
            wordwrap=True,
            size=(900, 700),
        )

        # Find the main QTabWidget in the dialog
        main_tab_widget = dialog.findChild(QW.QTabWidget)

        if main_tab_widget is not None:
            # Take a screenshot of each main tab
            for i in range(main_tab_widget.count()):
                main_tab_widget.setCurrentIndex(i)
                dialog.show()
                tab_name = names[i]

                # Check if this tab contains a nested tab widget (like View settings)
                current_widget = main_tab_widget.currentWidget()
                nested_tab_widgets = current_widget.findChildren(QW.QTabWidget)

                if nested_tab_widgets:
                    # Handle nested tabs (e.g., Common, Signals, Images, Results)
                    nested_tab_widget = nested_tab_widgets[0]
                    for j in range(nested_tab_widget.count()):
                        nested_tab_widget.setCurrentIndex(j)
                        # Use predefined names instead of translated tab text
                        if tab_name == "view" and j < len(view_subtab_names):
                            nested_tab_name = view_subtab_names[j]
                        else:
                            # Fallback for any other potential nested tabs
                            nested_tab_name = f"tab{j}"
                        qth.grab_save_window(
                            dialog,
                            f"settings_{tab_name}_{nested_tab_name}",
                            add_timestamp=False,
                        )
                else:
                    # No nested tabs, just take a screenshot of the main tab
                    qth.grab_save_window(
                        dialog, f"settings_{tab_name}", add_timestamp=False
                    )

        # Don't execute the dialog, just close it
        dialog.close()


if __name__ == "__main__":
    capture_settings_screenshots()

# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""Single-file plugins created by ``datalab-plugin create``, used in DataLab."""

# guitest: show

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import get_type_hints

import numpy as np
import pytest
from qtpy import QtCore as QC
from qtpy import QtTest as QT
from qtpy import QtWidgets as QW
from sigima.io.image import ImageIORegistry
from sigima.io.signal import SignalIORegistry
from sigima.objects import create_image, create_signal

from datalab.config import Conf
from datalab.gui.actionhandler import ActionCategory
from datalab.gui.main import DLMainWindow
from datalab.gui.plugins.creation import PluginCreationWizard
from datalab.gui.processor.base import WorkerState
from datalab.plugins import PluginBase, PluginInfo, PluginRegistry
from datalab.plugins.generator import (
    PluginProject,
    SingleFileAction,
    SingleFileOptions,
    create_single_file_plugin,
)
from datalab.tests import datalab_test_app_context, record_shown_windows
from datalab.tests.features.plugins.plugin_test_dataset import temporary_plugin_dir

PLUGIN_ID = "org.example.generated-single-file"
PLUGIN_NAME = "Generated Single File"
FEATURE_ID = f"{PLUGIN_ID}:sample-processing"
X = np.linspace(-1.0, 1.0, 21)


@contextmanager
def enabled_plugins_context():
    """Temporarily enable all plugins."""
    with Conf.plugins_enabled.context(True), Conf.plugins_enabled_list.context(None):
        yield


def get_plugin_menu_actions(win: DLMainWindow) -> list[str]:
    """Return the actions of the plugin submenu in the signal panel."""
    for item in win.signalpanel.get_category_actions(ActionCategory.PLUGINS):
        if isinstance(item, QW.QMenu) and item.title() == PLUGIN_NAME:
            # Qt menus populate their actions lazily
            item.aboutToShow.emit()
            return [action.text() for action in item.actions()]
    raise AssertionError(f"{PLUGIN_NAME!r} menu not found in the Plugins menu")


def run_sample_processing(win: DLMainWindow) -> np.ndarray:
    """Run the sample processing on a signal with negative values."""
    win.signalpanel.add_object(create_signal("Ramp", X, X.copy()))
    count = len(win.signalpanel)
    win.signalpanel.processor.run_feature(FEATURE_ID)
    assert len(win.signalpanel) == count + 1
    return win.signalpanel[len(win.signalpanel)].y


@enabled_plugins_context()
def test_single_file_plugin_in_datalab() -> None:
    """A generated plugin adds a working processing to the Plugins menu."""
    with temporary_plugin_dir() as plugin_dir:
        create_single_file_plugin(
            PluginProject(
                destination=Path(plugin_dir),
                name=PLUGIN_NAME,
                package="datalab_test_plugin_generated_single_file",
                plugin_id=PLUGIN_ID,
                description="Plugin created by datalab-plugin create",
            )
        )
        expected = np.maximum(X, 0.0)

        with datalab_test_app_context(console=False) as win:
            assert PluginRegistry.get_plugin(PLUGIN_ID) is not None
            assert get_plugin_menu_actions(win) == ["Sample processing"]
            assert np.array_equal(run_sample_processing(win), expected)

            win.reload_plugins()
            QW.QApplication.processEvents()

            registry = list(win.signalpanel.processor.computing_registry)
            assert registry.count(FEATURE_ID) == 1
            assert get_plugin_menu_actions(win) == ["Sample processing"]
            assert np.array_equal(run_sample_processing(win), expected)


@pytest.mark.parametrize("mixed", [False, True])
def test_custom_single_file_computations_in_datalab(
    tmp_path: Path, mixed: bool
) -> None:
    """TODO computations register on real processors without sample behavior."""
    project = PluginProject(
        destination=tmp_path / "plugins",
        name=PLUGIN_NAME,
        package="datalab_test_plugin_custom_generated",
        plugin_id=PLUGIN_ID,
        description="Customized single-file plugin",
    )
    options = SingleFileOptions(
        targets=("signal", "image"),
        actions=(
            SingleFileAction(
                "process",
                "Process",
                "processing",
                "PluginParameters",
                ("signal",) if mixed else None,
            ),
            SingleFileAction(
                "analyze",
                "Analyze",
                "analysis",
                "PluginParameters2",
                ("image",) if mixed else None,
            ),
        ),
        custom_dialog=True,
        file_format=mixed,
        file_format_targets=("image",) if mixed else None,
        custom_dialog_targets=("signal",) if mixed else None,
        parameter_sets=("PluginParameters", "PluginParameters2"),
    )
    with (
        enabled_plugins_context(),
        temporary_plugin_dir(str(project.destination)),
    ):
        create_single_file_plugin(project, options)
        with datalab_test_app_context(console=False, exec_loop=False) as win:
            plugin = PluginRegistry.get_plugin(PLUGIN_ID)
            assert plugin is not None
            if mixed:
                assert not any(
                    fmt.__class__.__module__ == project.package
                    for fmt in SignalIORegistry.get_formats()
                )
                assert any(
                    fmt.__class__.__module__ == project.package
                    for fmt in ImageIORegistry.get_formats()
                )
            dialog = plugin.create_actions.__globals__["PluginDialog"](win)
            buttons = dialog.findChild(QW.QDialogButtonBox)
            assert buttons.button(QW.QDialogButtonBox.Ok) is not None
            assert buttons.button(QW.QDialogButtonBox.Cancel) is not None
            dialog.deleteLater()
            for target, panel, obj in (
                ("signal", win.signalpanel, create_signal("Signal", X, X.copy())),
                ("image", win.imagepanel, create_image("Image", np.ones((3, 4)))),
            ):
                win.set_current_panel(target)
                menu = next(
                    item
                    for item in panel.get_category_actions(ActionCategory.PLUGINS)
                    if isinstance(item, QW.QMenu) and item.title() == PLUGIN_NAME
                )
                menu.aboutToShow.emit()
                labels = (
                    ["Process...", "Open custom dialog"]
                    if mixed and target == "signal"
                    else ["Analyze..."]
                    if mixed
                    else ["Process...", "Analyze...", "Open custom dialog"]
                )
                assert [action.text() for action in menu.actions()] == labels
                panel.add_object(obj)
                processor = panel.processor
                module_globals = plugin.create_actions.__globals__
                for index, (action_name, kind) in enumerate(
                    (("process", "processing"), ("analyze", "analysis")), start=1
                ):
                    if mixed and ((target == "signal") != (action_name == "process")):
                        assert (
                            f"{PLUGIN_ID}:{target}-{action_name}"
                            not in processor.computing_registry
                        )
                        continue
                    parameter_name = f"PluginParameters{index if index > 1 else ''}"
                    parameters = module_globals[parameter_name]()
                    feature = processor.get_feature(
                        f"{PLUGIN_ID}:{target}-{action_name}"
                    )
                    assert feature is not None
                    assert feature.paramclass is module_globals[parameter_name]
                    function = module_globals[f"compute_{target}_{action_name}"]
                    assert feature.function is function
                    assert get_type_hints(function, module_globals)["param"] is (
                        feature.paramclass
                    )
                    with pytest.raises(
                        NotImplementedError, match=f"Implement this {kind}"
                    ):
                        function(obj, parameters)


def test_generated_formats_follow_plugin_activation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Plugin lifecycle and registration failures keep registries consistent."""
    project = PluginProject(
        destination=tmp_path / "plugins",
        name=PLUGIN_NAME,
        package="datalab_test_plugin_generated_formats",
        plugin_id=PLUGIN_ID,
        description="Generated file formats",
    )
    options = SingleFileOptions(
        targets=("signal", "image"), actions=(), file_format=True
    )

    def format_counts() -> list[int]:
        return [
            sum(
                fmt.__class__.__module__ == project.package
                for fmt in registry.get_formats()
            )
            for registry in (SignalIORegistry, ImageIORegistry)
        ]

    with (
        Conf.plugins_enabled.context(True),
        Conf.plugins_enabled_list.context([]),
        temporary_plugin_dir(str(project.destination)),
    ):
        create_single_file_plugin(project, options)
        with datalab_test_app_context(console=False, exec_loop=False) as win:
            assert PluginRegistry.get_plugin(PLUGIN_ID) is None
            assert format_counts() == [0, 0]

            Conf.plugins_enabled_list.set([PLUGIN_ID])
            for _ in range(2):
                win.reload_plugins()
                assert PluginRegistry.get_plugin(PLUGIN_ID) is not None
                assert format_counts() == [1, 1]
            assert get_plugin_menu_actions(win) == ["About"]
            plugin = PluginRegistry.get_plugin(PLUGIN_ID)
            assert plugin is not None

            Conf.plugins_enabled_list.set([])
            win.reload_plugins()
            assert PluginRegistry.get_plugin(PLUGIN_ID) is None
            assert format_counts() == [0, 0]

            def fail() -> None:
                raise RuntimeError("Image format failed")

            monkeypatch.setitem(
                plugin.register_hooks.__globals__, "_create_image_format", fail
            )
            with pytest.raises(RuntimeError, match="Image format failed"):
                plugin.register_hooks()
            assert format_counts() == [0, 0]


def test_plugin_creation_wizard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The menu opens the wizard, which validates and creates a plugin safely."""
    with enabled_plugins_context():
        with datalab_test_app_context(console=False, exec_loop=False) as win:
            win.plugins_menu.aboutToShow.emit()
            assert win.new_plugin_action in win.plugins_menu.actions()
            opened = []
            with monkeypatch.context() as patch:
                patch.setattr(
                    "datalab.gui.main.PluginCreationWizard",
                    lambda parent: SimpleNamespace(exec=lambda: opened.append(parent)),
                )
                win.new_plugin_action.trigger()
            assert opened == [win]

            with record_shown_windows() as shown:
                wizard = PluginCreationWizard(win)
            assert not shown
            assert wizard.destination_page.load_now.isChecked()
            assert wizard.destination_page.open_file.isChecked()
            assert not wizard.identity_page.is_valid()
            wizard.identity_page.name.setText("Wizard Example")
            wizard.identity_page.author.setText("Alice")
            wizard.identity_page.version.setText("invalid version")
            assert not wizard.identity_page.is_valid()
            wizard.identity_page.version.setText("1.0")
            wizard.go_to_next_page()
            wizard.type_page.action.setChecked(False)
            assert not wizard.type_page.is_valid()
            wizard.type_page.file_format.setChecked(True)
            assert wizard.type_page.is_valid()
            action_types = (wizard.type_page.processing, wizard.type_page.analysis)
            for checkbox in action_types:
                checkbox.setChecked(True)
            wizard.type_page.action.setChecked(True)
            assert not any(
                checkbox.isChecked()
                for checkbox in (*action_types, wizard.type_page.file_format)
            )
            for checkbox in (*action_types, wizard.type_page.file_format):
                wizard.type_page.action.setChecked(True)
                checkbox.setChecked(True)
                assert not wizard.type_page.action.isChecked()
                checkbox.setChecked(False)
            for checkbox in (*action_types, wizard.type_page.file_format):
                checkbox.setChecked(True)
            assert all(
                checkbox.isChecked()
                for checkbox in (*action_types, wizard.type_page.file_format)
            )
            wizard.type_page.custom_dialog.setChecked(True)
            wizard.go_to_next_page()

            options = wizard.options_page
            assert [
                options.table.item(row, 0).data(QC.Qt.UserRole)
                for row in range(options.table.rowCount())
            ] == ["processing", "analysis", "file_format", "custom_dialog"]
            options.table.item(2, 4).setCheckState(QC.Qt.Unchecked)
            assert not options.is_valid()
            options.table.item(2, 5).setCheckState(QC.Qt.Checked)
            options.table.item(3, 4).setCheckState(QC.Qt.Unchecked)
            assert not options.is_valid()
            options.table.item(3, 4).setCheckState(QC.Qt.Checked)
            assert options.options().file_format_targets == ("image",)
            assert options.options().custom_dialog_targets == ("signal",)
            wizard.go_to_previous_page()
            wizard.type_page.custom_dialog.setChecked(False)
            wizard.go_to_next_page()
            assert options.table.isRowHidden(3)
            wizard.go_to_previous_page()
            wizard.type_page.custom_dialog.setChecked(True)
            wizard.go_to_next_page()
            assert not options.table.isRowHidden(3)
            assert options.options().custom_dialog_targets == ("signal",)
            options.table.cellWidget(3, 6).click()
            assert not wizard.type_page.custom_dialog.isChecked()
            wizard.go_to_previous_page()
            wizard.type_page.custom_dialog.setChecked(True)
            wizard.go_to_next_page()
            assert options.options().custom_dialog_targets == ("signal",)
            options.table.item(0, 4).setCheckState(QC.Qt.Unchecked)
            assert not options.is_valid()
            options.table.item(0, 4).setCheckState(QC.Qt.Checked)
            options.table.item(1, 5).setCheckState(QC.Qt.Checked)
            options.table.item(1, 4).setCheckState(QC.Qt.Unchecked)
            wizard.show()
            QW.QApplication.processEvents()
            parameters = options.parameter_set_table.parentWidget()
            actions = options.table.parentWidget()
            action_help = actions.layout().itemAt(0).widget()
            for label in (options.parameter_set_help, action_help):
                assert label.height() <= label.heightForWidth(label.width())
            table_heights = (
                options.parameter_set_table.height(),
                options.table.height(),
            )
            wizard.resize(wizard.width() + 200, wizard.height() + 200)
            QW.QApplication.processEvents()
            for control in (options.kind, options.add_button):
                assert control.width() <= max(
                    control.sizeHint().width(), control.minimumSizeHint().width()
                )
            assert options.parameter_set_table.height() > table_heights[0]
            assert options.table.height() > table_heights[1]
            wizard.resize(wizard.width() - 200, wizard.height() - 200)
            wizard.hide()
            options.add_parameter_set_button.click()
            options.add_parameter_set_button.click()
            assert options._parameter_set_names() == (
                "PluginParameters",
                "PluginParameters2",
            )
            assert "not assigned to an action" in options.error.text()
            assert options.options().parameter_sets == ()
            for _ in range(6):
                options.add_parameter_set_button.click()
            wizard.show()
            QW.QApplication.processEvents()
            assert options.scroll.horizontalScrollBar().maximum() == 0
            assert options.scroll.verticalScrollBar().maximum() == 0
            assert (
                options.table.visualItemRect(options.table.item(3, 0)).bottom()
                < options.table.viewport().height()
            )
            assert parameters.y() < actions.y()
            wizard.resize(wizard.width(), wizard.minimumSizeHint().height())
            QW.QApplication.processEvents()
            assert options.scroll.verticalScrollBar().maximum() > 0
            options.scroll.ensureWidgetVisible(actions)
            QW.QApplication.processEvents()
            parameter_table = options.parameter_set_table
            scrollbar = parameter_table.verticalScrollBar()
            assert scrollbar.maximum() > 0
            header = parameter_table.horizontalHeader()
            header_position = header.pos()
            scrollbar.setValue(scrollbar.maximum())
            QW.QApplication.processEvents()
            assert header.pos() == header_position
            assert (
                parameter_table.visualItemRect(parameter_table.item(7, 0)).bottom()
                < parameter_table.viewport().height()
            )
            wizard.hide()
            for row in reversed(range(2, 8)):
                options.parameter_set_table.cellWidget(row, 1).click()
            options.table.cellWidget(0, 3).setCurrentIndex(
                options.table.cellWidget(0, 3).findData("PluginParameters")
            )
            options.table.cellWidget(1, 3).setCurrentIndex(
                options.table.cellWidget(1, 3).findData("PluginParameters2")
            )
            assert not options.error.text()
            wizard.go_to_previous_page()
            wizard.type_page.analysis.setChecked(False)
            wizard.go_to_next_page()
            assert options.table.isRowHidden(1)
            assert options.options().parameter_sets == ("PluginParameters",)
            assert "PluginParameters2" in options.error.text()
            processing_params = options.table.cellWidget(0, 3)
            processing_params.setCurrentIndex(
                processing_params.findData("PluginParameters2")
            )
            assert "PluginParameters2" not in options.error.text()
            processing_params.setCurrentIndex(
                processing_params.findData("PluginParameters")
            )
            wizard.go_to_previous_page()
            wizard.type_page.analysis.setChecked(True)
            wizard.go_to_next_page()
            assert options.table.cellWidget(1, 3).currentData() == "PluginParameters2"
            assert not options.error.text()

            parameter_set_item = options.parameter_set_table.item(1, 0)
            parameter_set_item.setText("AnalysisParameters")
            assert options.table.cellWidget(1, 3).currentData() == "AnalysisParameters"
            parameter_set_item.setText("PluginParameters2")
            assert options.table.cellWidget(1, 3).currentData() == "PluginParameters2"
            options.parameter_set_table.cellWidget(1, 1).click()
            assert options.table.cellWidget(1, 3).currentData() is None
            options.add_parameter_set_button.click()
            options.table.cellWidget(1, 3).setCurrentIndex(
                options.table.cellWidget(1, 3).findData("PluginParameters2")
            )
            assert not options.error.text()
            options.table.item(0, 1).setText("not valid")
            assert not options.is_valid()
            options.table.item(0, 1).setText("process")
            options.table.item(0, 2).setText("Custom processing")
            options.add_button.click()
            assert options.table.item(2, 1).text() == "process_2"
            options.add_button.click()
            assert options.table.item(3, 1).text() == "process_3"
            options.table.selectRow(0)
            options.table.cellWidget(2, 6).click()
            assert options.table.item(2, 1).text() == "process_3"
            options.table.cellWidget(2, 6).click()
            assert options.table.rowCount() == 4
            assert options.is_valid()
            options.table.cellWidget(1, 6).click()
            assert options.kind.itemText(1) in options.error.text()
            assert options.is_valid()
            options.kind.setCurrentIndex(1)
            options.add_button.click()
            options.table.item(1, 5).setCheckState(QC.Qt.Checked)
            options.table.item(1, 4).setCheckState(QC.Qt.Unchecked)
            options.table.cellWidget(1, 3).setCurrentIndex(
                options.table.cellWidget(1, 3).findData("PluginParameters2")
            )
            assert not options.error.text()
            wizard.go_to_previous_page()
            for checkbox in action_types:
                checkbox.setChecked(False)
            wizard.go_to_next_page()
            assert options.options().actions == ()
            wizard.destination_page.directory.setText(str(tmp_path))
            assert wizard.destination_page.project().capabilities == ("io",)
            wizard.go_to_previous_page()
            for checkbox in action_types:
                checkbox.setChecked(True)
            wizard.go_to_next_page()
            wizard.go_to_next_page()

            destination = wizard.destination_page
            destination.directory.setText(str(tmp_path))
            assert destination.filename_prefix.text() == "datalab_"
            assert destination.filename.text() == "wizard_example.py"
            destination.filename.selectAll()
            QT.QTest.keyClick(destination.filename, QC.Qt.Key_Backspace)
            assert not destination.is_valid()
            assert destination.filename_prefix.text() == "datalab_"
            QT.QTest.keyClicks(destination.filename, "wizard_example.py")
            assert destination.project().package == "datalab_wizard_example"
            assert str(tmp_path / "datalab_wizard_example.py") in (
                destination.summary.text()
            )
            assert "Parameters: Yes" in destination.summary.text()
            duplicate = SimpleNamespace(
                PLUGIN_INFO=SimpleNamespace(name="Wizard Example"),
                get_plugin_id=lambda: "org.example.other",
                __module__="datalab_other",
            )
            with monkeypatch.context() as patch:
                patch.setattr(PluginRegistry, "get_plugin_classes", lambda: [duplicate])
                destination.update_validity()
                assert not destination.is_valid()
                duplicate.PLUGIN_INFO.name = None
                destination.update_validity()
                assert destination.is_valid()
            destination.update_validity()
            assert destination.is_valid()

            def fail_to_write(*args):
                raise PermissionError("Access denied")

            with monkeypatch.context() as patch:
                patch.setattr(
                    "datalab.gui.plugins.creation.create_single_file_plugin",
                    fail_to_write,
                )
                wizard.accept()
                assert destination.is_valid()
                assert destination.error.text() == "Access denied"
                assert not destination.error_frame.isHidden()

            path = tmp_path / "datalab_wizard_example.py"
            path.write_text("Existing file", encoding="utf-8")
            destination.update_validity()
            assert not destination.error_frame.isHidden()
            assert "File already exists:" in destination.error.text()
            assert not wizard._finish_btn.isEnabled()
            wizard.accept()
            assert path.read_text(encoding="utf-8") == "Existing file"
            assert not destination.is_valid()
            path.unlink()
            destination.update_validity()
            assert destination.error_frame.isHidden()
            assert wizard._finish_btn.isEnabled()
            wizard._finish_btn.click()
            assert wizard.created_path == path
            source = path.read_text(encoding="utf-8")
            assert "class PluginParameters" in source
            assert "class PluginDialog" in source
            assert "class PluginImageFormat" in source
            assert "def compute_signal_process" in source
            assert "def compute_image_process" not in source
            assert "def compute_image_analyze" in source
            assert "def compute_signal_analyze" not in source
            assert "Custom processing" in source
            assert 'PLUGIN_AUTHOR = "Alice"' in source

            win.set_plugins_enabled(False)
            assert not win.new_plugin_action.isEnabled()


def test_plugin_creation_parameter_rename_updates_action_combos() -> None:
    """Renaming a parameter set preserves and updates the action selectors."""
    with datalab_test_app_context(console=False, exec_loop=False) as win:
        wizard = PluginCreationWizard(win)
        wizard.identity_page.name.setText("Wizard Example")
        wizard.go_to_next_page()
        wizard.go_to_next_page()
        options = wizard.options_page
        options.add_button.click()
        options.add_button.click()
        options.add_parameter_set_button.click()
        combos = [options.table.cellWidget(row, 3) for row in range(3)]
        for combo in combos[:2]:
            combo.setCurrentIndex(combo.findData("PluginParameters"))

        wizard.show()
        QW.QApplication.processEvents()
        table = options.parameter_set_table
        table.editItem(table.item(0, 0))
        QW.QApplication.processEvents()
        editor = table.findChild(QW.QLineEdit)
        assert editor is not None
        editor.selectAll()
        QT.QTest.keyClicks(editor, "NewParameters")
        QT.QTest.mouseClick(combos[0], QC.Qt.LeftButton)
        QW.QApplication.processEvents()
        assert options.table.cellWidget(0, 3) is combos[0]
        assert [combo.currentData() for combo in combos] == ["NewParameters"] * 2 + [
            None
        ]
        assert combos[2].findData("NewParameters") >= 0
        assert combos[0].view().isVisible()
        wizard.close()


def test_plugin_creation_action_type_fits_after_type_change() -> None:
    """The action selector fits its contents after returning to the type page."""
    with datalab_test_app_context(console=False, exec_loop=False) as win:
        wizard = PluginCreationWizard(win)
        wizard.identity_page.name.setText("Wizard Example")
        wizard.go_to_next_page()
        wizard.go_to_next_page()
        wizard.show()
        QW.QApplication.processEvents()
        wizard.go_to_previous_page()
        wizard.type_page.processing.setChecked(True)
        wizard.go_to_next_page()
        QW.QApplication.processEvents()
        combo = wizard.options_page.kind
        style_option = QW.QStyleOptionComboBox()
        combo.initStyleOption(style_option)
        text_rect = combo.style().subControlRect(
            QW.QStyle.CC_ComboBox, style_option, QW.QStyle.SC_ComboBoxEditField, combo
        )
        assert text_rect.width() >= combo.fontMetrics().horizontalAdvance(
            combo.currentText()
        )
        wizard.close()


def test_plugin_creation_rejects_module_collisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Module collisions prevent creation without importing the conflicting code."""
    installed = tmp_path / "installed"
    installed.mkdir()
    installed_module = installed / "datalab_collision_installed.py"
    installed_module.write_text("raise RuntimeError('imported')", encoding="utf-8")
    monkeypatch.syspath_prepend(str(installed))

    extra = tmp_path / "extra"
    package = extra / "src" / "datalab_collision_extra"
    package.mkdir(parents=True)
    package_init = package / "__init__.py"
    package_init.write_text("raise RuntimeError('imported')", encoding="utf-8")

    destination_folder = tmp_path / "destination"
    destination_folder.mkdir()
    destination_package = destination_folder / "datalab_collision_destination"
    destination_package.mkdir()
    (destination_package / "__init__.py").write_text(
        "raise RuntimeError('imported')", encoding="utf-8"
    )
    loaded_name = "datalab_collision_loaded"
    monkeypatch.setitem(sys.modules, loaded_name, ModuleType(loaded_name))

    with (
        Conf.plugins_path_list.context([str(extra)]),
        enabled_plugins_context(),
        datalab_test_app_context(console=False, exec_loop=False) as win,
    ):
        monkeypatch.setattr(PluginRegistry, "get_plugin_classes", lambda: [])
        wizard = PluginCreationWizard(win)
        wizard.identity_page.name.setText("Collision Test")
        wizard.go_to_next_page()
        wizard.go_to_next_page()
        wizard.go_to_next_page()
        destination = wizard.destination_page
        destination.directory.setText(str(destination_folder))
        for suffix, location in (
            ("collision_installed", installed_module),
            ("collision_extra", package_init),
            ("collision_destination", destination_package / "__init__.py"),
            ("collision_loaded", None),
        ):
            destination.filename.setText(f"{suffix}.py")
            assert not destination.is_valid()
            assert not destination.error_frame.isHidden()
            assert not wizard._finish_btn.isEnabled()
            assert f"datalab_{suffix}" in destination.error.text()
            if location is not None:
                assert str(location) in destination.error.text()
                assert f"datalab_{suffix}" not in sys.modules
            wizard.accept()
            assert wizard.created_path is None
            assert not (destination_folder / f"datalab_{suffix}.py").exists()

        destination.filename.setText("collision_free.py")
        assert destination.is_valid()
        assert destination.error_frame.isHidden()
        assert wizard._finish_btn.isEnabled()
        wizard.close()


def test_created_plugin_is_loaded_and_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """Create through the menu, configure the path, and load without restarting."""
    folder = tmp_path / "plugins"
    plugin_id = "org.example.test-plugin-wizard-e2e"
    name = "Test Plugin Wizard E2E"
    module = "datalab_test_plugin_wizard_e2e"
    calls = []
    messages = []
    deferred = False
    processing = True
    current_name = name
    monkeypatch.setattr(sys, "path", list(sys.path))
    request.addfinalizer(lambda: sys.modules.pop(module, None))
    request.addfinalizer(
        lambda: sys.modules.pop("datalab_test_plugin_wizard_shared_directory", None)
    )

    def run_wizard(wizard):
        wizard.identity_page.name.setText(current_name)
        wizard.go_to_next_page()
        if processing:
            wizard.type_page.processing.setChecked(True)
            wizard.type_page.file_format.setChecked(True)
        wizard.go_to_next_page()
        wizard.go_to_next_page()
        wizard.destination_page.directory.setText(str(folder))
        if deferred:
            wizard.destination_page.load_now.setChecked(False)
            wizard.destination_page.open_file.setChecked(False)
        wizard.accept()
        if processing and wizard.created_path is not None:
            source = wizard.created_path.read_text(encoding="utf-8")
            source = source.replace(
                'raise NotImplementedError("Implement this processing.")',
                "return src.copy()",
            )
            wizard.created_path.write_text(source, encoding="utf-8")
        return wizard.result()

    monkeypatch.setattr(PluginCreationWizard, "exec", run_wizard)
    monkeypatch.setattr("datalab.gui.main.open_local_path", calls.append)
    monkeypatch.setattr(
        QW.QMessageBox, "information", lambda *args: messages.append(args[-1])
    )
    with (
        Conf.plugins_enabled.context(True),
        Conf.plugins_enabled_list.context([]),
        Conf.plugins_path_list.context([]),
        datalab_test_app_context(console=False, exec_loop=False) as win,
    ):
        events = []

        class ExistingPlugin(PluginBase):
            """Existing plugin that must not be reloaded."""

            PLUGIN_INFO = PluginInfo(id="org.example.existing", name="Existing")

            def register_hooks(self):
                events.append("registered")

            def unregister_hooks(self):
                events.append("unregistered")

            def create_actions(self):
                with self.signalpanel.acthandler.new_menu("Existing"):
                    self.signalpanel.acthandler.new_action(
                        "Existing action", select_condition="always"
                    )

        existing = ExistingPlugin()
        existing.register(win)
        with win.signalpanel.acthandler.new_category(ActionCategory.PLUGINS):
            existing.create_actions()
        existing_menu = next(
            item
            for item in win.signalpanel.get_category_actions(ActionCategory.PLUGINS)
            if isinstance(item, QW.QMenu) and item.title() == "Existing"
        )
        existing_action = existing_menu.actions()[0]
        monkeypatch.setattr(
            win, "reload_plugins", lambda: pytest.fail("Unexpected reload")
        )
        closed_instruments = []
        close_instruments = win.close_plugin_instruments

        def track_closed_instruments():
            closed_instruments.append(True)
            close_instruments()

        monkeypatch.setattr(win, "close_plugin_instruments", track_closed_instruments)
        with monkeypatch.context() as patch:
            patch.setattr(
                win.welcomepanel,
                "refresh_application_tiles",
                lambda: pytest.fail("Existing application tiles were rebuilt"),
            )
            patch.setattr(
                win.applicationspanel,
                "refresh",
                lambda: pytest.fail("Existing application pages were rebuilt"),
            )
            win.new_plugin_action.trigger()
        path = folder / f"{module}.py"
        assert path.is_file()
        assert Conf.plugins_path_list.get() == [str(folder)]
        assert Conf.plugins_enabled_list.get() == [plugin_id]
        loaded_plugin = PluginRegistry.get_plugin(plugin_id)
        assert loaded_plugin is not None
        assert loaded_plugin.__class__.__plugin_filepath__ == str(path.resolve())
        assert any(
            fmt.__class__.__module__ == module for fmt in SignalIORegistry.get_formats()
        )
        assert PluginRegistry.get_plugin("org.example.existing") is existing
        assert existing.is_registered()
        assert events == ["registered"]
        assert not closed_instruments
        assert existing_menu.actions() == [existing_action]
        menu = next(
            item
            for item in win.signalpanel.get_category_actions(ActionCategory.PLUGINS)
            if isinstance(item, QW.QMenu) and item.title() == name
        )
        menu.aboutToShow.emit()
        assert [action.text() for action in menu.actions()] == ["Processing"]
        assert calls == [str(path)]
        assert "The plugin was loaded." in messages[-1]
        win.signalpanel.add_object(create_signal("Signal", X, X.copy()))
        before = len(win.signalpanel)
        win.signalpanel.processor.run_feature(f"{plugin_id}:signal-process")
        assert len(win.signalpanel) == before + 1
        assert np.array_equal(win.signalpanel[before + 1].y, X)

        deferred = True
        processing = False
        current_name = "Test Plugin Wizard Deferred"
        Conf.plugins_enabled_list.set(None)
        known_folder = str(folder).upper() if sys.platform == "win32" else str(folder)
        Conf.plugins_path_list.set([known_folder])
        win.new_plugin_action.trigger()
        assert (folder / "datalab_test_plugin_wizard_deferred.py").is_file()
        assert Conf.plugins_path_list.get() == [known_folder]
        assert Conf.plugins_enabled_list.get() is None
        assert len(calls) == 1
        assert "plugin directory was added" not in messages[-1]

        deferred = False
        current_name = "Test Plugin Wizard Shared Directory"
        worker = win.signalpanel.processor.worker
        assert worker is not None
        with monkeypatch.context() as patch:
            patch.setattr(
                worker, "restart_pool", lambda: pytest.fail("Unnecessary pool restart")
            )
            patch.setattr(
                win.preview_executor_cache,
                "reset",
                lambda: pytest.fail("Unnecessary preview reset"),
            )
            win.new_plugin_action.trigger()
        assert (
            PluginRegistry.get_plugin("org.example.test-plugin-wizard-shared-directory")
            is not None
        )
        assert PluginRegistry.get_plugin(plugin_id) is not None
        assert existing.is_registered()
        assert existing_menu.actions() == [existing_action]

        current_name = "Test Plugin Wizard Configuration Error"
        folder = tmp_path / "config-error"

        def fail_configuration(paths):
            raise OSError("Configuration error")

        with monkeypatch.context() as patch:
            patch.setattr("datalab.gui.main.set_user_plugin_paths", fail_configuration)
            win.new_plugin_action.trigger()
        assert (
            "Could not update the plugin configuration: Configuration error"
            in (messages[-1])
        )
        assert "The plugin was loaded." not in messages[-1]

        current_name = "Test Plugin Wizard Load Error"
        folder = tmp_path / "load-error"
        processing = True
        create_actions = win._DLMainWindow__create_plugin_actions

        def fail_after_actions(plugin):
            create_actions(plugin)
            raise RuntimeError("Action creation failed")

        with monkeypatch.context() as patch:
            patch.setattr(
                win, "_DLMainWindow__create_plugin_actions", fail_after_actions
            )
            win.new_plugin_action.trigger()
        assert "The plugin could not be loaded." in messages[-1]
        assert "Action creation failed" in messages[-1]
        assert (
            PluginRegistry.get_plugin("org.example.test-plugin-wizard-load-error")
            is None
        )
        assert "datalab_test_plugin_wizard_load_error" not in sys.modules
        assert not any(
            cls.__module__ == "datalab_test_plugin_wizard_load_error"
            for cls in PluginRegistry.get_plugin_classes()
        )
        assert not any(
            fmt.__class__.__module__ == "datalab_test_plugin_wizard_load_error"
            for fmt in SignalIORegistry.get_formats()
        )
        assert (
            "org.example.test-plugin-wizard-load-error:signal-process"
            not in win.signalpanel.processor.computing_registry
        )
        assert existing.is_registered()
        assert events == ["registered"]
        assert existing_menu.actions() == [existing_action]
        assert not any(
            isinstance(item, QW.QMenu) and item.title() == current_name
            for item in win.signalpanel.get_category_actions(ActionCategory.PLUGINS)
        )

        current_name = "Test Plugin Wizard Busy"
        folder = tmp_path / "busy"
        processing = False
        worker = win.signalpanel.processor.worker
        assert worker is not None
        with monkeypatch.context() as patch:
            patch.setattr(worker.state_machine, "_current_state", WorkerState.RUNNING)
            patch.setattr(
                worker, "restart_pool", lambda: pytest.fail("Computation interrupted")
            )
            win.new_plugin_action.trigger()
        assert (folder / "datalab_test_plugin_wizard_busy.py").is_file()
        assert "computation is running" in messages[-1]
        assert "datalab_test_plugin_wizard_busy" not in sys.modules
        assert PluginRegistry.get_plugin("org.example.test-plugin-wizard-busy") is None
        assert existing.is_registered()
        assert not closed_instruments

        current_name = "Test Plugin Wizard Late Collision"
        folder = tmp_path / "late-collision"
        shadow_folder = tmp_path / "shadow"
        shadow_folder.mkdir()
        shadow_name = "datalab_test_plugin_wizard_late_collision"
        (shadow_folder / f"{shadow_name}.py").write_text(
            "raise RuntimeError('Shadow module imported')", encoding="utf-8"
        )

        def run_wizard_with_late_collision(wizard):
            result = run_wizard(wizard)
            sys.path.insert(0, str(shadow_folder))
            return result

        with monkeypatch.context() as patch:
            patch.setattr(PluginCreationWizard, "exec", run_wizard_with_late_collision)
            win.new_plugin_action.trigger()
        assert "does not resolve to" in messages[-1]
        assert shadow_name not in sys.modules
        assert (
            PluginRegistry.get_plugin("org.example.test-plugin-wizard-late-collision")
            is None
        )
        assert existing.is_registered()
        assert existing_menu.actions() == [existing_action]


if __name__ == "__main__":
    test_single_file_plugin_in_datalab()

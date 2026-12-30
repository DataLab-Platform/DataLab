# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""Wizard for creating a single-file plugin."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
from pathlib import Path
from typing import Literal

from guidata.configtools import get_icon
from qtpy import QtCore as QC
from qtpy import QtWidgets as QW
from sigimax.widgets.wizard import Wizard, WizardPage

from datalab.config import _
from datalab.gui.plugins import constants
from datalab.plugins import PluginRegistry, get_plugin_search_paths
from datalab.plugins.generator import (
    PLUGIN_MODULE_PREFIX,
    PluginProject,
    SingleFileAction,
    SingleFileOptions,
    create_single_file_plugin,
    default_single_file_module_name,
    default_single_file_plugin_id,
    get_default_plugin_folder,
)


class IdentityPage(WizardPage):
    """Plugin identity."""

    def __init__(self) -> None:
        super().__init__()
        self.set_title(_("Plugin identity"))
        introduction = QW.QLabel(constants.PLUGIN_IDENTITY_DESCRIPTION, self)
        introduction.setWordWrap(True)
        self.add_to_layout(introduction)
        self.name = QW.QLineEdit(self)
        self.description = QW.QLineEdit(self)
        self.author = QW.QLineEdit(self)
        self.version = QW.QLineEdit("0.1.0", self)
        self.error = QW.QLabel(self)
        self.error.setWordWrap(True)
        form = QW.QFormLayout()
        form.addRow(_("Name:"), self.name)
        form.addRow(_("Description:"), self.description)
        form.addRow(_("Author:"), self.author)
        form.addRow(_("Version:"), self.version)
        self.add_to_layout(form)
        self.add_to_layout(self.error)
        self.add_stretch()
        for field in (self.name, self.description, self.author, self.version):
            field.textChanged.connect(self.update_validity)
        self.set_valid(False)

    def project(
        self,
        destination: Path,
        module: str,
        capabilities: tuple[str, ...] = ("processing",),
    ) -> PluginProject:
        """Build the generator identity from the form."""
        return PluginProject(
            destination=destination,
            name=self.name.text().strip(),
            package=module,
            plugin_id=default_single_file_plugin_id(module),
            description=self.description.text().strip(),
            capabilities=capabilities,
        )

    def update_validity(self) -> None:
        """Validate identity using the generator's contracts."""
        try:
            module = default_single_file_module_name(self.name.text().strip())
            self.project(Path("."), module)
            SingleFileOptions(
                targets=("signal",),
                actions=(SingleFileAction("run", "Run"),),
                author=self.author.text().strip(),
                version=self.version.text().strip(),
            )
        except ValueError as exc:
            self.error.setText(str(exc))
            self.set_valid(False)
        else:
            self.error.clear()
            self.set_valid(True)


class TypePage(WizardPage):
    """Choose one or more plugin capabilities."""

    def __init__(self) -> None:
        super().__init__()
        self.set_title(_("Plugin type"))
        introduction = QW.QLabel(constants.PLUGIN_TYPE_DESCRIPTION, self)
        introduction.setWordWrap(True)
        self.add_to_layout(introduction)
        self.action = QW.QCheckBox(_("Empty plugin (menu actions)"), self)
        self.processing = QW.QCheckBox(_("Processing"), self)
        self.analysis = QW.QCheckBox(_("Analysis"), self)
        self.file_format = QW.QCheckBox(_("File format"), self)
        self.action.setChecked(True)
        for checkbox, description in (
            (self.action, constants.EMPTY_PLUGIN_DESCRIPTION),
            (self.processing, constants.PROCESSING_DESCRIPTION),
            (self.analysis, constants.ANALYSIS_DESCRIPTION),
            (self.file_format, constants.FILE_FORMAT_DESCRIPTION),
        ):
            self.add_to_layout(checkbox)
            help_label = QW.QLabel(description, self)
            help_label.setWordWrap(True)
            help_label.setIndent(24)
            self.add_to_layout(help_label)
            checkbox.toggled.connect(self.update_validity)
        self.action.toggled.connect(self._select_empty)
        for checkbox in (self.processing, self.analysis, self.file_format):
            checkbox.toggled.connect(self._select_capability)
        self.custom_dialog = QW.QCheckBox(_("Add a custom dialog"), self)
        self.add_to_layout(self.custom_dialog)
        dialog_help = QW.QLabel(constants.CUSTOM_DIALOG_DESCRIPTION, self)
        dialog_help.setWordWrap(True)
        self.add_to_layout(dialog_help)
        self.add_stretch()
        self.update_validity()

    def _select_empty(self, checked: bool) -> None:
        if checked:
            for checkbox in (self.processing, self.analysis, self.file_format):
                checkbox.setChecked(False)

    def _select_capability(self, checked: bool) -> None:
        if checked:
            self.action.setChecked(False)

    def kinds(self) -> tuple[Literal["action", "processing", "analysis"], ...]:
        """Return selected action kinds."""
        return tuple(
            kind
            for kind, checkbox in (
                ("action", self.action),
                ("processing", self.processing),
                ("analysis", self.analysis),
            )
            if checkbox.isChecked()
        )

    def update_validity(self) -> None:
        """Require at least one capability."""
        self.set_valid(bool(self.kinds()) or self.file_format.isChecked())


class OptionsPage(WizardPage):
    """Select targets and edit the list of generated actions."""

    def __init__(self, identity: IdentityPage, types: TypePage) -> None:
        super().__init__()
        self.identity = identity
        self.types = types
        self.set_title(_("Plugin options"))
        self.scroll = QW.QScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QW.QFrame.NoFrame)
        content = QW.QWidget(self.scroll)
        content_layout = QW.QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        self.scroll.setWidget(content)
        self.add_to_layout(self.scroll)

        action_group = QW.QGroupBox(_("Actions"), content)
        action_layout = QW.QVBoxLayout(action_group)
        action_help = QW.QLabel(constants.ACTIONS_DESCRIPTION, action_group)
        action_help.setWordWrap(True)
        action_help.setSizePolicy(QW.QSizePolicy.Preferred, QW.QSizePolicy.Maximum)
        action_layout.addWidget(action_help)
        self.table = QW.QTableWidget(0, 7, action_group)
        self.table.setMinimumHeight(165)
        self.table.setSizePolicy(QW.QSizePolicy.Expanding, QW.QSizePolicy.Ignored)
        self.table.setHorizontalHeaderLabels(
            [
                _("Type"),
                _("Method"),
                _("Label"),
                _("Parameter set"),
                _("Signal"),
                _("Image"),
                "",
            ]
        )
        self.table.horizontalHeader().setSectionResizeMode(QW.QHeaderView.Stretch)
        for column in (4, 5, 6):
            self.table.horizontalHeader().setSectionResizeMode(
                column, QW.QHeaderView.ResizeToContents
            )
        self.table.setSelectionBehavior(QW.QAbstractItemView.SelectRows)
        action_layout.addWidget(self.table, 1)
        self.kind = QW.QComboBox(action_group)
        self.kind.setSizeAdjustPolicy(QW.QComboBox.AdjustToContents)
        self.add_button = QW.QPushButton(_("Add action"), action_group)
        buttons = QW.QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(self.kind)
        buttons.addWidget(self.add_button)
        action_layout.addLayout(buttons)
        parameter_group = QW.QGroupBox(_("Parameter sets"), content)
        parameter_group_layout = QW.QVBoxLayout(parameter_group)
        self.parameter_set_table = QW.QTableWidget(0, 2, parameter_group)
        self.parameter_set_table.setMinimumHeight(80)
        self.parameter_set_table.setSizePolicy(
            QW.QSizePolicy.Expanding, QW.QSizePolicy.Ignored
        )
        self.parameter_set_table.setHorizontalHeaderLabels([_("Name"), ""])
        self.parameter_set_table.horizontalHeader().setSectionResizeMode(
            0, QW.QHeaderView.Stretch
        )
        self.parameter_set_table.horizontalHeader().setSectionResizeMode(
            1, QW.QHeaderView.ResizeToContents
        )
        self.parameter_set_table.verticalHeader().hide()
        self.parameter_set_table.setSelectionBehavior(QW.QAbstractItemView.SelectRows)
        parameter_group_layout.addWidget(self.parameter_set_table, 1)

        parameter_buttons = QW.QHBoxLayout()
        parameter_buttons.addStretch()
        self.add_parameter_set_button = QW.QPushButton(
            _("Add parameter set"), parameter_group
        )
        parameter_buttons.addWidget(self.add_parameter_set_button)
        parameter_group_layout.addLayout(parameter_buttons)
        self.parameter_set_help = QW.QLabel(
            constants.PARAMETER_SETS_DESCRIPTION, parameter_group
        )
        self.parameter_set_help.setWordWrap(True)
        self.parameter_set_help.setSizePolicy(
            QW.QSizePolicy.Preferred, QW.QSizePolicy.Maximum
        )
        parameter_group_layout.addWidget(self.parameter_set_help)
        self.error = QW.QLabel(self)
        self.error.setWordWrap(True)
        content_layout.addWidget(parameter_group, 1)
        content_layout.addWidget(action_group, 1)
        self.add_to_layout(self.error)
        self._initialized_kinds: set[str] = set()
        self.add_button.clicked.connect(self.add_action)
        self.add_parameter_set_button.clicked.connect(self.add_parameter_set)
        self.parameter_set_table.itemChanged.connect(self._rename_parameter_set)
        self.table.itemChanged.connect(self.update_validity)
        self._parameter_set_edit_error: str | None = None

    def initialize_page(self) -> None:
        """Show actions of selected types, preserving temporarily hidden rows."""
        action_kinds = self.types.kinds()
        selected: list[str] = list(action_kinds)
        if self.types.file_format.isChecked():
            selected.append("file_format")
        if self.types.custom_dialog.isChecked():
            selected.append("custom_dialog")
        labels = {
            "action": _("Action"),
            "processing": _("Processing"),
            "analysis": _("Analysis"),
            "file_format": _("File format"),
            "custom_dialog": _("Custom dialog"),
        }
        self.kind.clear()
        for kind in action_kinds:
            self.kind.addItem(labels[kind], kind)
        for kind in selected:
            if kind not in self._initialized_kinds:
                self._append_action(kind, labels[kind])
                self._initialized_kinds.add(kind)
        self.add_button.setEnabled(bool(action_kinds))
        for row in range(self.table.rowCount()):
            kind = self.table.item(row, 0).data(QC.Qt.UserRole)
            self.table.setRowHidden(row, kind not in selected)
        self.update_validity()
        super().initialize_page()

    def _append_action(self, kind: str, label: str) -> None:
        names = {
            self.table.item(row, 1).text()
            for row in range(self.table.rowCount())
            if self.table.item(row, 1) is not None
        }
        base = {"action": "run", "processing": "process", "analysis": "analyze"}.get(
            kind
        )
        name = base or ""
        if base is not None:
            number = 2
            while name in names:
                name = f"{base}_{number}"
                number += 1
        row = self.table.rowCount()
        if base is not None:
            for index in range(row):
                if self.table.item(index, 0).data(QC.Qt.UserRole) in (
                    "file_format",
                    "custom_dialog",
                ):
                    row = index
                    break
        self.table.insertRow(row)
        type_item = QW.QTableWidgetItem(label)
        type_item.setData(QC.Qt.UserRole, kind)
        type_item.setFlags(type_item.flags() & ~QC.Qt.ItemIsEditable)
        self.table.setItem(row, 0, type_item)
        if base is not None:
            self.table.setItem(row, 1, QW.QTableWidgetItem(name))
            self.table.setItem(row, 2, QW.QTableWidgetItem(label))
            self._set_action_parameter_combo(row)
        else:
            for column in (1, 2, 3):
                item = QW.QTableWidgetItem()
                item.setFlags(QC.Qt.NoItemFlags)
                self.table.setItem(row, column, item)
        for column in (4, 5):
            item = QW.QTableWidgetItem()
            item.setFlags(QC.Qt.ItemIsEnabled | QC.Qt.ItemIsUserCheckable)
            item.setCheckState(QC.Qt.Checked if column == 4 else QC.Qt.Unchecked)
            self.table.setItem(row, column, item)
        button = QW.QToolButton(self.table)
        button.setIcon(get_icon("annotations_delete.svg"))
        button.setToolTip(_("Remove action"))
        button.setAccessibleName(_("Remove action"))
        button.setAutoRaise(True)
        button.clicked.connect(
            lambda _checked=False, target=button: self.remove_action(target)
        )
        self.table.setCellWidget(row, 6, button)
        self.update_validity()

    def _parameter_set_names(self) -> tuple[str, ...]:
        """Return the names of all parameter sets in the assistant."""
        return tuple(
            self.parameter_set_table.item(row, 0).text()
            for row in range(self.parameter_set_table.rowCount())
            if self.parameter_set_table.item(row, 0) is not None
        )

    def add_parameter_set(self) -> None:
        """Add a uniquely named parameter-set class."""
        names = set(self._parameter_set_names())
        name = "PluginParameters"
        number = 2
        while name in names:
            name = f"PluginParameters{number}"
            number += 1
        row = self.parameter_set_table.rowCount()
        self.parameter_set_table.insertRow(row)
        item = QW.QTableWidgetItem(name)
        item.setData(QC.Qt.UserRole, name)
        self.parameter_set_table.setItem(row, 0, item)
        self._set_parameter_set_delete_button(row)
        self._refresh_action_parameter_combos()

    def _set_parameter_set_delete_button(self, row: int) -> None:
        """Add a delete-icon button to a parameter-set row."""
        button = QW.QToolButton(self.parameter_set_table)
        button.setIcon(get_icon("annotations_delete.svg"))
        button.setToolTip(_("Remove parameter set"))
        button.setAccessibleName(_("Remove parameter set"))
        button.setAutoRaise(True)
        button.clicked.connect(
            lambda _checked=False, target=button: self.remove_parameter_set(target)
        )
        self.parameter_set_table.setCellWidget(row, 1, button)

    def remove_parameter_set(self, button: QW.QToolButton) -> None:
        """Remove the button's set and clear its action associations."""
        for row in range(self.parameter_set_table.rowCount()):
            if self.parameter_set_table.cellWidget(row, 1) is button:
                self.parameter_set_table.removeRow(row)
                self._parameter_set_edit_error = self._validate_parameter_set_names()
                self._refresh_action_parameter_combos()
                return

    def _validate_parameter_set_names(self) -> str | None:
        """Return an error for invalid or duplicate parameter-set names."""
        names = self._parameter_set_names()
        if len(set(names)) != len(names):
            return _("Parameter set names must be unique")
        for name in names:
            try:
                SingleFileOptions(
                    targets=("signal",),
                    actions=(SingleFileAction("run", "Run", parameter_set=name),),
                    parameter_sets=(name,),
                )
            except ValueError as exc:
                return str(exc)
        return None

    def _rename_parameter_set(self, item: QW.QTableWidgetItem) -> None:
        """Rename a set and update all action selectors that use it."""
        old_name = item.data(QC.Qt.UserRole)
        new_name = item.text()
        if new_name == old_name:
            self._parameter_set_edit_error = self._validate_parameter_set_names()
            if self._parameter_set_edit_error is None:
                self.update_validity()
            else:
                self.error.setText(self._parameter_set_edit_error)
                self.set_valid(False)
            return
        self._parameter_set_edit_error = self._validate_parameter_set_names()
        if self._parameter_set_edit_error is None:
            was_blocked = self.parameter_set_table.blockSignals(True)
            item.setData(QC.Qt.UserRole, new_name)
            self.parameter_set_table.blockSignals(was_blocked)
            self._refresh_action_parameter_combos((old_name, new_name))
            return
        self.error.setText(self._parameter_set_edit_error)
        self.set_valid(False)

    def _set_action_parameter_combo(
        self, row: int, selected: str | None = None
    ) -> None:
        """Create or update an action's parameter-set selector."""
        combo = self.table.cellWidget(row, 3)
        if combo is None:
            combo = QW.QComboBox(self.table)
            combo.currentIndexChanged.connect(self.update_validity)
            self.table.setCellWidget(row, 3, combo)
        was_blocked = combo.blockSignals(True)
        combo.clear()
        combo.addItem(_("None"), None)
        for name in self._parameter_set_names():
            combo.addItem(name, name)
        index = combo.findData(selected)
        combo.setCurrentIndex(max(index, 0))
        combo.blockSignals(was_blocked)

    def _refresh_action_parameter_combos(
        self, renamed: tuple[str, str] | None = None
    ) -> None:
        """Refresh parameter-set choices without losing valid associations."""
        parameter_set_names = self._parameter_set_names()
        for row in range(self.table.rowCount()):
            if self.table.item(row, 0).data(QC.Qt.UserRole) in (
                "file_format",
                "custom_dialog",
            ):
                continue
            old_combo = self.table.cellWidget(row, 3)
            selected = old_combo.currentData() if old_combo is not None else None
            if renamed is not None and selected == renamed[0]:
                selected = renamed[1]
            if selected not in parameter_set_names:
                selected = None
            self._set_action_parameter_combo(row, selected)
        self.update_validity()

    def add_action(self) -> None:
        """Add an action of the selected type."""
        if self.kind.currentIndex() >= 0:
            self._append_action(self.kind.currentData(), self.kind.currentText())

    def remove_action(self, button: QW.QToolButton) -> None:
        """Remove the action corresponding to the button."""
        for row in range(self.table.rowCount()):
            if self.table.cellWidget(row, 6) is button and not self.table.isRowHidden(
                row
            ):
                kind = self.table.item(row, 0).data(QC.Qt.UserRole)
                self.table.removeRow(row)
                if kind in ("file_format", "custom_dialog"):
                    self._initialized_kinds.discard(kind)
                    checkbox = (
                        self.types.file_format
                        if kind == "file_format"
                        else self.types.custom_dialog
                    )
                    checkbox.setChecked(False)
                self.update_validity()
                return

    def options(self) -> SingleFileOptions:
        """Build the generator options from the selected rows."""
        actions = []
        format_targets = None
        dialog_targets = None
        for row in range(self.table.rowCount()):
            type_item = self.table.item(row, 0)
            if type_item is None:
                raise ValueError(_("Complete the action details."))
            kind = type_item.data(QC.Qt.UserRole)
            selected = (
                kind in self.types.kinds()
                or (kind == "file_format" and self.types.file_format.isChecked())
                or (kind == "custom_dialog" and self.types.custom_dialog.isChecked())
            )
            if selected:
                name = self.table.item(row, 1)
                label = self.table.item(row, 2)
                parameter_combo = self.table.cellWidget(row, 3)
                target_items = (self.table.item(row, 4), self.table.item(row, 5))
                if any(item is None for item in target_items):
                    raise ValueError(_("Complete the action details."))
                action_targets = tuple(
                    target
                    for target, item in zip(("signal", "image"), target_items)
                    if item.checkState() == QC.Qt.Checked
                )
                if not action_targets:
                    raise ValueError(_("Select at least one valid object kind"))
                if kind == "file_format":
                    format_targets = action_targets
                    continue
                if kind == "custom_dialog":
                    dialog_targets = action_targets
                    continue
                if name is None or label is None or parameter_combo is None:
                    raise ValueError(_("Complete the action details."))
                actions.append(
                    SingleFileAction(
                        name.text(),
                        label.text(),
                        kind,
                        parameter_combo.currentData(),
                        action_targets,
                    )
                )
        selected_targets = {
            target
            for target_set in (
                *(action.targets for action in actions),
                format_targets,
                dialog_targets,
            )
            if target_set is not None
            for target in target_set
        }
        used_parameter_sets = {
            action.parameter_set for action in actions if action.parameter_set
        }
        return SingleFileOptions(
            targets=tuple(
                target for target in ("signal", "image") if target in selected_targets
            ),
            actions=tuple(actions),
            author=self.identity.author.text().strip(),
            version=self.identity.version.text().strip(),
            custom_dialog=dialog_targets is not None,
            file_format=format_targets is not None,
            file_format_targets=format_targets,
            custom_dialog_targets=dialog_targets,
            parameter_sets=tuple(
                name
                for name in self._parameter_set_names()
                if name in used_parameter_sets
            ),
        )

    def update_validity(self) -> None:
        """Validate targets and action definitions, warn about types left empty."""
        if self._parameter_set_edit_error:
            self.error.setText(self._parameter_set_edit_error)
            self.set_valid(False)
            return
        try:
            options = self.options()
        except ValueError as exc:
            self.error.setText(str(exc))
            self.set_valid(False)
        else:
            used_kinds = {action.kind for action in options.actions}
            empty_types = [
                self.kind.itemText(index)
                for index in range(self.kind.count())
                if self.kind.itemData(index) not in used_kinds
            ]
            unused_parameter_sets = [
                name
                for name in self._parameter_set_names()
                if name not in options.parameter_sets
            ]
            warnings = []
            if empty_types:
                warnings.append(
                    _("Warning: no action left for these types: %s")
                    % ", ".join(empty_types)
                )
            if unused_parameter_sets:
                warnings.append(
                    _("Warning: parameter sets not assigned to an action: %s")
                    % ", ".join(unused_parameter_sets)
                )
            self.error.setText("\n".join(warnings))
            self.set_valid(True)


class DestinationPage(WizardPage):
    """Choose a filename and check for collisions."""

    def __init__(self, identity: IdentityPage, options: OptionsPage) -> None:
        super().__init__()
        self.identity = identity
        self.options_page = options
        self.set_title(_("Destination and summary"))
        self.directory = QW.QLineEdit(str(get_default_plugin_folder()), self)
        browse = QW.QPushButton(_("Browse..."), self)
        directory_row = QW.QHBoxLayout()
        directory_row.addWidget(self.directory)
        directory_row.addWidget(browse)
        self.filename_prefix = QW.QLabel(PLUGIN_MODULE_PREFIX, self)
        self.filename = QW.QLineEdit(self)
        filename_row = QW.QHBoxLayout()
        filename_row.setSpacing(0)
        filename_row.addWidget(self.filename_prefix)
        filename_row.addWidget(self.filename)
        self.summary = QW.QLabel(self)
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(QC.Qt.PlainText)
        self.error_frame = QW.QFrame(self)
        self.error_frame.setFrameShape(QW.QFrame.StyledPanel)
        error_layout = QW.QHBoxLayout(self.error_frame)
        icon = QW.QLabel(self.error_frame)
        icon.setPixmap(
            self.style().standardIcon(QW.QStyle.SP_MessageBoxWarning).pixmap(24)
        )
        icon.setAlignment(QC.Qt.AlignTop)
        error_layout.addWidget(icon)
        self.error = QW.QLabel(self.error_frame)
        self.error.setWordWrap(True)
        self.error.setTextFormat(QC.Qt.PlainText)
        font = self.error.font()
        font.setBold(True)
        self.error.setFont(font)
        error_layout.addWidget(self.error, 1)
        self.error_frame.hide()
        self.load_now = QW.QCheckBox(_("Load plugin now"), self)
        self.load_now.setChecked(True)
        self.open_file = QW.QCheckBox(_("Open file"), self)
        self.open_file.setChecked(True)
        form = QW.QFormLayout()
        form.addRow(_("Directory:"), directory_row)
        form.addRow(_("File name:"), filename_row)
        self.add_to_layout(form)
        self.add_to_layout(self.summary)
        self.add_to_layout(self.error_frame)
        self.add_to_layout(self.load_now)
        self.add_to_layout(self.open_file)
        self.add_stretch()
        self._filename_edited = False
        self.filename.textEdited.connect(self._mark_filename_edited)
        self.filename.textChanged.connect(self.update_validity)
        self.directory.textChanged.connect(self.update_validity)
        self.identity.name.textChanged.connect(self._suggest_filename)
        browse.clicked.connect(self.browse)
        self._suggest_filename()

    def _mark_filename_edited(self) -> None:
        self._filename_edited = True

    def _suggest_filename(self) -> None:
        if self._filename_edited:
            return
        try:
            module = default_single_file_module_name(self.identity.name.text().strip())
        except ValueError:
            self.filename.clear()
        else:
            self.filename.setText(f"{module[len(PLUGIN_MODULE_PREFIX) :]}.py")

    def browse(self) -> None:
        """Choose the plugin directory."""
        directory = QW.QFileDialog.getExistingDirectory(
            self, _("Select plugin directory"), self.directory.text()
        )
        if directory:
            self.directory.setText(directory)

    def project(self) -> PluginProject:
        """Build and validate the destination and identity."""
        directory = self.directory.text().strip()
        if not directory:
            raise ValueError(_("Select a destination directory."))
        folder = Path(directory).expanduser()
        if folder.exists() and not folder.is_dir():
            raise ValueError(_("The destination is not a directory."))
        filename = PLUGIN_MODULE_PREFIX + self.filename.text().strip().removeprefix(
            PLUGIN_MODULE_PREFIX
        )
        if not filename.endswith(".py") or Path(filename).name != filename:
            raise ValueError(_("Enter a Python file name ending in .py."))
        options = self.options_page.options()
        has_computations = any(
            action.kind in ("processing", "analysis") for action in options.actions
        )
        capabilities = (
            ("io",) if options.file_format and not has_computations else ("processing",)
        )
        project = self.identity.project(folder, filename[:-3], capabilities)
        if (folder / filename).exists():
            raise ValueError(_("File already exists: %s") % (folder / filename))
        for plugin_class in PluginRegistry.get_plugin_classes():
            name = plugin_class.PLUGIN_INFO.name
            if (
                (name is not None and name.casefold() == project.name.casefold())
                or plugin_class.get_plugin_id() == project.plugin_id
                or plugin_class.__module__.partition(".")[0] == project.package
            ):
                raise ValueError(
                    _("A plugin with this name or identifier already exists.")
                )
        if project.package in sys.modules:
            module = sys.modules[project.package]
            location = getattr(module, "__file__", None)
            found = True
        else:
            spec = importlib.util.find_spec(project.package)
            if spec is None:
                spec = importlib.machinery.PathFinder.find_spec(
                    project.package, [*get_plugin_search_paths(), str(folder)]
                )
            found = spec is not None
            location = None
            if spec is not None:
                location = spec.origin
                if location is None and spec.submodule_search_locations:
                    location = next(iter(spec.submodule_search_locations), None)
        if found:
            if location:
                raise ValueError(
                    _("A Python module named %(name)s already exists at %(path)s.")
                    % {"name": project.package, "path": location}
                )
            raise ValueError(
                _("A Python module named %s already exists.") % project.package
            )
        return project

    def initialize_page(self) -> None:
        """Refresh summary and collision checks when entering the page."""
        self.update_validity()
        super().initialize_page()

    def set_error(self, message: str) -> None:
        """Display a prominent warning when the destination is invalid."""
        self.error.setText(message)
        self.error_frame.setVisible(bool(message))

    def update_validity(self) -> None:
        """Update the summary and indicate any invalid input."""
        try:
            project = self.project()
        except (OSError, ValueError) as exc:
            self.summary.clear()
            self.set_error(str(exc))
            self.set_valid(False)
        else:
            options = self.options_page.options()

            def target_names(targets: tuple[str, ...]) -> str:
                names = {"signal": _("Signal"), "image": _("Image")}
                return ", ".join(names[target] for target in targets)

            targets = target_names(options.targets)
            actions = ", ".join(
                f"{action.label} ({target_names(action.targets or options.targets)})"
                for action in options.actions
            ) or _("None")

            def yes_no(value: bool) -> str:
                return _("Yes") if value else _("No")

            self.summary.setText(
                _(
                    "Plugin: %(name)s\nFile: %(path)s\nTargets: %(targets)s\n"
                    "Actions: %(actions)s\nFile format: %(format)s\n"
                    "Parameters: %(parameters)s\nCustom dialog: %(dialog)s"
                )
                % {
                    "name": project.name,
                    "path": project.destination / f"{project.package}.py",
                    "targets": targets,
                    "actions": actions,
                    "format": (
                        target_names(options.file_format_targets or options.targets)
                        if options.file_format
                        else _("No")
                    ),
                    "parameters": yes_no(bool(options.parameter_sets)),
                    "dialog": (
                        target_names(options.custom_dialog_targets or options.targets)
                        if options.custom_dialog
                        else _("No")
                    ),
                }
            )
            self.set_error("")
            self.set_valid(True)


class PluginCreationWizard(Wizard):
    """Create an editable single-file plugin."""

    def __init__(self, parent: QW.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(_("New plugin"))
        self.resize(1000, 750)
        self.created_path: Path | None = None
        self.created_project: PluginProject | None = None
        self.identity_page = IdentityPage()
        self.type_page = TypePage()
        self.options_page = OptionsPage(self.identity_page, self.type_page)
        self.destination_page = DestinationPage(self.identity_page, self.options_page)
        self.add_page(self.identity_page)
        self.add_page(self.type_page)
        self.add_page(self.options_page)
        self.add_page(self.destination_page, last_page=True)

    def accept(self) -> None:
        """Create the plugin without overwriting a file."""
        if not self.validate_page():
            return
        try:
            self.created_project = self.destination_page.project()
            self.created_path = create_single_file_plugin(
                self.created_project, self.options_page.options()
            )
        except (OSError, ValueError) as exc:
            self.destination_page.update_validity()
            self.destination_page.set_error(str(exc))
            return
        QW.QDialog.accept(self)

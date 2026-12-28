# Copyright (c) DataLab Platform Developers, BSD 3-Clause license, see LICENSE file.

"""Dialogs used to configure multi-plot views."""

from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy import QtCore as QC
from qtpy import QtWidgets as QW

from datalab.config import _
from datalab.objectmodel import get_uuid

if TYPE_CHECKING:
    from sigima.objects import SignalObj


class SignalAxisGroupsDialog(QW.QDialog):
    """Assign selected signals to shared plot axes."""

    SIG_ASSIGNMENTS_CHANGED = QC.Signal()

    def __init__(
        self,
        parent: QW.QWidget,
        signals: list[SignalObj],
        groups: dict[str, int],
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(_("Organize signal axes"))
        self.resize(560, 360)
        self._signals = signals
        self._axis_combos: list[QW.QComboBox] = []
        self._axis_ids = sorted(
            {
                groups.get(get_uuid(signal), index)
                for index, signal in enumerate(signals)
            }
        )
        self._next_axis_id = max([*groups.values(), *self._axis_ids], default=-1) + 1

        layout = QW.QVBoxLayout(self)
        self.table = QW.QTableWidget(len(signals), 2, self)
        self.table.setHorizontalHeaderLabels([_("Signal"), _("Axis group")])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QW.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QW.QAbstractItemView.NoSelection)
        self.table.horizontalHeader().setStretchLastSection(True)

        for row, signal in enumerate(signals):
            title_item = QW.QTableWidgetItem(signal.title)
            title_item.setToolTip(signal.title)
            self.table.setItem(row, 0, title_item)
            combo = QW.QComboBox(self.table)
            for axis_id in self._axis_ids:
                combo.addItem(_("Axis %d") % (axis_id + 1), axis_id)
            combo.setCurrentIndex(combo.findData(groups.get(get_uuid(signal), row)))
            self.table.setCellWidget(row, 1, combo)
            self._axis_combos.append(combo)
        layout.addWidget(self.table)

        self.warning_label = QW.QLabel(self)
        self.warning_label.setWordWrap(True)
        layout.addWidget(self.warning_label)
        for combo in self._axis_combos:
            combo.currentIndexChanged.connect(self._assignments_changed)
        self._update_warning()

        group_buttons = QW.QHBoxLayout()
        add_axis_button = QW.QPushButton(_("Add axis"), self)
        all_one_button = QW.QPushButton(_("All on one axis"), self)
        one_per_button = QW.QPushButton(_("One axis per signal"), self)
        add_axis_button.clicked.connect(self._add_axis)
        all_one_button.clicked.connect(self._assign_all_to_one_axis)
        one_per_button.clicked.connect(self._assign_one_axis_per_signal)
        group_buttons.addWidget(add_axis_button)
        group_buttons.addWidget(all_one_button)
        group_buttons.addWidget(one_per_button)
        layout.addLayout(group_buttons)

        button_box = QW.QDialogButtonBox(
            QW.QDialogButtonBox.Ok | QW.QDialogButtonBox.Cancel, parent=self
        )
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def _ensure_axis(self, axis_id: int) -> None:
        """Add an axis to every signal selector when it is not present."""
        if axis_id in self._axis_ids:
            return
        self._axis_ids.append(axis_id)
        for combo in self._axis_combos:
            combo.addItem(_("Axis %d") % (axis_id + 1), axis_id)

    def _add_axis(self) -> None:
        """Add an unused axis that can be assigned from the table."""
        axis_id = self._next_axis_id
        self._next_axis_id += 1
        self._ensure_axis(axis_id)

    def _assign_all_to_one_axis(self) -> None:
        """Assign every signal to the first axis."""
        axis_id = self._axis_ids[0]
        self._set_assignments([(combo, axis_id) for combo in self._axis_combos])

    def _assign_one_axis_per_signal(self) -> None:
        """Assign each signal its own axis, reusing existing axes first."""
        used: set[int] = set()
        duplicates = []
        for combo in self._axis_combos:
            axis_id = int(combo.currentData())
            if axis_id in used:
                duplicates.append(combo)
            else:
                used.add(axis_id)
        available = iter([axis_id for axis_id in self._axis_ids if axis_id not in used])
        assignments = []
        for combo in duplicates:
            axis_id = next(available, None)
            if axis_id is None:
                axis_id = self._next_axis_id
                self._add_axis()
            assignments.append((combo, axis_id))
        self._set_assignments(assignments)

    def _set_assignments(self, assignments: list[tuple[QW.QComboBox, int]]) -> None:
        """Apply a preset as a single preview update."""
        changed = any(combo.currentData() != axis_id for combo, axis_id in assignments)
        blockers = [QC.QSignalBlocker(combo) for combo, _axis_id in assignments]
        for combo, axis_id in assignments:
            combo.setCurrentIndex(combo.findData(axis_id))
        del blockers
        if changed:
            self._assignments_changed()

    def _assignments_changed(self) -> None:
        """Update the warning and notify the live preview."""
        self._update_warning()
        self.SIG_ASSIGNMENTS_CHANGED.emit()

    def _update_warning(self) -> None:
        """Warn when signals sharing an axis have different X metadata."""
        axis_metadata: dict[int, set[tuple[str, str]]] = {}
        for signal, combo in zip(self._signals, self._axis_combos):
            axis_id = int(combo.currentData())
            metadata = (
                (signal.xunit or "").strip(),
                (signal.xlabel or "").strip().casefold(),
            )
            axis_metadata.setdefault(axis_id, set()).add(metadata)
        if any(len(metadata) > 1 for metadata in axis_metadata.values()):
            text = _(
                "Warning: signals assigned to the same axis have different "
                "X labels or units. No unit conversion is performed."
            )
        else:
            text = _(
                "Signals in one group share the same axes; check their labels "
                "and units."
            )
        self.warning_label.setText(text)

    def get_assignments(self) -> dict[str, int]:
        """Return the chosen axis group for each signal."""
        return {
            get_uuid(signal): int(combo.currentData())
            for signal, combo in zip(self._signals, self._axis_combos)
        }

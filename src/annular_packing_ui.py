"""Optional volume-filler dialog, separate from membrane surface recipes."""

import time
from pathlib import Path

from Qt.QtCore import QTimer
from Qt.QtWidgets import (QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout,
                          QHBoxLayout, QLabel, QLineEdit, QPushButton, QSpinBox,
                          QTableWidget, QVBoxLayout)

from .annular_packing import (PACKING_KEY, AnnularPacker, apply_result, export_molstar,
                             filament_envelope, prepare_templates)


class AnnularPackingDialog(QDialog):
    def __init__(self, tool):
        super().__init__(tool.tool_window.ui_area)
        self.tool = tool
        self.packer = None
        self.templates = {}
        self.setWindowTitle("cellPACK-style annular filler")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.membrane = QComboBox(self)
        self.star = QComboBox(self)
        self.filament_radius = QDoubleSpinBox(self)
        self.filament_radius.setRange(.1, 10000)
        self.filament_radius.setValue(125)
        self.filament_radius.setKeyboardTracking(False)
        self.filament_radius.setToolTip("Half-width around each STAR line. Existing attachments also enlarge the envelope.")
        self.envelope = QLabel(self)
        self.seed = QSpinBox(self)
        self.seed.setRange(0, 2147483647)
        self.seed.setValue(1)
        for label, widget in (("Target membrane", self.membrane), ("Outer filament STAR", self.star),
                              ("Filament radius (A)", self.filament_radius),
                              ("Exclusion envelope radius (A)", self.envelope), ("Random seed", self.seed)):
            form.addRow(label, widget)
        layout.addLayout(form)
        self.table = QTableWidget(0, 6, self)
        self.table.setHorizontalHeaderLabels(["Type", "Name", "PDB ID / file", "Bead radius (A)", "Target count", "Remove"])
        self.table.setToolTip("Counts are requested maxima, not concentrations. Protein size is taken from its PDB mesh.")
        layout.addWidget(self.table)
        additions = QHBoxLayout()
        self.add_bead = self.button("Add bead", lambda: self.add_row(), additions)
        self.add_protein = self.button("Add PDB protein", lambda: self.add_row(kind="protein"), additions)
        self.add_file = self.button("Add local protein...", self.add_local_protein, additions)
        layout.addLayout(additions)
        self.status = QLabel("", self)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        self.pack_button = self.button("Fill annular space", self.start, actions)
        self.export_button = self.button("Export filler for Mol*...", self.export, actions)
        self.cancel_button = self.button("Cancel packing", self.cancel, actions)
        self.button("Close", self.close, actions)
        layout.addLayout(actions)
        credit = QLabel('<a href="https://doi.org/10.1038/nmeth.3204">cellPACK (Johnson et al., 2015)</a>'
                        ' - independent implementation', self)
        credit.setOpenExternalLinks(True)
        layout.addWidget(credit)
        self.timer = QTimer(self)
        self.timer.setInterval(0)
        self.timer.timeout.connect(self.tick)
        self.refresh_timer = QTimer(self)
        self.refresh_timer.setInterval(750)
        self.refresh_timer.timeout.connect(self.refresh)
        self.membrane.currentIndexChanged.connect(self.target_changed)
        self.star.currentIndexChanged.connect(self.update_envelope)
        self.filament_radius.valueChanged.connect(self.update_envelope)
        self.add_row()
        self.refresh()
        target = tool._membrane_distortion_target()
        if target is not None:
            index = self.model_index(self.membrane, target)
            if index >= 0:
                self.membrane.setCurrentIndex(index)
        self.target_changed()
        self.refresh_timer.start()
        self.resize(850, 470)

    def button(self, text, callback, layout):
        button = QPushButton(text, self)
        button.setAutoDefault(False)
        button.clicked.connect(callback)
        layout.addWidget(button)
        return button

    @staticmethod
    def model_index(combo, model):
        # Qt findData does not compare wrapped ChimeraX model objects reliably.
        return next((i for i in range(combo.count()) if combo.itemData(i) is model), -1)

    def add_row(self, row=None, kind="bead"):
        row = row or dict(kind=kind, label="Filler beads" if kind == "bead" else "PDB protein",
                          pdb_id="1UBQ", radius=20., count=2000 if kind == "bead" else 100)
        index = self.table.rowCount()
        if index >= 20:
            return
        self.table.insertRow(index)
        kind = row["kind"]
        label = QLineEdit(row["label"], self)
        local = row.get("source") == "file"
        pdb = QLineEdit(row.get("file_path" if local else "pdb_id", ""), self)
        pdb.setEnabled(kind == "protein")
        radius = QDoubleSpinBox(self)
        radius.setRange(.1, 10000)
        radius.setValue(row["radius"])
        radius.setEnabled(kind == "bead")
        count = QSpinBox(self)
        count.setRange(0, 100000)
        count.setValue(row["count"])
        kind_label = QLabel("Bead" if kind == "bead" else "Local protein" if local else "Protein (PDB)", self)
        kind_label.local = local
        kind_label.kind = kind
        remove = QPushButton("Remove", self)
        remove.setAutoDefault(False)
        remove.clicked.connect(lambda: self.remove_row(remove))
        for col, widget in enumerate((kind_label, label, pdb, radius, count, remove)):
            self.table.setCellWidget(index, col, widget)
        self.table.resizeColumnsToContents()

    def remove_row(self, button):
        for row in range(self.table.rowCount()):
            if self.table.cellWidget(row, 5) is button:
                self.table.removeRow(row)
                return

    def recipe(self):
        rows = []
        for r in range(self.table.rowCount()):
            kind = self.table.cellWidget(r, 0)
            source = self.table.cellWidget(r, 2).text().strip()
            row = dict(kind=kind.kind, label=self.table.cellWidget(r, 1).text(), pdb_id=source,
                       radius=self.table.cellWidget(r, 3).value(), count=self.table.cellWidget(r, 4).value())
            if kind.local:
                row.update(source="file", file_path=source, pdb_id="")
            rows.append(row)
        return rows

    def add_local_protein(self):
        path, _ = QFileDialog.getOpenFileName(self, "Local protein", "",
                      "Protein structures (*.pdb *.ent *.cif *.mmcif *.stl *.glb *.pdb.gz *.ent.gz *.cif.gz *.mmcif.gz *.stl.gz *.glb.gz)")
        if path:
            self.add_row(dict(kind="protein", label=Path(path).name, source="file", file_path=path,
                              radius=20., count=100))

    def refresh(self):
        if self.packer is not None:
            return
        models = list(self.tool._all_session_models())
        changed = False
        for combo, candidates in ((self.membrane, [m for m in models if getattr(m, "_cb_generated_membrane", False)]),
                                  (self.star, [m for m in models if getattr(m, "_cb_star_rows", None)])):
            entries = [(m, f"{m.name} (#{m.id_string})") for m in candidates]
            old = [(combo.itemData(i), combo.itemText(i)) for i in range(combo.count())]
            if old == entries:
                continue
            changed = True
            previous = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            for model, label in entries:
                combo.addItem(label, model)
            index = self.model_index(combo, previous)
            combo.setCurrentIndex(index if index >= 0 else 0)
            combo.blockSignals(False)
            if combo is self.membrane and combo.currentData() is not previous:
                self.target_changed()
        self.update_buttons()
        if changed:
            self.update_envelope()

    def target_changed(self, *_):
        model = self.membrane.currentData()
        if model is None:
            self.update_buttons()
            return
        result = model._cb_membrane_state.get(PACKING_KEY)
        if result:
            self.templates.update(result.get("templates", {}))
            self.table.setRowCount(0)
            for row in result["recipe"]:
                self.add_row(row)
            self.filament_radius.setValue(result["envelope"]["filament_radius"])
            self.seed.setValue(result["seed"])
            self.status.setText("; ".join(
                f"{g['label']}: {len(g['positions'])}/{g['requested_count']}" for g in result["groups"]))
        else:
            self.status.setText("")
        name = (result["envelope"]["star_name"] if result else
                model._cb_membrane_state.get("source_star_name"))
        for i in range(self.star.count()):
            if self.star.itemData(i).name == name:
                self.star.setCurrentIndex(i)
                break
        self.update_envelope()
        self.update_buttons()

    def update_envelope(self, *_):
        membrane, star = self.membrane.currentData(), self.star.currentData()
        if membrane is None or star is None:
            self.envelope.setText("Select a membrane and outer-filament STAR")
            return
        try:
            info = filament_envelope(membrane, star, self.filament_radius.value())
            self.envelope.setText(f"{info['radius']:.2f} (conservative)")
        except Exception as error:
            self.envelope.setText(str(error))

    def update_buttons(self):
        running = self.packer is not None
        for widget in (self.membrane, self.star, self.filament_radius, self.seed, self.table,
                       self.add_bead, self.add_protein, self.add_file):
            widget.setEnabled(not running)
        model = self.membrane.currentData()
        self.pack_button.setEnabled(not running and model is not None and self.star.currentData() is not None)
        self.export_button.setEnabled(not running and model is not None and bool(model._cb_membrane_state.get(PACKING_KEY)))
        self.cancel_button.setEnabled(running)

    def start(self):
        try:
            recipe = self.recipe()
            model, star = self.membrane.currentData(), self.star.currentData()
            self.status.setText("Preparing shared PDB templates...")
            self.templates.update(prepare_templates(self.tool.session, recipe, self.templates))
            self.packer = AnnularPacker(model, star, recipe, self.templates,
                                        self.filament_radius.value(), self.seed.value())
            self.update_buttons()
            self.timer.start()
        except Exception as error:
            self.failed(error)

    def tick(self):
        try:
            end = time.monotonic() + .006
            while time.monotonic() < end:
                if self.packer.step():
                    self.packer.check_targets()
                    result = self.packer.result()
                    apply_result(self.tool, self.packer.model, result)
                    summary = "; ".join(f"{g['label']}: {len(g['positions'])}/{g['requested_count']}"
                                        for g in result["groups"])
                    self.status.setText(summary + ". Conservative packing; unfilled targets may remain.")
                    self.tool.session.logger.info("Annular filler: " + summary)
                    self.timer.stop()
                    self.packer = None
                    self.update_buttons()
                    return
            self.status.setText(f"Packing: {self.packer.placed_count:,} / {self.packer.count:,}")
        except Exception as error:
            self.failed(error)

    def failed(self, error):
        self.cancel()
        self.status.setText(str(error))
        self.tool.session.logger.warning(str(error))

    def cancel(self):
        self.timer.stop()
        if self.packer is not None:
            self.packer.cancel()
            self.packer = None
            self.status.setText("Cancelled; previous filler unchanged.")
        self.update_buttons()

    def export(self):
        model = self.membrane.currentData()
        result = model._cb_membrane_state.get(PACKING_KEY)
        filename, _ = QFileDialog.getSaveFileName(self, "Export annular filler", "annular_filler.molx", "Mol* session (*.molx)")
        if not filename:
            return
        try:
            if Path(filename).suffix.lower() != ".molx":
                raise ValueError("Choose a filename ending in .molx.")
            if model not in self.tool.session.models.list() or model._cb_membrane_state.get(PACKING_KEY) is not result:
                raise ValueError("The target filler changed while choosing the file.")
            export_molstar(model, result, filename)
            self.status.setText(f"Exported {result['placed_count']:,} filler particles.")
        except Exception as error:
            self.failed(error)

    def closeEvent(self, event):
        self.cancel()
        self.refresh_timer.stop()
        super().closeEvent(event)

    def reject(self):
        self.cancel()
        self.refresh_timer.stop()
        super().reject()


def show_annular_packing(tool):
    dialog = getattr(tool, "_annular_packing_dialog", None)
    if dialog is None or not dialog.isVisible():
        dialog = AnnularPackingDialog(tool)
        tool._annular_packing_dialog = dialog
    dialog.show()
    dialog.raise_()

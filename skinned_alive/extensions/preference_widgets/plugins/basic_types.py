"""
The preference widgets for the basic types of preference value: bool, string,
float, int, item, items, rgba and table.
"""
import re

from Qt import QtCore, QtGui, QtWidgets

import skinned_alive
from skinned_alive import resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class BoolPreferenceWidget(skinned_alive.PreferenceWidget):
    """
    Shows a bool preference as a checkbox.
    """
    identifier = "bool"

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, parent: QtWidgets.QWidget | None = None, *args, **kwargs):
        """
        Creates the checkbox.

        Args:
            parent: The parent widget.
            *args: Not used.
            **kwargs: Not used.

        """
        super().__init__(parent)

        self.checkbox = QtWidgets.QCheckBox()
        self.editor_layout.addWidget(self.checkbox)

        self.checkbox.toggled.connect(self.emit_value_changed)

    # ------------------------------------------------------------------------------------------------------------------
    def set_value(self, value: bool) -> None:
        """
        Checks the checkbox when the value is True.

        Args:
            value: The bool to show.

        """
        with QtCore.QSignalBlocker(self.checkbox):
            self.checkbox.setChecked(bool(value))

    # ------------------------------------------------------------------------------------------------------------------
    def get_value(self) -> bool:
        """
        Gives whether the checkbox is checked.

        Returns:
            True if it is checked, False otherwise.

        """
        return self.checkbox.isChecked()


# ----------------------------------------------------------------------------------------------------------------------
class StringPreferenceWidget(skinned_alive.PreferenceWidget):
    """
    Shows a string preference as a line edit. The value only changes once the
    user presses enter or leaves the line edit, rather than on every key.
    """
    identifier = "string"

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, parent: QtWidgets.QWidget | None = None, *args, **kwargs):
        """
        Creates the line edit.

        Args:
            parent: The parent widget.
            *args: Not used.
            **kwargs: Not used.

        """
        super().__init__(parent)

        self.line_edit = QtWidgets.QLineEdit()
        self.editor_layout.addWidget(self.line_edit)

        # -- The text the value last changed to, so that leaving the line edit
        # -- without editing it does not count as a change
        self._committed_text = ""

        self.line_edit.editingFinished.connect(self._commit_text)

    # ------------------------------------------------------------------------------------------------------------------
    def set_value(self, value: str) -> None:
        """
        Shows the string in the line edit.

        Args:
            value: The string to show.

        """
        self._committed_text = value or ""

        with QtCore.QSignalBlocker(self.line_edit):
            self.line_edit.setText(self._committed_text)

    # ------------------------------------------------------------------------------------------------------------------
    def get_value(self) -> str:
        """
        Gives the text in the line edit.

        Returns:
            The text.

        """
        return self.line_edit.text()

    # ------------------------------------------------------------------------------------------------------------------
    def _commit_text(self) -> None:
        """
        Emits value_changed when the user has finished editing, if the text is
        not what it was before they started.

        """
        if self.line_edit.text() == self._committed_text:
            return

        self._committed_text = self.line_edit.text()
        self.value_changed.emit()


# ----------------------------------------------------------------------------------------------------------------------
class FloatPreferenceWidget(skinned_alive.PreferenceWidget):
    """
    Shows a float preference as a double spin box. Typing a number only
    changes the value once the user presses enter or leaves the spin box.
    """
    identifier = "float"

    # -- The range and precision of the spin box. Subclass to change them.
    minimum = -1_000_000.0
    maximum = 1_000_000.0
    decimals = 3
    single_step = 0.1

    # -- Qt would otherwise make the spin box wide enough for the largest
    # -- value in its range, which is far wider than any value it shows
    minimum_width = 90

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, parent: QtWidgets.QWidget | None = None, *args, **kwargs):
        """
        Creates the double spin box.

        Args:
            parent: The parent widget.
            *args: Not used.
            **kwargs: Not used.

        """
        super().__init__(parent)

        self.spin_box = QtWidgets.QDoubleSpinBox()
        self.spin_box.setRange(self.minimum, self.maximum)
        self.spin_box.setDecimals(self.decimals)
        self.spin_box.setSingleStep(self.single_step)
        self.spin_box.setMinimumWidth(self.minimum_width)

        # -- Without this each key typed would change the preference
        self.spin_box.setKeyboardTracking(False)
        self.editor_layout.addWidget(self.spin_box)

        self.spin_box.valueChanged.connect(self.emit_value_changed)

    # ------------------------------------------------------------------------------------------------------------------
    def set_value(self, value: float) -> None:
        """
        Shows the float in the spin box, clamped to its range.

        Args:
            value: The float to show.

        """
        with QtCore.QSignalBlocker(self.spin_box):
            self.spin_box.setValue(float(value))

    # ------------------------------------------------------------------------------------------------------------------
    def get_value(self) -> float:
        """
        Gives the float in the spin box.

        Returns:
            The float.

        """
        return self.spin_box.value()


# ----------------------------------------------------------------------------------------------------------------------
class IntPreferenceWidget(skinned_alive.PreferenceWidget):
    """
    Shows an int preference as a spin box. Typing a number only changes the
    value once the user presses enter or leaves the spin box.
    """
    identifier = "int"

    # -- The range of the spin box, which Qt limits to a 32 bit int.
    # -- Subclass to change it.
    minimum = -2_147_483_648
    maximum = 2_147_483_647

    # -- Qt would otherwise make the spin box wide enough for the largest
    # -- value in its range, which is far wider than any value it shows
    minimum_width = 90

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, parent: QtWidgets.QWidget | None = None, *args, **kwargs):
        """
        Creates the spin box.

        Args:
            parent: The parent widget.
            *args: Not used.
            **kwargs: Not used.

        """
        super().__init__(parent)

        self.spin_box = QtWidgets.QSpinBox()
        self.spin_box.setRange(self.minimum, self.maximum)
        self.spin_box.setMinimumWidth(self.minimum_width)

        # -- Without this each key typed would change the preference
        self.spin_box.setKeyboardTracking(False)
        self.editor_layout.addWidget(self.spin_box)

        self.spin_box.valueChanged.connect(self.emit_value_changed)

    # ------------------------------------------------------------------------------------------------------------------
    def set_value(self, value: int) -> None:
        """
        Shows the int in the spin box, clamped to its range.

        Args:
            value: The int to show.

        """
        with QtCore.QSignalBlocker(self.spin_box):
            self.spin_box.setValue(int(value))

    # ------------------------------------------------------------------------------------------------------------------
    def get_value(self) -> int:
        """
        Gives the int in the spin box.

        Returns:
            The int.

        """
        return self.spin_box.value()


# ----------------------------------------------------------------------------------------------------------------------
class ItemPreferenceWidget(skinned_alive.PreferenceWidget):
    """
    Shows a preference which is one of a list of options as a combobox. The
    value is the text of the chosen option.

        widget = ItemPreferenceWidget(options=["Lit", "Flat", "Wireframe"])
        widget.set_value("Flat")
    """
    identifier = "item"

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        options: list[str] | None = None,
        *args,
        **kwargs,
    ):
        """
        Creates the combobox, holding the given options.

        Args:
            parent: The parent widget.
            options: The text of each option which can be chosen.
            *args: Not used.
            **kwargs: Not used.

        """
        super().__init__(parent)

        self.combo_box = QtWidgets.QComboBox()
        self.editor_layout.addWidget(self.combo_box)

        self.set_options(options=options or [])

        self.combo_box.currentIndexChanged.connect(self.emit_value_changed)

    # ------------------------------------------------------------------------------------------------------------------
    def set_options(self, options: list[str]) -> None:
        """
        Replaces the options which can be chosen, keeping the chosen one if it
        is still among them.

        Args:
            options: The text of each option which can be chosen.

        """
        chosen = self.get_value()

        with QtCore.QSignalBlocker(self.combo_box):
            self.combo_box.clear()
            self.combo_box.addItems(options)

        self.set_value(value=chosen)

    # ------------------------------------------------------------------------------------------------------------------
    def set_value(self, value: str | None) -> None:
        """
        Chooses the option with the given text. When there is no such option
        nothing is chosen.

        Args:
            value: The text of the option to choose.

        """
        with QtCore.QSignalBlocker(self.combo_box):
            self.combo_box.setCurrentIndex(self.combo_box.findText(value or ""))

    # ------------------------------------------------------------------------------------------------------------------
    def get_value(self) -> str | None:
        """
        Gives the text of the chosen option.

        Returns:
            The text of the chosen option, or None when nothing is chosen.

        """
        if self.combo_box.currentIndex() < 0:
            return None

        return self.combo_box.currentText()


# ----------------------------------------------------------------------------------------------------------------------
class ItemsPreferenceWidget(skinned_alive.PreferenceWidget):
    """
    Shows a preference which is any number of a list of options as a list of
    checkable rows. The value is the text of each checked option, in the
    order of the options.

        widget = ItemsPreferenceWidget(options=["Bones", "Meshes", "Transforms"])
        widget.set_value(["Bones", "Meshes"])
    """
    identifier = "items"

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        options: list[str] | None = None,
        *args,
        **kwargs,
    ):
        """
        Creates the list, holding a checkable row for each of the given options.

        Args:
            parent: The parent widget.
            options: The text of each option which can be checked.
            *args: Not used.
            **kwargs: Not used.

        """
        super().__init__(parent)

        self.list_widget = QtWidgets.QListWidget()
        self.editor_layout.addWidget(self.list_widget)

        self.set_options(options=options or [])

        # -- A row changes when it is checked or unchecked, which is the only
        # -- change the user can make, as the rows cannot be renamed
        self.list_widget.itemChanged.connect(self.emit_value_changed)

    # ------------------------------------------------------------------------------------------------------------------
    def set_options(self, options: list[str]) -> None:
        """
        Replaces the options which can be checked, keeping those which were
        checked if they are still among them.

        Args:
            options: The text of each option which can be checked.

        """
        checked = self.get_value()

        with QtCore.QSignalBlocker(self.list_widget):
            self.list_widget.clear()

            for option in options:
                row = QtWidgets.QListWidgetItem(option)
                row.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsUserCheckable)
                row.setCheckState(QtCore.Qt.Unchecked)
                self.list_widget.addItem(row)

        self.set_value(value=checked)

    # ------------------------------------------------------------------------------------------------------------------
    def set_value(self, value: list[str] | None) -> None:
        """
        Checks the options with the given text and unchecks the rest. Text
        which is not an option is ignored.

        Args:
            value: The text of each option to check.

        """
        checked = set(value or [])

        with QtCore.QSignalBlocker(self.list_widget):
            for row in self._rows():
                is_checked = row.text() in checked
                row.setCheckState(QtCore.Qt.Checked if is_checked else QtCore.Qt.Unchecked)

    # ------------------------------------------------------------------------------------------------------------------
    def get_value(self) -> list[str]:
        """
        Gives the text of each checked option.

        Returns:
            The text of each checked option, in the order of the options.

        """
        return [
            row.text()
            for row in self._rows()
            if row.checkState() == QtCore.Qt.Checked
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def _rows(self) -> list[QtWidgets.QListWidgetItem]:
        """
        Gives the row of each option.

        Returns:
            The rows of the list, in order.

        """
        return [
            self.list_widget.item(index)
            for index in range(self.list_widget.count())
        ]


# ----------------------------------------------------------------------------------------------------------------------
class RgbaPreferenceWidget(skinned_alive.PreferenceWidget):
    """
    Shows a colour preference as a button filled with the colour, which opens
    a colour dialog when clicked. The value is a list of red, green, blue and
    alpha, each from 0.0 to 1.0, such as [1.0, 1.0, 1.0, 0.5].
    """
    identifier = "rgba"

    # -- The style of the button, which is filled with the colour
    STYLE = """
    QToolButton {{
        background-color: rgba({red}, {green}, {blue}, {alpha});
        border: 1px solid palette(mid);
        border-radius: 3px;
    }}
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, parent: QtWidgets.QWidget | None = None, *args, **kwargs):
        """
        Creates the button, showing opaque white until a value is set.

        Args:
            parent: The parent widget.
            *args: Not used.
            **kwargs: Not used.

        """
        super().__init__(parent)

        self._colour = QtGui.QColor(255, 255, 255, 255)

        self.colour_button = QtWidgets.QToolButton()
        self.colour_button.setMinimumWidth(48)
        self.colour_button.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Fixed,
        )
        self.editor_layout.addWidget(self.colour_button)

        self.colour_button.clicked.connect(self._choose_colour)
        self._update_button()

    # ------------------------------------------------------------------------------------------------------------------
    def set_value(self, value: list[float]) -> None:
        """
        Shows the colour on the button.

        Args:
            value: The red, green, blue and, optionally, alpha of the colour,
                each from 0.0 to 1.0. Without an alpha it is opaque.

        """
        self._colour = QtGui.QColor.fromRgbF(*value)
        self._update_button()

    # ------------------------------------------------------------------------------------------------------------------
    def get_value(self) -> list[float]:
        """
        Gives the colour shown on the button.

        Returns:
            The red, green, blue and alpha of the colour, each from 0.0 to 1.0.

        """
        # -- QColor holds each channel in 16 bits, so it gives back values such
        # -- as 0.5000076 for 0.5. Rounding keeps the stored values readable.
        return [
            round(channel, 4)
            for channel in self._colour.getRgbF()
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def _choose_colour(self) -> None:
        """
        Asks the user for a colour, starting from the one shown, and shows it
        if they choose one.

        """
        colour = QtWidgets.QColorDialog.getColor(
            self._colour,
            self,
            "Choose a Colour",
            QtWidgets.QColorDialog.ShowAlphaChannel,
        )

        # -- The colour is invalid when the user cancels the dialog
        if not colour.isValid() or colour == self._colour:
            return

        self._colour = colour
        self._update_button()
        self.value_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _update_button(self) -> None:
        """
        Fills the button with the colour and gives the colour in its tool tip.

        """
        self.colour_button.setStyleSheet(
            self.STYLE.format(
                red=self._colour.red(),
                green=self._colour.green(),
                blue=self._colour.blue(),
                alpha=self._colour.alpha(),
            ),
        )

        red, green, blue, alpha = self.get_value()
        self.colour_button.setToolTip(f"R {red:.2f}  G {green:.2f}  B {blue:.2f}  A {alpha:.2f}")


# ----------------------------------------------------------------------------------------------------------------------
class _TableCellDelegate(QtWidgets.QStyledItemDelegate):
    """
    Edits a cell of a TablePreferenceWidget, leaving out what separates cells and
    rows where the value is stored.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def setModelData(  # noqa: N802
        self,
        editor: QtWidgets.QWidget,
        model: QtCore.QAbstractItemModel,
        index: QtCore.QModelIndex,
    ) -> None:
        """
        Puts what was typed into the cell, without any spaces or commas.

        Args:
            editor: The line edit which was typed in.
            model: The model of the table.
            index: The cell.

        """
        model.setData(index, re.sub(r"[\s,]", "", editor.text()))


# ----------------------------------------------------------------------------------------------------------------------
class TablePreferenceWidget(skinned_alive.PreferenceWidget):
    """
    Shows a string preference made of rows of words as a table, with buttons to
    add and remove rows. Commas separate the rows and spaces the cells, so a cell
    can hold neither. The options are the headings of the columns.

        widget = TablePreferenceWidget(options=["Left", "Right"])
        widget.set_value("_l _r, _L _R")
    """
    identifier = "table"

    # -- How many rows are in sight without scrolling
    ROWS_IN_SIGHT = 6

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        options: list[str] | None = None,
        *args,
        **kwargs,
    ):
        """
        Creates the table with no rows, and the buttons beside it.

        Args:
            parent: The parent widget.
            options: The heading of each column.
            *args: Not used.
            **kwargs: Not used.

        """
        super().__init__(parent)

        headings = options or ["Value"]
        self.table = QtWidgets.QTableWidget(0, len(headings))
        self.table.setHorizontalHeaderLabels(headings)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setItemDelegate(_TableCellDelegate(self.table))
        self.table.setFixedHeight(
            self.table.horizontalHeader().sizeHint().height()
            + self.table.verticalHeader().defaultSectionSize() * self.ROWS_IN_SIGHT
            + self.table.frameWidth() * 2
        )

        self.add_button = library.FlatIconButton(
            icon_path=resources.icon("plus"),
            tool_tip="Add a row",
            hover_colour=theme.TEXT_STRONG,
        )

        self.remove_button = library.FlatIconButton(
            icon_path=resources.icon("minus"),
            tool_tip="Remove the selected rows",
            hover_colour=theme.TEXT_STRONG,
        )

        buttons = QtWidgets.QVBoxLayout()
        buttons.addWidget(self.add_button)
        buttons.addWidget(self.remove_button)
        buttons.addStretch()
        self.editor_layout.addWidget(self.table)
        self.editor_layout.addLayout(buttons)

        self.table.itemChanged.connect(self.emit_value_changed)
        self.table.itemSelectionChanged.connect(self._update_remove_button)
        self.add_button.clicked.connect(self._add_row)
        self.remove_button.clicked.connect(self._remove_rows)
        self._update_remove_button()

    # ------------------------------------------------------------------------------------------------------------------
    def set_value(self, value: str) -> None:
        """
        Shows a row for each part of the string.

        Args:
            value: The string to show, such as "_l _r, _L _R".

        Raises:
            TypeError: If it is not a string.

        """
        if not isinstance(value, str):
            raise TypeError(f"A table is stored as a string, not {type(value).__name__}")

        rows = [
            row.split()
            for row in value.split(",")
            if row.strip()
        ]
        with QtCore.QSignalBlocker(self.table):
            self.table.setRowCount(0)
            for cells in rows:
                self._insert_row(cells=cells)
        self._update_remove_button()

    # ------------------------------------------------------------------------------------------------------------------
    def get_value(self) -> str:
        """
        Gives the rows as they are stored. A row with an empty cell is left out,
        as what is in its other cells would be read back in the wrong columns.

        Returns:
            The string, such as "_l _r, _L _R".

        """
        rows = [
            [
                self.table.item(row, column).text()
                for column in range(self.table.columnCount())
            ]
            for row in range(self.table.rowCount())
        ]
        return ", ".join(
            " ".join(cells)
            for cells in rows
            if all(cells)
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _insert_row(self, cells: list[str]) -> None:
        """
        Adds a row at the end.

        Args:
            cells: The text of each cell. Any missing are empty, and any more than
                there are columns are left out.

        """
        row = self.table.rowCount()
        self.table.insertRow(row)
        for column in range(self.table.columnCount()):
            text = cells[column] if column < len(cells) else ""
            self.table.setItem(row, column, QtWidgets.QTableWidgetItem(text))

    # ------------------------------------------------------------------------------------------------------------------
    def _add_row(self) -> None:
        """
        Adds an empty row, ready to type in.

        """
        # -- An empty row is not part of the value, so nothing has changed yet
        with QtCore.QSignalBlocker(self.table):
            self._insert_row(cells=[])

        first_cell = self.table.item(self.table.rowCount() - 1, 0)
        self.table.setCurrentItem(first_cell)
        self.table.editItem(first_cell)
        self._update_remove_button()

    # ------------------------------------------------------------------------------------------------------------------
    def _remove_rows(self) -> None:
        """
        Removes the selected rows.

        """
        rows = {
            index.row()
            for index in self.table.selectedIndexes()
        }

        # -- From the end, so that the numbers of those left do not change
        for row in sorted(rows, reverse=True):
            self.table.removeRow(row)
        self._update_remove_button()
        self.value_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _update_remove_button(self) -> None:
        """
        Only lets the remove button be pressed when a row is selected.

        """
        self.remove_button.setEnabled(bool(self.table.selectedIndexes()))

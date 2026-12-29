"""
A spreadsheet for editing a grid of numbers, such as skin weights: one row per
vertex and one column per bone.

This module knows nothing about meshes, bones, skins or undo. It is given a
WeightTableData (numpy arrays and labels), edits its own copy of the values,
and tells whoever is listening what changed through Qt signals. That makes it
usable in any application with Qt and numpy: a host builds the data, shows a
WeightTableWidget, and writes the edits back however it likes.

It only uses numpy, Qt and the skinned_alive.ui.widgets library and supporting
widgets, which themselves only use Qt.

What a person can do in the table:

- Left drag box-selects cells. Clicking a header selects its row or column.
- The operation buttons pick what the slider and the amount buttons do to the
  selected cells: Add, Percentage (of each cell's own value) or Set.
- The slider drags from -1 to 1 with the cells following live, and springs
  back to 0 when released. The amount buttons apply a fixed amount.
- A middle drag sideways in the table adds to the selected cells, left being
  negative. Holding Ctrl drags finer. Esc during the drag cancels it.
- Double-click or Enter types a value, which sets every selected cell.
- The padlocks on the headers lock a row or a column. A right-click locks or
  unlocks the selected cells, or their rows or columns. Locked cells are
  hatched and never change.
- When the data has a row_sum, every edit rescales the other unlocked cells of
  the row so it still adds up to it. Rows an edit could not change all the way
  are tinted red until the next edit.
"""
import dataclasses
import enum
import os
import time

import numpy as np
from Qt import QtCore
from Qt import QtGui
from Qt import QtWidgets

from skinned_alive.ui.widgets.library.choice_button import ChoiceButton
from skinned_alive.ui.widgets.library.drag_button import DragButton
from skinned_alive.ui.widgets.library.layered_icon_button import LayeredIconButton
from skinned_alive.ui.widgets.library.snap_slider_widget import SnapSliderWidget
from skinned_alive.ui.widgets.supporting import theme


# -- The folder of icons which ships next to this file. Any icon missing from it
# -- is drawn as a text glyph instead, so the widget works without it
ICON_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icons")

# -- The text drawn on a button whose icon could not be found
GLYPHS = {
    "add": "+",
    "percent": "%",
    "set": "=",
    "hide_zero": "0",
    "heatmap": "H",
    "opacity": "A",
    "sort_az": "AZ",
    "hierarchy": "T",
}

# -- The amounts which get a button each
AMOUNTS = (-1.0, -0.5, -0.1, -0.05, -0.01, 0.01, 0.05, 0.1, 0.5, 1.0)

# -- Digits after the point in a cell
DECIMALS = 3

# -- Sizes in pixels: a row's height, a column's width, the group band down the
# -- left, a padlock, the row header's label area and a button
ROW_HEIGHT = 18
COLUMN_WIDTH = 40
BAND = 16
LOCK = 10
ROW_LABEL_WIDTH = 32
BUTTON = 24

# -- Degrees the column names are turned up from the horizontal
NAME_ANGLE = 70.0

# -- The tallest the column header may grow to fit long names
MAX_HEADER_HEIGHT = 140

# -- The slider's track width; dragging across half of it moves the amount by 1
SLIDER_WIDTH = 180

# -- A middle drag adds this much per pixel, so 200 pixels add 1; holding Ctrl
# -- makes it this much finer
ADD_PER_PIXEL = 1.0 / 200.0
FINE = 0.1

# -- Milliseconds. A live edit slower than this makes the next one wait, so a
# -- big selection updates less often rather than falling behind the mouse
FRAME_BUDGET = 16.0

# -- Values closer than this count as the same
EPSILON = 1e-6

# -- The colours the widget draws with. The accent is the pink of the buttons
# -- and selection, and can be changed with the accent argument
DEFAULT_ACCENT = "#e97a94"
CELL_COLOUR = "#1f2238"
BORDER_COLOUR = "#000000"
TEXT_COLOUR = "#e8e8f0"
UNLOCKED_COLOUR = "#6f9a52"
LIMITED_COLOUR = "#e8475a"
UNAVAILABLE_COLOUR = "#2a2a2a"

# -- The heatmap's colours from 0 to 1, when the host gives none
DEFAULT_HEAT_RAMP = (
    "#080f47",
    "#ffdb1a",
    "#ff7a0a",
    "#d90d0d",
)

# -- How opaque a cell's number is, a zero's softer still, and how much fainter
# -- a locked cell's is
TEXT_OPACITY = 0.85
ZERO_TEXT_OPACITY = 0.4
LOCKED_TEXT_FACTOR = 0.45

# -- The switches a host can save and restore, with their defaults
DEFAULT_VIEW_STATE = {
    "hide_zero": True,
    "heatmap": False,
    "heat_alpha": 0.5,
    "flat": True,
    "operation": "percent",
}


# ----------------------------------------------------------------------------------------------------------------------
class Operation(enum.Enum):
    """
    What the slider and the amount buttons do to the selected cells.

    ADD adds the amount to each cell. PERCENT adds the amount times each cell's
    own value, so 0.1 adds 10%. SET sets each cell to the amount.
    """
    ADD = "add"
    PERCENT = "percent"
    SET = "set"


# ----------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class WeightTableData:
    """
    Everything the table shows. It holds no Qt and no knowledge of where the
    numbers came from.

    Only values, row_labels and column_labels must be given. The optional
    arrays are filled in by __post_init__ when they are None, so after
    construction every field is set.

    Attributes:
        values: The (rows, columns) numbers.
        row_labels: The text of each row's header.
        column_labels: The text of each column's header.
        row_groups: The bands down the left, as [(label, start, stop), ...]
            with stop exclusive. None gives one unnamed group of every row.
        column_parents: Each column's parent column, -1 for none. When given,
            the columns can be ordered as a hierarchy as well as A to Z.
        row_locks: (rows,) bool, True where a whole row is locked.
        column_locks: (columns,) bool, True where a whole column is locked.
        cell_locks: (rows, columns) bool, True where one cell is locked.
        available: (rows, columns) bool, False where a cell does not exist,
            such as a bone which is not in one mesh's skin. Those cells are
            drawn blank and never change.
        row_sum: When set, every edit keeps each row adding up to this, by
            rescaling the row's other unlocked cells. None for plain numbers.

    """
    values: np.ndarray
    row_labels: list
    column_labels: list
    row_groups: list = None
    column_parents: np.ndarray = None
    row_locks: np.ndarray = None
    column_locks: np.ndarray = None
    cell_locks: np.ndarray = None
    available: np.ndarray = None
    row_sum: float = None

    # ------------------------------------------------------------------------------------------------------------------
    def __post_init__(self):
        """
        Copies the arrays into the types the table works with, fills in the
        optional fields which were not given, and checks every shape.

        """
        self.values = np.array(self.values, dtype=np.float64, ndmin=2)
        if self.values.size == 0:
            self.values = self.values.reshape(len(self.row_labels), len(self.column_labels))

        row_count, column_count = self.values.shape
        self.row_labels = list(self.row_labels)
        self.column_labels = list(self.column_labels)

        if len(self.row_labels) != row_count or len(self.column_labels) != column_count:
            raise ValueError(
                f"Got {len(self.row_labels)} row and {len(self.column_labels)} column labels "
                f"for values of shape {self.values.shape}",
            )

        if self.row_groups is None:
            self.row_groups = [("", 0, row_count)] if row_count else []

        self.row_groups = [
            (str(label), int(start), int(stop))
            for label, start, stop in self.row_groups
        ]

        if self.column_parents is not None:
            self.column_parents = np.asarray(self.column_parents, dtype=np.int64).reshape(column_count)

        self.row_locks = _mask(value=self.row_locks, shape=(row_count,))
        self.column_locks = _mask(value=self.column_locks, shape=(column_count,))
        self.cell_locks = _mask(value=self.cell_locks, shape=(row_count, column_count))
        self.available = _mask(value=self.available, shape=(row_count, column_count), default=True)

        if self.row_sum is not None:
            self.row_sum = float(self.row_sum)

    # ------------------------------------------------------------------------------------------------------------------
    def row_count(self) -> int:
        """
        Gives the number of rows.

        Returns:
            The row count.

        """
        return self.values.shape[0]

    # ------------------------------------------------------------------------------------------------------------------
    def column_count(self) -> int:
        """
        Gives the number of columns.

        Returns:
            The column count.

        """
        return self.values.shape[1]

    # ------------------------------------------------------------------------------------------------------------------
    def locked(self) -> np.ndarray:
        """
        Gives every cell which may not change: its row, column or cell is
        locked, or it does not exist.

        Returns:
            A (rows, columns) bool array.

        """
        return self.cell_locks | self.row_locks[:, None] | self.column_locks[None, :] | ~self.available


# ----------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class EditResult:
    """
    What apply_edit worked out.

    Attributes:
        rows: The rows the edit touched, sorted and unique.
        block: The (len(rows), columns) new values of those rows.
        limited: The rows the edit could not change all the way, because of
            locks or the row sum.

    """
    rows: np.ndarray
    block: np.ndarray
    limited: np.ndarray


# ----------------------------------------------------------------------------------------------------------------------
def _mask(value, shape: tuple, default: bool = False) -> np.ndarray:
    """
    Gives a bool array of the given shape, from the given value or filled
    with the default when there is none.

    Args:
        value: An array like of bools, or None.
        shape: The shape the mask must have.
        default: What to fill a mask with when value is None.

    Returns:
        A new bool array.

    """
    if value is None:
        return np.full(shape, default, dtype=bool)

    return np.array(value, dtype=bool).reshape(shape)


# ----------------------------------------------------------------------------------------------------------------------
def apply_edit(
        values: np.ndarray,
        rows: np.ndarray,
        columns: np.ndarray,
        operation: Operation,
        amount: float,
        locked: np.ndarray,
        start: np.ndarray = None,
        row_sum: float = None,
) -> EditResult:
    """
    Works out an edit of some cells, leaving values untouched.

    Locked cells never change. With a row_sum, each touched row is kept adding
    up to it: the edited cells are scaled down if they would go over what the
    locked cells leave, and the row's other unlocked cells are rescaled to fill
    the rest. If they are all zero there is nothing to rescale, so the edited
    cells keep the weight instead.

    Args:
        values: The (rows, columns) values now.
        rows: The row of each cell to edit.
        columns: The column of each cell to edit, parallel to rows.
        operation: What to do to the cells.
        amount: The amount, as the operation reads it.
        locked: The (rows, columns) cells which may not change.
        start: Each cell's value to measure from, parallel to rows. None
            measures from values. A drag passes the values from before it
            began, so the result does not drift as it goes.
        row_sum: What each row must add up to, or None for plain numbers.

    Returns:
        The EditResult.

    """
    rows = np.asarray(rows, dtype=np.int64)
    columns = np.asarray(columns, dtype=np.int64)
    column_count = values.shape[1]

    touched, place = np.unique(rows, return_inverse=True)
    block = values[touched].astype(np.float64)
    target = block.copy()

    if not len(rows):
        return EditResult(rows=touched, block=block, limited=np.zeros(0, dtype=np.int64))

    # -- What each cell is asked to become
    base = block[place, columns] if start is None else np.asarray(start, dtype=np.float64)
    if operation is Operation.ADD:
        wanted = base + amount
    elif operation is Operation.PERCENT:
        wanted = base + base * amount
    else:
        wanted = np.full(len(rows), float(amount))

    if row_sum is not None:
        wanted = np.clip(wanted, 0.0, row_sum)

    target[place, columns] = wanted

    # -- A locked cell keeps its value. Asking one to change limits its row
    held = locked[touched]
    edited = np.zeros(block.shape, dtype=bool)
    edited[place, columns] = True
    limited = np.any(edited & held & (np.abs(target - block) > EPSILON), axis=1)

    edited &= ~held
    target = np.where(edited, target, block)

    if row_sum is None:
        return EditResult(rows=touched, block=target, limited=touched[limited])

    # -- The locked cells take their share first, and the edited cells may
    # -- have at most what is left
    fixed = np.where(held, block, 0.0).sum(axis=1)
    budget = np.maximum(row_sum - fixed, 0.0)
    edited_sum = np.where(edited, target, 0.0).sum(axis=1)

    over = edited_sum > budget + EPSILON
    scale = np.ones(len(touched))
    scale[over] = budget[over] / edited_sum[over]
    target = np.where(edited, target * scale[:, None], target)
    edited_sum = np.minimum(edited_sum, budget)

    # -- The other unlocked cells share what is left, in proportion to the
    # -- values they had
    others = ~edited & ~held
    others_sum = np.where(others, block, 0.0).sum(axis=1)
    left_over = budget - edited_sum
    can_share = others_sum > EPSILON

    share = np.zeros(len(touched))
    share[can_share] = left_over[can_share] / others_sum[can_share]
    target = np.where(others & can_share[:, None], block * share[:, None], target)

    # -- With nowhere for the left over weight to go, the edited cells keep it,
    # -- and when they have nothing to scale the row stays as it was
    stuck = ~can_share & (left_over > EPSILON)
    if np.any(stuck):
        stuck_sum = np.where(edited, target, 0.0).sum(axis=1)
        grow = stuck & (stuck_sum > EPSILON)
        revert = stuck & ~grow

        factor = np.ones(len(touched))
        factor[grow] = budget[grow] / stuck_sum[grow]
        target = np.where(edited & grow[:, None], target * factor[:, None], target)
        target[revert] = block[revert]

    limited |= over | stuck

    # -- Keep the column count even for an empty block
    target = target.reshape(len(touched), column_count)
    return EditResult(rows=touched, block=target, limited=touched[limited])


# ----------------------------------------------------------------------------------------------------------------------
def column_order(labels: list, parents: np.ndarray = None, flat: bool = True) -> tuple:
    """
    Gives the columns in the order they are shown, and each one's depth.

    Sorted A to Z (case aside first, then case, so the order never ties), or
    depth first through the hierarchy with children in column order. Without
    parents, the hierarchy order is the A to Z order.

    Args:
        labels: Each column's label.
        parents: Each column's parent column, -1 for none, or None.
        flat: True for A to Z.

    Returns:
        ((columns,) int64 column order, (columns,) int32 depths).

    """
    count = len(labels)
    depth = np.zeros(count, dtype=np.int32)

    if flat or parents is None:
        order = sorted(
            range(count),
            key=lambda column: (labels[column].lower(), labels[column]),
        )
        return np.asarray(order, dtype=np.int64), depth

    # -- Each column's children in column order, and the columns with no parent
    children = [
        []
        for _ in range(count)
    ]
    roots = []
    for column in range(count):
        parent = int(parents[column])
        if 0 <= parent < count and parent != column:
            children[parent].append(column)
        else:
            roots.append(column)

    # -- Depth first, so each column follows its parent with its whole subtree.
    # -- Seen guards against a loop in the parents
    order = []
    seen = np.zeros(count, dtype=bool)
    pending = [
        (column, 0)
        for column in reversed(roots)
    ]
    while pending:
        column, level = pending.pop()
        if seen[column]:
            continue

        seen[column] = True
        order.append(column)
        depth[column] = level
        for child in reversed(children[column]):
            pending.append((child, level + 1))

    # -- Columns caught in a loop have no root, so they go last
    for column in range(count):
        if not seen[column]:
            order.append(column)

    return np.asarray(order, dtype=np.int64), depth


# ----------------------------------------------------------------------------------------------------------------------
def used_columns(values: np.ndarray, available: np.ndarray = None) -> np.ndarray:
    """
    Gives the columns with a value other than zero in any row.

    Args:
        values: The (rows, columns) values.
        available: The (rows, columns) cells which exist, or None for all.

    Returns:
        A (columns,) bool array.

    """
    non_zero = np.abs(values) > EPSILON
    if available is not None:
        non_zero &= available

    return np.any(non_zero, axis=0)


# ----------------------------------------------------------------------------------------------------------------------
def heat_lut(ramp: list, steps: int = 256) -> list:
    """
    Spreads the heat ramp's colours evenly from 0 to 1 and samples it.

    Args:
        ramp: The colours, as anything QColor takes.
        steps: How many samples to take.

    Returns:
        A list of steps QColors.

    """
    colours = [
        QtGui.QColor(colour)
        for colour in ramp
    ]
    if len(colours) == 1:
        colours = colours * 2

    channels = np.array(
        [
            (colour.redF(), colour.greenF(), colour.blueF())
            for colour in colours
        ],
    )
    stops = np.linspace(0.0, 1.0, len(colours))
    samples = np.linspace(0.0, 1.0, steps)

    lut = []
    for sample in samples:
        red, green, blue = [
            float(np.interp(sample, stops, channels[:, channel]))
            for channel in range(3)
        ]
        lut.append(QtGui.QColor.fromRgbF(red, green, blue))

    return lut


# ----------------------------------------------------------------------------------------------------------------------
def cell_text(value: float, decimals: int = DECIMALS) -> str:
    """
    Gives a cell's text: "0.0" for zero, otherwise the value to the given
    number of decimals.

    Args:
        value: The cell's value.
        decimals: The digits after the point.

    Returns:
        The text.

    """
    if abs(value) < 0.5 * 10 ** -decimals:
        return "0.0"

    return f"{value:.{decimals}f}"


# ----------------------------------------------------------------------------------------------------------------------
def draw_padlock(painter: QtGui.QPainter, rect: QtCore.QRectF, locked: bool, colour: QtGui.QColor):
    """
    Draws a padlock, closed or open, filling the given square.

    Args:
        painter: The painter to draw with.
        rect: The square to draw in.
        locked: True for a closed padlock.
        colour: The colour to draw it in.

    """
    painter.save()
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

    size = rect.width()
    body = QtCore.QRectF(
        rect.left() + size * 0.15,
        rect.top() + size * 0.45,
        size * 0.7,
        size * 0.55,
    )

    # -- The shackle, lifted and shifted right when open
    shackle_width = size * 0.46
    shift = 0.0 if locked else size * 0.28
    lift = 0.0 if locked else size * 0.12
    shackle = QtCore.QRectF(
        body.center().x() - shackle_width * 0.5 + shift,
        rect.top() - lift,
        shackle_width,
        size * 0.8,
    )

    pen = QtGui.QPen(colour, max(1.4, size * 0.12))
    painter.setPen(pen)
    painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
    painter.drawArc(shackle, 0, 180 * 16)

    # -- The shackle's legs, down into the body
    middle = shackle.top() + shackle.height() * 0.5
    painter.drawLine(QtCore.QPointF(shackle.left(), middle), QtCore.QPointF(shackle.left(), body.top()))
    if locked:
        painter.drawLine(QtCore.QPointF(shackle.right(), middle), QtCore.QPointF(shackle.right(), body.top()))

    painter.setPen(QtCore.Qt.PenStyle.NoPen)
    painter.setBrush(colour)
    painter.drawRoundedRect(body, size * 0.08, size * 0.08)
    painter.restore()


# ----------------------------------------------------------------------------------------------------------------------
class _TableModel(QtCore.QAbstractTableModel):
    """
    A view over the widget's WeightTableData. Rows are the data's rows;
    columns are the shown columns, which map to data columns through
    columns, so hiding and re-ordering never copies the values.
    """

    # -- A value typed into a cell, as (row, shown column, value)
    typed = QtCore.Signal(int, int, float)

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, parent: QtCore.QObject = None):
        """
        Starts empty.

        Args:
            parent: The Qt parent.

        """
        super().__init__(parent)

        self.data_ = WeightTableData(
            values=np.zeros((0, 0)),
            row_labels=[],
            column_labels=[],
        )
        self.columns = np.zeros(0, dtype=np.int64)
        self.locked = np.zeros((0, 0), dtype=bool)
        self.limited = np.zeros(0, dtype=bool)
        self.decimals = DECIMALS

    # ------------------------------------------------------------------------------------------------------------------
    def reset(self, data: WeightTableData, columns: np.ndarray):
        """
        Shows new data, or the same data with different columns.

        Args:
            data: The data.
            columns: The data column of each shown column.

        """
        self.beginResetModel()
        self.data_ = data
        self.columns = np.asarray(columns, dtype=np.int64)
        self.locked = data.locked()
        if len(self.limited) != data.row_count():
            self.limited = np.zeros(data.row_count(), dtype=bool)
        self.endResetModel()

    # ------------------------------------------------------------------------------------------------------------------
    def rows_changed(self, rows: np.ndarray):
        """
        Repaints some rows after their values changed.

        Args:
            rows: The rows, sorted.

        """
        if not len(rows) or not len(self.columns):
            return

        self.dataChanged.emit(
            self.index(int(rows[0]), 0),
            self.index(int(rows[-1]), len(self.columns) - 1),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def everything_changed(self):
        """
        Repaints every cell and both headers, such as after the locks changed.

        """
        self.locked = self.data_.locked()
        if self.rowCount() and self.columnCount():
            self.dataChanged.emit(
                self.index(0, 0),
                self.index(self.rowCount() - 1, self.columnCount() - 1),
            )

        if self.rowCount():
            self.headerDataChanged.emit(QtCore.Qt.Orientation.Vertical, 0, self.rowCount() - 1)

        if self.columnCount():
            self.headerDataChanged.emit(QtCore.Qt.Orientation.Horizontal, 0, self.columnCount() - 1)

    # ------------------------------------------------------------------------------------------------------------------
    def data_column(self, column: int) -> int:
        """
        Gives the data column a shown column shows.

        Args:
            column: The shown column.

        Returns:
            The data column.

        """
        return int(self.columns[column])

    # ------------------------------------------------------------------------------------------------------------------
    def rowCount(self, parent=QtCore.QModelIndex()) -> int:
        """
        Gives the number of rows. Qt's signature.

        Args:
            parent: Not used: the table is flat.

        Returns:
            The row count.

        """
        if parent.isValid():
            return 0

        return self.data_.row_count()

    # ------------------------------------------------------------------------------------------------------------------
    def columnCount(self, parent=QtCore.QModelIndex()) -> int:
        """
        Gives the number of shown columns. Qt's signature.

        Args:
            parent: Not used: the table is flat.

        Returns:
            The shown column count.

        """
        if parent.isValid():
            return 0

        return len(self.columns)

    # ------------------------------------------------------------------------------------------------------------------
    def flags(self, index: QtCore.QModelIndex) -> QtCore.Qt.ItemFlag:
        """
        Every cell can be selected; cells which exist can be typed into.

        Args:
            index: The cell.

        Returns:
            The cell's flags.

        """
        flags = QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable
        if self.data_.available[index.row(), self.data_column(index.column())]:
            flags |= QtCore.Qt.ItemFlag.ItemIsEditable

        return flags

    # ------------------------------------------------------------------------------------------------------------------
    def data(self, index: QtCore.QModelIndex, role=QtCore.Qt.ItemDataRole.DisplayRole):
        """
        Gives a cell's text to show, or its value to edit.

        Args:
            index: The cell.
            role: What is asked for.

        Returns:
            The text, the value, or None.

        """
        if not index.isValid():
            return None

        value = float(self.data_.values[index.row(), self.data_column(index.column())])

        if role == QtCore.Qt.ItemDataRole.DisplayRole:
            return cell_text(value=value, decimals=self.decimals)

        if role == QtCore.Qt.ItemDataRole.EditRole:
            return value

        return None

    # ------------------------------------------------------------------------------------------------------------------
    def setData(self, index: QtCore.QModelIndex, value, role=QtCore.Qt.ItemDataRole.EditRole) -> bool:
        """
        Passes a typed value on through typed, rather than storing it: the
        widget sets every selected cell to it.

        Args:
            index: The cell typed into.
            value: The text or number typed.
            role: Only EditRole is handled.

        Returns:
            True if the value was a number.

        """
        if role != QtCore.Qt.ItemDataRole.EditRole or not index.isValid():
            return False

        try:
            number = float(value)
        except (TypeError, ValueError):
            return False

        self.typed.emit(index.row(), index.column(), number)
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def headerData(self, section: int, orientation, role=QtCore.Qt.ItemDataRole.DisplayRole):
        """
        Gives a row's or a column's label.

        Args:
            section: The row, or the shown column.
            orientation: Horizontal for columns, Vertical for rows.
            role: Only DisplayRole is handled.

        Returns:
            The label, or None.

        """
        if role != QtCore.Qt.ItemDataRole.DisplayRole:
            return None

        if orientation == QtCore.Qt.Orientation.Horizontal:
            if section >= len(self.columns):
                return None
            return self.data_.column_labels[self.data_column(section)]

        if section >= self.data_.row_count():
            return None

        return self.data_.row_labels[section]


# ----------------------------------------------------------------------------------------------------------------------
class _CellDelegate(QtWidgets.QStyledItemDelegate):
    """
    Draws a cell: its fill (the heatmap colour when on), hatching when locked,
    the number, the selection and a black border. Typing a value uses a line
    edit which only takes numbers.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, widget: "WeightTableWidget"):
        """
        Keeps the widget, for its model and colours.

        Args:
            widget: The WeightTableWidget the cells belong to.

        """
        super().__init__(widget)
        self._widget = widget

    # ------------------------------------------------------------------------------------------------------------------
    def paint(self, painter: QtGui.QPainter, option: QtWidgets.QStyleOptionViewItem, index: QtCore.QModelIndex):
        """
        Draws one cell.

        Args:
            painter: The painter.
            option: Where and how to draw it.
            index: The cell.

        """
        widget = self._widget
        model = widget.model()
        row = index.row()
        column = model.data_column(index.column())
        rect = QtCore.QRectF(option.rect)

        painter.save()

        # -- A cell which does not exist is just a dark block
        if not model.data_.available[row, column]:
            painter.fillRect(rect, QtGui.QColor(UNAVAILABLE_COLOUR))
            self._draw_border(painter=painter, rect=rect)
            painter.restore()
            return

        value = float(model.data_.values[row, column])
        locked = bool(model.locked[row, column])
        painter.fillRect(rect, widget.cell_colour(value=value))

        if locked:
            hatch = QtGui.QColor(TEXT_COLOUR)
            hatch.setAlphaF(0.12)
            painter.fillRect(rect, QtGui.QBrush(hatch, QtCore.Qt.BrushStyle.BDiagPattern))

        if option.state & QtWidgets.QStyle.StateFlag.State_Selected:
            selection = QtGui.QColor(widget.accent())
            selection.setAlphaF(0.3)
            painter.fillRect(rect, selection)

        # -- The number, softer for zero and fainter again when locked
        text = cell_text(value=value, decimals=model.decimals)
        opacity = ZERO_TEXT_OPACITY if text == "0.0" else TEXT_OPACITY
        if locked:
            opacity *= LOCKED_TEXT_FACTOR

        colour = QtGui.QColor(TEXT_COLOUR)
        colour.setAlphaF(opacity)
        painter.setPen(colour)
        painter.setFont(option.font)
        painter.drawText(
            rect.adjusted(2, 0, -4, 0),
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter,
            text,
        )

        self._draw_border(painter=painter, rect=rect)
        painter.restore()

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _draw_border(painter: QtGui.QPainter, rect: QtCore.QRectF):
        """
        Draws the black line along a cell's right and bottom edges, so
        neighbouring cells share one line.

        Args:
            painter: The painter.
            rect: The cell's rectangle.

        """
        painter.setPen(QtGui.QPen(QtGui.QColor(BORDER_COLOUR), 1))
        painter.drawLine(
            QtCore.QPointF(rect.right(), rect.top()),
            QtCore.QPointF(rect.right(), rect.bottom()),
        )
        painter.drawLine(
            QtCore.QPointF(rect.left(), rect.bottom()),
            QtCore.QPointF(rect.right(), rect.bottom()),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def createEditor(self, parent: QtWidgets.QWidget, option, index: QtCore.QModelIndex) -> QtWidgets.QWidget:
        """
        Builds the line edit a value is typed into.

        Args:
            parent: The editor's parent.
            option: Not used.
            index: Not used.

        Returns:
            The line edit.

        """
        editor = QtWidgets.QLineEdit(parent)
        editor.setValidator(QtGui.QDoubleValidator(editor))
        editor.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        return editor

    # ------------------------------------------------------------------------------------------------------------------
    def setEditorData(self, editor: QtWidgets.QWidget, index: QtCore.QModelIndex):
        """
        Starts the line edit with the cell's value, all selected.

        Args:
            editor: The line edit.
            index: The cell.

        """
        value = index.data(QtCore.Qt.ItemDataRole.EditRole)
        editor.setText(f"{value:.{self._widget.model().decimals}f}")
        editor.selectAll()

    # ------------------------------------------------------------------------------------------------------------------
    def setModelData(self, editor: QtWidgets.QWidget, model: QtCore.QAbstractItemModel, index: QtCore.QModelIndex):
        """
        Hands the typed text to the model, which passes it on as typed.

        Args:
            editor: The line edit.
            model: The model.
            index: The cell.

        """
        text = editor.text().strip().replace(",", ".")
        if text:
            model.setData(index, text, QtCore.Qt.ItemDataRole.EditRole)


# ----------------------------------------------------------------------------------------------------------------------
class _LockHeader(QtWidgets.QHeaderView):
    """
    A header with a padlock on each section. Clicking the padlock emits
    lock_clicked rather than selecting the section.
    """

    # -- The section whose padlock was clicked
    lock_clicked = QtCore.Signal(int)

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, orientation, widget: "WeightTableWidget"):
        """
        Sets the header up with fixed sections.

        Args:
            orientation: Horizontal for the column header, Vertical for the rows.
            widget: The WeightTableWidget, for its model and colours.

        """
        super().__init__(orientation, widget)
        self._widget = widget
        self.setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Fixed)
        self.setSectionsClickable(True)
        self.setHighlightSections(False)
        self.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)

    # ------------------------------------------------------------------------------------------------------------------
    def section_rect(self, logical: int) -> QtCore.QRect:
        """
        Gives where a section is drawn, in the header's viewport.

        Args:
            logical: The section.

        Returns:
            The rectangle.

        """
        position = self.sectionViewportPosition(logical)
        size = self.sectionSize(logical)
        if self.orientation() == QtCore.Qt.Orientation.Horizontal:
            return QtCore.QRect(position, 0, size, self.height())

        return QtCore.QRect(0, position, self.width(), size)

    # ------------------------------------------------------------------------------------------------------------------
    def lock_rect(self, rect: QtCore.QRect) -> QtCore.QRectF:
        """
        Gives where a section's padlock sits. Subclasses place it.

        Args:
            rect: The section's rectangle.

        Returns:
            The padlock's square.

        """
        raise NotImplementedError

    # ------------------------------------------------------------------------------------------------------------------
    def is_locked(self, logical: int) -> bool:
        """
        Gives whether a section is locked. Subclasses read it from the data.

        Args:
            logical: The section.

        Returns:
            True when locked.

        """
        raise NotImplementedError

    # ------------------------------------------------------------------------------------------------------------------
    def mousePressEvent(self, event: QtGui.QMouseEvent):
        """
        Emits lock_clicked for a left click on a padlock; anything else selects
        as usual.

        Args:
            event: The mouse event.

        """
        point = event.position().toPoint()
        logical = self.logicalIndexAt(point)

        if event.button() == QtCore.Qt.MouseButton.LeftButton and logical >= 0:
            hit = self.lock_rect(rect=self.section_rect(logical=logical)).adjusted(-3, -3, 3, 3)
            if hit.contains(QtCore.QPointF(point)):
                self.lock_clicked.emit(logical)
                event.accept()
                return

        super().mousePressEvent(event)

    # ------------------------------------------------------------------------------------------------------------------
    def draw_lock(self, painter: QtGui.QPainter, rect: QtCore.QRect, logical: int):
        """
        Draws a section's padlock: the accent colour when locked, green when not.

        Args:
            painter: The painter.
            rect: The section's rectangle.
            logical: The section.

        """
        locked = self.is_locked(logical=logical)
        colour = self._widget.accent() if locked else QtGui.QColor(UNLOCKED_COLOUR)
        draw_padlock(
            painter=painter,
            rect=self.lock_rect(rect=rect),
            locked=locked,
            colour=colour,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def draw_background(self, painter: QtGui.QPainter, rect: QtCore.QRect):
        """
        Fills a section with the header colour and a black edge.

        Args:
            painter: The painter.
            rect: The section's rectangle.

        """
        painter.fillRect(rect, self.palette().color(QtGui.QPalette.ColorRole.Window).lighter(115))
        painter.setPen(QtGui.QPen(QtGui.QColor(BORDER_COLOUR), 1))
        painter.drawLine(rect.topRight(), rect.bottomRight())
        painter.drawLine(rect.bottomLeft(), rect.bottomRight())


# ----------------------------------------------------------------------------------------------------------------------
class _ColumnHeader(_LockHeader):
    """
    The column header: each name turned NAME_ANGLE degrees up from the
    horizontal so the columns stay narrow, with the padlock under it. The names
    are drawn in a second pass over every section, as they lean over their
    neighbours.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, widget: "WeightTableWidget"):
        """
        Builds the header.

        Args:
            widget: The WeightTableWidget.

        """
        super().__init__(QtCore.Qt.Orientation.Horizontal, widget)
        self.setDefaultSectionSize(COLUMN_WIDTH)
        self.setMinimumSectionSize(COLUMN_WIDTH // 2)

    # ------------------------------------------------------------------------------------------------------------------
    def sizeHint(self) -> QtCore.QSize:
        """
        Is tall enough for the longest name at NAME_ANGLE, up to
        MAX_HEADER_HEIGHT, plus the padlock line.

        Returns:
            The size.

        """
        hint = super().sizeHint()
        metrics = self.fontMetrics()
        longest = 0
        model = self.model()
        if model is not None:
            for column in range(model.columnCount()):
                longest = max(longest, metrics.horizontalAdvance(str(model.headerData(column, self.orientation()))))

        rise = longest * np.sin(np.radians(NAME_ANGLE)) + metrics.height()
        height = int(min(MAX_HEADER_HEIGHT, rise + LOCK + 19))
        return QtCore.QSize(hint.width(), max(height, LOCK + 28))

    # ------------------------------------------------------------------------------------------------------------------
    def lock_rect(self, rect: QtCore.QRect) -> QtCore.QRectF:
        """
        Places the padlock near the bottom left of the column.

        Args:
            rect: The section's rectangle.

        Returns:
            The padlock's square.

        """
        return QtCore.QRectF(rect.left() + 12, rect.bottom() - LOCK - 4, LOCK, LOCK)

    # ------------------------------------------------------------------------------------------------------------------
    def is_locked(self, logical: int) -> bool:
        """
        Gives whether a shown column is locked.

        Args:
            logical: The shown column.

        Returns:
            True when locked.

        """
        model = self._widget.model()
        return bool(model.data_.column_locks[model.data_column(logical)])

    # ------------------------------------------------------------------------------------------------------------------
    def paintSection(self, painter: QtGui.QPainter, rect: QtCore.QRect, logical: int):
        """
        Draws a column's background and padlock; paintEvent adds the names.

        Args:
            painter: The painter.
            rect: The section's rectangle.
            logical: The shown column.

        """
        painter.save()
        self.draw_background(painter=painter, rect=rect)
        self.draw_lock(painter=painter, rect=rect, logical=logical)
        painter.restore()

    # ------------------------------------------------------------------------------------------------------------------
    def paintEvent(self, event: QtGui.QPaintEvent):
        """
        Draws the sections, then every visible name, turned, over them.

        Args:
            event: The paint event.

        """
        super().paintEvent(event)

        model = self.model()
        if model is None or not model.columnCount():
            return

        painter = QtGui.QPainter(self.viewport())
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing, True)
        painter.setPen(QtGui.QColor(TEXT_COLOUR))
        metrics = self.fontMetrics()

        # -- Names lean right, so one starting just left of the view can still show
        first = max(0, self.visualIndexAt(0) - 2)
        last = self.visualIndexAt(self.viewport().width())
        last = model.columnCount() - 1 if last < 0 else last

        for visual in range(first, last + 1):
            logical = self.logicalIndex(visual)
            rect = self.section_rect(logical=logical)
            label = str(model.headerData(logical, self.orientation()))

            painter.save()
            painter.translate(rect.left() + rect.width() * 0.5 - 3, rect.bottom() - LOCK - 13)
            painter.rotate(-NAME_ANGLE)
            painter.drawText(QtCore.QPointF(0, metrics.ascent() * 0.5), label)
            painter.restore()

        painter.end()


# ----------------------------------------------------------------------------------------------------------------------
class _RowHeader(_LockHeader):
    """
    The row header: a band down the left naming each group, then each row's
    padlock and label. A row the last edit could not change all the way has its
    label tinted red.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, widget: "WeightTableWidget"):
        """
        Builds the header.

        Args:
            widget: The WeightTableWidget.

        """
        super().__init__(QtCore.Qt.Orientation.Vertical, widget)
        self.setDefaultSectionSize(ROW_HEIGHT)
        self.setMinimumSectionSize(ROW_HEIGHT)

    # ------------------------------------------------------------------------------------------------------------------
    def sizeHint(self) -> QtCore.QSize:
        """
        Is wide enough for the band, the padlock and the longest label.

        Returns:
            The size.

        """
        hint = super().sizeHint()
        label_width = ROW_LABEL_WIDTH
        model = self.model()
        if model is not None and model.rowCount():
            label_width = max(label_width, self.fontMetrics().horizontalAdvance(str(model.rowCount() - 1)) + 8)

        return QtCore.QSize(BAND + LOCK + 8 + label_width, hint.height())

    # ------------------------------------------------------------------------------------------------------------------
    def lock_rect(self, rect: QtCore.QRect) -> QtCore.QRectF:
        """
        Places the padlock just right of the band.

        Args:
            rect: The section's rectangle.

        Returns:
            The padlock's square.

        """
        return QtCore.QRectF(rect.left() + BAND + 4, rect.center().y() - LOCK * 0.5 - 1, LOCK, LOCK)

    # ------------------------------------------------------------------------------------------------------------------
    def is_locked(self, logical: int) -> bool:
        """
        Gives whether a row is locked.

        Args:
            logical: The row.

        Returns:
            True when locked.

        """
        return bool(self._widget.model().data_.row_locks[logical])

    # ------------------------------------------------------------------------------------------------------------------
    def paintSection(self, painter: QtGui.QPainter, rect: QtCore.QRect, logical: int):
        """
        Draws a row's background, padlock and label; paintEvent adds the band.

        Args:
            painter: The painter.
            rect: The section's rectangle.
            logical: The row.

        """
        model = self._widget.model()
        painter.save()

        body = rect.adjusted(BAND, 0, 0, 0)
        self.draw_background(painter=painter, rect=body)
        self.draw_lock(painter=painter, rect=rect, logical=logical)

        limited = logical < len(model.limited) and model.limited[logical]
        painter.setPen(QtGui.QColor(LIMITED_COLOUR if limited else TEXT_COLOUR))
        painter.drawText(
            body.adjusted(0, 0, -4, 0),
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter,
            str(model.headerData(logical, self.orientation())),
        )
        painter.restore()

    # ------------------------------------------------------------------------------------------------------------------
    def paintEvent(self, event: QtGui.QPaintEvent):
        """
        Draws the rows, then the band of each visible group, its label turned
        to read downwards and kept in view while its rows are.

        Args:
            event: The paint event.

        """
        super().paintEvent(event)

        model = self.model()
        if model is None or not model.rowCount():
            return

        painter = QtGui.QPainter(self.viewport())
        painter.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing, True)
        height = self.viewport().height()
        background = self.palette().color(QtGui.QPalette.ColorRole.Window)

        for label, start, stop in model.data_.row_groups:
            if stop <= start:
                continue

            top = self.sectionViewportPosition(start)
            bottom = self.sectionViewportPosition(stop - 1) + self.sectionSize(stop - 1)
            if bottom < 0 or top > height:
                continue

            band = QtCore.QRect(0, top, BAND, bottom - top)
            painter.fillRect(band, background)
            painter.setPen(QtGui.QPen(QtGui.QColor(BORDER_COLOUR), 1))
            painter.drawLine(band.topRight(), band.bottomRight())
            painter.drawLine(band.bottomLeft(), band.bottomRight())

            # -- The label starts at the top of the group's visible part
            visible_top = max(top, 0) + 4
            painter.save()
            painter.setClipRect(band)
            painter.setPen(self._widget.accent())
            painter.translate(BAND * 0.5 - self.fontMetrics().height() * 0.5 + 2, visible_top)
            painter.rotate(90)
            painter.drawText(QtCore.QPointF(0, 0), label)
            painter.restore()

        painter.end()


# ----------------------------------------------------------------------------------------------------------------------
class _TableView(QtWidgets.QTableView):
    """
    The table itself: box-selection with the left button, a sideways middle
    drag to add to the selected cells, Enter to type a value and Esc to cancel
    a drag.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, widget: "WeightTableWidget"):
        """
        Builds the view with the widget's headers.

        Args:
            widget: The WeightTableWidget.

        """
        super().__init__(widget)
        self._widget = widget

        # -- The middle drag in progress: the last x and the amount so far
        self._drag_x = None
        self._drag_amount = 0.0

        self.setHorizontalHeader(_ColumnHeader(widget=widget))
        self.setVerticalHeader(_RowHeader(widget=widget))
        self.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectItems)
        self.setHorizontalScrollMode(QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.DoubleClicked
            | QtWidgets.QAbstractItemView.EditTrigger.EditKeyPressed,
        )
        self.setShowGrid(False)
        self.setCornerButtonEnabled(False)
        self.setWordWrap(False)
        self.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)

    # ------------------------------------------------------------------------------------------------------------------
    def dragging(self) -> bool:
        """
        Gives whether a middle drag is in progress.

        Returns:
            True during a middle drag.

        """
        return self._drag_x is not None

    # ------------------------------------------------------------------------------------------------------------------
    def mousePressEvent(self, event: QtGui.QMouseEvent):
        """
        A middle press starts adding to the selected cells, first selecting the
        cell under the cursor if it is not already. Anything else is usual.

        Args:
            event: The mouse event.

        """
        if event.button() != QtCore.Qt.MouseButton.MiddleButton:
            super().mousePressEvent(event)
            return

        index = self.indexAt(event.position().toPoint())
        if not index.isValid():
            event.accept()
            return

        if not self.selectionModel().isSelected(index):
            self.selectionModel().setCurrentIndex(
                index,
                QtCore.QItemSelectionModel.SelectionFlag.ClearAndSelect,
            )

        self._drag_x = event.position().x()
        self._drag_amount = 0.0
        self._widget.begin_edit(operation=Operation.ADD)
        event.accept()

    # ------------------------------------------------------------------------------------------------------------------
    def mouseMoveEvent(self, event: QtGui.QMouseEvent):
        """
        During a middle drag, adds the distance moved since the last move,
        finer while Ctrl is held.

        Args:
            event: The mouse event.

        """
        if self._drag_x is None:
            super().mouseMoveEvent(event)
            return

        x = event.position().x()
        scale = ADD_PER_PIXEL * (FINE if event.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier else 1.0)
        self._drag_amount += (x - self._drag_x) * scale
        self._drag_x = x
        self._widget.preview_edit(amount=self._drag_amount)
        event.accept()

    # ------------------------------------------------------------------------------------------------------------------
    def mouseReleaseEvent(self, event: QtGui.QMouseEvent):
        """
        Ends a middle drag, keeping the edit.

        Args:
            event: The mouse event.

        """
        if event.button() != QtCore.Qt.MouseButton.MiddleButton or self._drag_x is None:
            super().mouseReleaseEvent(event)
            return

        self._drag_x = None
        self._widget.finish_edit()
        event.accept()

    # ------------------------------------------------------------------------------------------------------------------
    def keyPressEvent(self, event: QtGui.QKeyEvent):
        """
        Esc cancels a middle drag; Enter types a value into the current cell.

        Args:
            event: The key event.

        """
        key = event.key()
        if key == QtCore.Qt.Key.Key_Escape and self._drag_x is not None:
            self._drag_x = None
            self._widget.cancel_edit()
            event.accept()
            return

        is_enter = key in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter)
        if is_enter and self.state() != QtWidgets.QAbstractItemView.State.EditingState:
            index = self.currentIndex()
            if index.isValid():
                self.edit(index)
                event.accept()
                return

        super().keyPressEvent(event)


# ----------------------------------------------------------------------------------------------------------------------
def _paint_glyph(button: QtWidgets.QAbstractButton, painter: QtGui.QPainter, text: str, colour: QtGui.QColor):
    """
    Draws text centred in a button, for an icon which could not be found or
    for an amount.

    Args:
        button: The button.
        painter: The painter, active on the button.
        text: The text.
        colour: The colour to draw it in.

    """
    painter.save()
    painter.setPen(colour)
    painter.drawText(button.rect(), QtCore.Qt.AlignmentFlag.AlignCenter, text)
    painter.restore()


# ----------------------------------------------------------------------------------------------------------------------
def _paint_corner(button: QtWidgets.QAbstractButton, painter: QtGui.QPainter, colour: QtGui.QColor):
    """
    Draws the small triangle in a button's top right corner which marks it as
    one that acts on the table.

    Args:
        button: The button.
        painter: The painter, active on the button.
        colour: The colour to draw it in.

    """
    size = 6.0
    right = button.width() - 1.0
    triangle = QtGui.QPolygonF(
        [
            QtCore.QPointF(right - size, 1.0),
            QtCore.QPointF(right, 1.0),
            QtCore.QPointF(right, 1.0 + size),
        ],
    )
    painter.save()
    painter.setPen(QtCore.Qt.PenStyle.NoPen)
    painter.setBrush(colour)
    painter.drawPolygon(triangle)
    painter.restore()


# ----------------------------------------------------------------------------------------------------------------------
class _IconButton(LayeredIconButton):
    """
    A LayeredIconButton which shows its icon, or a text glyph when the icon
    file is missing, and fills with the accent while checked.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, name: str, icons: dict, accent: QtGui.QColor, tooltip: str, parent: QtWidgets.QWidget = None):
        """
        Builds the button.

        Args:
            name: The icon's name, a key of GLYPHS.
            icons: Icon name to file path.
            accent: The colour to tint with.
            tooltip: The tooltip.
            parent: The parent widget.

        """
        super().__init__(colour=accent, parent=parent)
        self._glyph = None
        self.setFixedSize(BUTTON, BUTTON)
        self.setToolTip(tooltip)

        path = icons.get(name)
        if path and os.path.exists(path):
            self.add_layered_icon(path)
        else:
            self._glyph = GLYPHS.get(name, name)

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_background(self, painter: QtGui.QPainter):
        """
        Paints the body, filled with a dim accent while checked.

        Args:
            painter: The painter, active on this button.

        """
        super()._paint_background(painter)
        if not self.isChecked():
            return

        fill = QtGui.QColor(self.colour())
        fill.setAlphaF(0.3)
        painter.setPen(QtGui.QPen(self.colour(), 1))
        painter.setBrush(fill)
        painter.drawRoundedRect(self._button_rect(), self.CORNER_RADIUS, self.CORNER_RADIUS)

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_content(self, painter: QtGui.QPainter):
        """
        Paints the glyph when there is no icon.

        Args:
            painter: The painter, active on this button.

        """
        if self._glyph:
            _paint_glyph(button=self, painter=painter, text=self._glyph, colour=self.colour())


# ----------------------------------------------------------------------------------------------------------------------
class _OrderButton(ChoiceButton):
    """
    The column order switch: A to Z or hierarchy. Shows a glyph for a choice
    whose icon file is missing.
    """

    # -- The icon name of each choice: True is A to Z, False the hierarchy
    NAMES = {
        True: "sort_az",
        False: "hierarchy",
    }

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, icons: dict, accent: QtGui.QColor, parent: QtWidgets.QWidget = None):
        """
        Builds the button with True (A to Z) and False (hierarchy) as choices.

        Args:
            icons: Icon name to file path.
            accent: The colour to tint with.
            parent: The parent widget.

        """
        choice_icons = {}
        for choice, name in self.NAMES.items():
            path = icons.get(name)
            if path and os.path.exists(path):
                choice_icons[choice] = path

        super().__init__(
            choices=[True, False],
            choice_icons=choice_icons,
            active_choice=True,
            colour=accent,
            parent=parent,
        )
        self.setFixedSize(BUTTON, BUTTON)
        self.active_choice_changed.connect(self._update_tooltip)
        self._update_tooltip(True)

    # ------------------------------------------------------------------------------------------------------------------
    def _update_tooltip(self, flat: bool):
        """
        Says what the order is and what clicking does.

        Args:
            flat: The active choice.

        """
        order = "A to Z" if flat else "Hierarchy"
        self.setToolTip(f"Column order: {order}. Click to switch")

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_content(self, painter: QtGui.QPainter):
        """
        Paints the active choice's icon, or its glyph when the icon is missing.

        Args:
            painter: The painter, active on this button.

        """
        if self.active_choice() in self.choice_icons():
            super()._paint_content(painter)
            return

        glyph = GLYPHS[self.NAMES[self.active_choice()]]
        _paint_glyph(button=self, painter=painter, text=glyph, colour=self.colour())


# ----------------------------------------------------------------------------------------------------------------------
class _AmountButton(DragButton):
    """
    A button which applies a fixed amount with the picked operation. It only
    clicks; dragging does nothing.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, amount: float, accent: QtGui.QColor, parent: QtWidgets.QWidget = None):
        """
        Builds the button.

        Args:
            amount: The amount it applies.
            accent: The colour of its text.
            parent: The parent widget.

        """
        super().__init__(value=0.0, min_value=0.0, max_value=0.0, colour=accent, parent=parent)
        self.amount = float(amount)
        self.setFixedSize(int(BUTTON * 1.5), BUTTON)
        self.setToolTip(f"Applies {self.text_of(amount=self.amount)} to every selected cell")

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def text_of(amount: float) -> str:
        """
        Gives an amount's label: whole numbers without a point.

        Args:
            amount: The amount.

        Returns:
            The label, such as "-1" or "0.05".

        """
        if float(amount).is_integer():
            return str(int(amount))

        return f"{amount:g}"

    # ------------------------------------------------------------------------------------------------------------------
    def mouseMoveEvent(self, event: QtGui.QMouseEvent):
        """
        Ignores dragging, so a wobbly click is still a click.

        Args:
            event: The mouse event.

        """
        event.accept()

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_content(self, painter: QtGui.QPainter):
        """
        Paints the amount and the corner marker.

        Args:
            painter: The painter, active on this button.

        """
        _paint_glyph(button=self, painter=painter, text=self.text_of(amount=self.amount), colour=self.colour())
        _paint_corner(button=self, painter=painter, colour=self.colour())


# ----------------------------------------------------------------------------------------------------------------------
class _Session:
    """
    The edit in progress: which cells, what they were, and how they change.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, rows: np.ndarray, columns: np.ndarray, operation: Operation, values: np.ndarray):
        """
        Remembers the cells and the values they start from.

        Args:
            rows: Each cell's row.
            columns: Each cell's data column, parallel to rows.
            operation: The operation.
            values: The (rows, columns) values before the edit.

        """
        self.rows = rows
        self.columns = columns
        self.operation = operation
        self.start = values[rows, columns].copy()
        self.touched = np.unique(rows)
        self.before = values[self.touched].copy()

        # -- The amount waiting for the throttle, and how long the last step took
        self.pending = None
        self.last_ms = 0.0


# ----------------------------------------------------------------------------------------------------------------------
class WeightTableWidget(QtWidgets.QWidget):
    """
    The weight table: the edit strip, the table and the footer.

    Give it data with set_data. It edits its own copy of the values and emits:

    - edit_started: an edit began.
    - values_previewed(rows): each live step of a drag changed these rows.
      Read them from values().
    - values_committed(rows, before, after): an edit finished. before and
      after are (len(rows), columns) arrays of those rows.
    - edit_cancelled(rows): a drag was cancelled and these rows put back.
    - locks_changed(kind, indices, locked): kind is "row", "column" or
      "cell". indices is an int array, or (rows, columns) arrays for cells.
    - view_changed(state): a switch changed; state is view_state().
    """
    edit_started = QtCore.Signal()
    values_previewed = QtCore.Signal(object)
    values_committed = QtCore.Signal(object, object, object)
    edit_cancelled = QtCore.Signal(object)
    locks_changed = QtCore.Signal(str, object, bool)
    view_changed = QtCore.Signal(dict)

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
            self,
            data: WeightTableData = None,
            accent=None,
            heat_ramp: list = None,
            icons: dict = None,
            amounts: tuple = AMOUNTS,
            decimals: int = DECIMALS,
            row_noun: tuple = ("row", "rows"),
            parent: QtWidgets.QWidget = None,
    ):
        """
        Builds the widget, empty unless data is given.

        Args:
            data: The WeightTableData to show, or None.
            accent: The colour of the buttons and the selection, as anything
                QColor takes. None for DEFAULT_ACCENT.
            heat_ramp: The heatmap's colours from 0 to 1. None for
                DEFAULT_HEAT_RAMP.
            icons: Icon name to file path, overriding the icons which ship
                with this module. See GLYPHS for the names.
            amounts: The amounts which get a button each.
            decimals: Digits after the point in a cell.
            row_noun: What a row is called, singular and plural, for the footer.
            parent: The parent widget.

        """
        super().__init__(parent)

        self._accent = QtGui.QColor(accent or DEFAULT_ACCENT)
        self._lut = heat_lut(ramp=heat_ramp or DEFAULT_HEAT_RAMP)
        self._row_noun = row_noun
        self._view = dict(DEFAULT_VIEW_STATE)
        self._status = ""
        self._session = None
        self._depth = np.zeros(0, dtype=np.int32)

        # -- The columns shown before the last change, so a column which drops
        # -- to zero stays until the rows change rather than jumping away
        self._kept_columns = np.zeros(0, dtype=bool)

        self._icons = {
            name: os.path.join(ICON_FOLDER, f"{name}.svg")
            for name in GLYPHS
        }
        self._icons.update(icons or {})

        self._model = _TableModel(self)
        self._model.decimals = decimals
        self._model.typed.connect(self._on_typed)

        # -- Live edits wait on this when the last one was slow
        self._throttle = QtCore.QTimer(self)
        self._throttle.setSingleShot(True)
        self._throttle.timeout.connect(self._apply_pending)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        layout.addLayout(self._build_edit_strip(amounts=amounts))
        layout.addWidget(self._build_table(), 1)
        layout.addLayout(self._build_footer())

        self.set_data(data or WeightTableData(values=np.zeros((0, 0)), row_labels=[], column_labels=[]))
        self.set_view_state(self._view)

    # -- Building
    # ------------------------------------------------------------------------------------------------------------------
    def _build_edit_strip(self, amounts: tuple) -> QtWidgets.QHBoxLayout:
        """
        Builds the strip over the table: the operations, the slider and the
        amount buttons.

        Args:
            amounts: The amounts which get a button each.

        Returns:
            Its layout.

        """
        strip = QtWidgets.QHBoxLayout()
        strip.setSpacing(4)

        tooltips = {
            Operation.ADD: "Add: adds the amount to every selected cell",
            Operation.PERCENT: "Percentage: adds the amount times each cell's own value (0.1 adds 10%)",
            Operation.SET: "Set: sets every selected cell to the amount",
        }
        self._operation_group = QtWidgets.QButtonGroup(self)
        self._operation_group.setExclusive(True)
        self._operation_buttons = {}
        for operation in Operation:
            button = _IconButton(
                name=operation.value,
                icons=self._icons,
                accent=self._accent,
                tooltip=tooltips[operation],
                parent=self,
            )
            button.setCheckable(True)
            self._operation_group.addButton(button)
            self._operation_buttons[operation] = button
            strip.addWidget(button)
            button.toggled.connect(self._on_operation_toggled)

        strip.addSpacing(6)

        # -- Springs back to 0 by itself when released
        self._slider = SnapSliderWidget(show_corner=True, colour=self._accent, parent=self)
        self._slider.setFixedSize(SLIDER_WIDTH + 2 * BUTTON, BUTTON)
        self._slider.set_slider_alpha(90)
        self._slider.set_slider_drag_alpha(140)
        self._slider.setToolTip("Drag to edit the selected cells live with the picked operation")
        self._slider.drag_started.connect(self._on_slider_started)
        self._slider.value_changed.connect(self._on_slider_changed)
        self._slider.drag_finished.connect(self._on_slider_finished)
        strip.addWidget(self._slider)

        strip.addSpacing(6)

        self._amount_buttons = []
        for amount in amounts:
            button = _AmountButton(amount=amount, accent=self._accent, parent=self)
            button.clicked.connect(self._on_amount_clicked)
            self._amount_buttons.append(button)
            strip.addWidget(button)

        strip.addStretch(1)
        return strip

    # ------------------------------------------------------------------------------------------------------------------
    def _build_table(self) -> QtWidgets.QTableView:
        """
        Builds the table view and connects its headers and menus.

        Returns:
            The view.

        """
        self._table = _TableView(widget=self)
        self._table.setModel(self._model)
        self._table.setItemDelegate(_CellDelegate(widget=self))

        columns = self._table.horizontalHeader()
        rows = self._table.verticalHeader()
        columns.lock_clicked.connect(self._on_column_lock_clicked)
        rows.lock_clicked.connect(self._on_row_lock_clicked)

        self._table.customContextMenuRequested.connect(self._on_table_menu)
        columns.customContextMenuRequested.connect(self._on_column_menu)
        rows.customContextMenuRequested.connect(self._on_row_menu)
        return self._table

    # ------------------------------------------------------------------------------------------------------------------
    def _build_footer(self) -> QtWidgets.QHBoxLayout:
        """
        Builds the line under the table: the view switches and the status.

        Returns:
            Its layout.

        """
        footer = QtWidgets.QHBoxLayout()
        footer.setSpacing(4)

        self._zero_button = _IconButton(
            name="hide_zero",
            icons=self._icons,
            accent=self._accent,
            tooltip="Hides the columns with no value in any row",
            parent=self,
        )
        self._zero_button.setCheckable(True)
        self._zero_button.toggled.connect(self._on_hide_zero_toggled)

        self._heat_button = _IconButton(
            name="heatmap",
            icons=self._icons,
            accent=self._accent,
            tooltip="Colours each cell by its value",
            parent=self,
        )
        self._heat_button.setCheckable(True)
        self._heat_button.toggled.connect(self._on_heatmap_toggled)

        self._alpha_button = DragButton(value=0.5, min_value=0.0, max_value=1.0, colour=self._accent, parent=self)
        self._alpha_button.setFixedSize(BUTTON, BUTTON)
        self._alpha_button.setToolTip("Heatmap strength: drag to change")
        self._alpha_button.add_layered_icon(self._icons["opacity"])
        self._alpha_button.value_changed.connect(self._on_heat_alpha_changed)

        self._order_button = _OrderButton(icons=self._icons, accent=self._accent, parent=self)
        self._order_button.active_choice_changed.connect(self._on_order_changed)

        for button in (self._zero_button, self._heat_button, self._alpha_button, self._order_button):
            footer.addWidget(button)

        footer.addSpacing(6)
        self._status_label = QtWidgets.QLabel("", self)
        self._limited_label = QtWidgets.QLabel("", self)
        self._limited_label.setStyleSheet(f"color: {LIMITED_COLOUR}")
        footer.addWidget(self._status_label)
        footer.addSpacing(6)
        footer.addWidget(self._limited_label)
        footer.addStretch(1)
        return footer

    # -- The data
    # ------------------------------------------------------------------------------------------------------------------
    def set_data(self, data: WeightTableData):
        """
        Shows new data. Any edit in progress is dropped, the selection is
        cleared and the zero columns are worked out afresh.

        Args:
            data: The WeightTableData. The widget keeps it and edits its values.

        """
        self._throttle.stop()
        self._session = None
        self._kept_columns = np.zeros(data.column_count(), dtype=bool)
        self._model.limited = np.zeros(data.row_count(), dtype=bool)
        self._model.reset(data=data, columns=self._shown_columns(data=data))

        self._order_button.setEnabled(data.column_parents is not None)
        self._fit_headers()
        self._update_footer()

    # ------------------------------------------------------------------------------------------------------------------
    def data(self) -> WeightTableData:
        """
        Gives the data being shown, with the widget's edits.

        Returns:
            The WeightTableData.

        """
        return self._model.data_

    # ------------------------------------------------------------------------------------------------------------------
    def values(self) -> np.ndarray:
        """
        Gives the values being shown, with the widget's edits. This is the
        widget's own array: copy it before changing it.

        Returns:
            The (rows, columns) values.

        """
        return self._model.data_.values

    # ------------------------------------------------------------------------------------------------------------------
    def update_values(self, values: np.ndarray, rows: np.ndarray = None):
        """
        Takes values which changed outside the widget, such as by an undo,
        keeping the rows, columns, selection and scroll as they are.

        Args:
            values: The new values: (rows, columns) for every row, or
                (len(rows), columns) for the given rows.
            rows: The rows the values are for, or None for every row.

        """
        data = self._model.data_
        values = np.asarray(values, dtype=np.float64)

        if rows is None:
            if values.shape != data.values.shape:
                raise ValueError(f"Expected values of shape {data.values.shape}, got {values.shape}")
            data.values[...] = values
            rows = np.arange(data.row_count())
        else:
            rows = np.asarray(rows, dtype=np.int64)
            data.values[rows] = values

        self._model.rows_changed(rows=np.sort(rows))
        self._reveal_used_columns()

    # ------------------------------------------------------------------------------------------------------------------
    def set_status(self, text: str):
        """
        Sets the footer's text, such as what the rows are.

        Args:
            text: The text. Empty shows the row and column count.

        """
        self._status = text
        self._update_footer()

    # ------------------------------------------------------------------------------------------------------------------
    def model(self) -> _TableModel:
        """
        Gives the table's model, for the delegate and headers.

        Returns:
            The model.

        """
        return self._model

    # ------------------------------------------------------------------------------------------------------------------
    def table(self) -> QtWidgets.QTableView:
        """
        Gives the table view, such as for tests to select cells.

        Returns:
            The view.

        """
        return self._table

    # -- The view
    # ------------------------------------------------------------------------------------------------------------------
    def accent(self) -> QtGui.QColor:
        """
        Gives the accent colour.

        Returns:
            A copy of the colour.

        """
        return QtGui.QColor(self._accent)

    # ------------------------------------------------------------------------------------------------------------------
    def set_heat_ramp(self, ramp: list):
        """
        Changes the heatmap's colours.

        Args:
            ramp: The colours from 0 to 1, as anything QColor takes.

        """
        self._lut = heat_lut(ramp=ramp)
        self._model.everything_changed()

    # ------------------------------------------------------------------------------------------------------------------
    def cell_colour(self, value: float) -> QtGui.QColor:
        """
        Gives a cell's fill: the plain cell colour, or with the heatmap on, the
        ramp's colour for the value mixed in at the heatmap's strength. Zero
        always gets the plain colour.

        Args:
            value: The cell's value.

        Returns:
            The colour.

        """
        base = QtGui.QColor(CELL_COLOUR)
        if not self._view["heatmap"] or abs(value) < EPSILON:
            return base

        index = int(np.clip(value, 0.0, 1.0) * (len(self._lut) - 1))
        heat = self._lut[index]
        alpha = float(self._view["heat_alpha"])
        return QtGui.QColor.fromRgbF(
            base.redF() + (heat.redF() - base.redF()) * alpha,
            base.greenF() + (heat.greenF() - base.greenF()) * alpha,
            base.blueF() + (heat.blueF() - base.blueF()) * alpha,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def view_state(self) -> dict:
        """
        Gives the switches, so a host can save them.

        Returns:
            A dict with hide_zero, heatmap, heat_alpha, flat and operation.

        """
        return dict(self._view)

    # ------------------------------------------------------------------------------------------------------------------
    def set_view_state(self, state: dict):
        """
        Sets the switches, such as from a host's saved preferences. Keys which
        are missing keep their value, and unknown keys are ignored.

        Args:
            state: Any of hide_zero, heatmap, heat_alpha, flat and operation.

        """
        for key in DEFAULT_VIEW_STATE:
            if key in state:
                self._view[key] = state[key]

        # -- The buttons emit their signals as they are set, so block them and
        # -- apply everything once at the end
        buttons = [
            self._zero_button,
            self._heat_button,
            self._alpha_button,
            self._order_button,
            *self._operation_buttons.values(),
        ]
        for button in buttons:
            button.blockSignals(True)

        self._zero_button.setChecked(bool(self._view["hide_zero"]))
        self._heat_button.setChecked(bool(self._view["heatmap"]))
        self._alpha_button.set_value(float(self._view["heat_alpha"]))
        self._order_button.set_active_choice(bool(self._view["flat"]))
        self._operation_buttons[self.operation()].setChecked(True)

        for button in buttons:
            button.blockSignals(False)
            button.update()

        self._reshow_columns(keep=False)

    # ------------------------------------------------------------------------------------------------------------------
    def operation(self) -> Operation:
        """
        Gives the operation the slider and the amount buttons use.

        Returns:
            The Operation.

        """
        try:
            return Operation(self._view["operation"])
        except ValueError:
            return Operation.PERCENT

    # ------------------------------------------------------------------------------------------------------------------
    def _set_view(self, key: str, value):
        """
        Changes one switch and tells the host.

        Args:
            key: The switch.
            value: Its new value.

        """
        self._view[key] = value
        self.view_changed.emit(self.view_state())

    # ------------------------------------------------------------------------------------------------------------------
    def _shown_columns(self, data: WeightTableData) -> np.ndarray:
        """
        Gives the data columns to show, in order: every column, less those
        with no value in any row while hide zero is on, unless they were shown
        before the last change.

        Args:
            data: The data.

        Returns:
            The data column of each shown column.

        """
        order, self._depth = column_order(
            labels=data.column_labels,
            parents=data.column_parents,
            flat=bool(self._view["flat"]),
        )
        if not self._view["hide_zero"]:
            return order

        shown = used_columns(values=data.values, available=data.available)
        if len(self._kept_columns) == len(shown):
            shown |= self._kept_columns

        return order[shown[order]]

    # ------------------------------------------------------------------------------------------------------------------
    def _reshow_columns(self, keep: bool = True):
        """
        Works the shown columns out again, keeping the selected cells selected.

        Args:
            keep: True to keep showing the columns shown now, so none jumps
                away under the cursor.

        """
        data = self._model.data_
        if keep:
            kept = np.zeros(data.column_count(), dtype=bool)
            kept[self._model.columns] = True
            self._kept_columns = kept
        else:
            self._kept_columns = np.zeros(data.column_count(), dtype=bool)

        columns = self._shown_columns(data=data)
        if np.array_equal(columns, self._model.columns):
            return

        rows, data_columns = self.selected_cells(include_unavailable=True)
        self._model.reset(data=data, columns=columns)
        self._select(rows=rows, data_columns=data_columns)
        self._fit_headers()
        self._update_footer()

    # ------------------------------------------------------------------------------------------------------------------
    def _reveal_used_columns(self):
        """
        Shows any column which an edit gave a value to while it was hidden.

        """
        if not self._view["hide_zero"]:
            return

        data = self._model.data_
        shown = np.zeros(data.column_count(), dtype=bool)
        shown[self._model.columns] = True
        if np.any(used_columns(values=data.values, available=data.available) & ~shown):
            self._reshow_columns(keep=True)

    # ------------------------------------------------------------------------------------------------------------------
    def _fit_headers(self):
        """
        Resizes the headers to fit the labels now shown.

        """
        columns = self._table.horizontalHeader()
        columns.setFixedHeight(columns.sizeHint().height())
        rows = self._table.verticalHeader()
        rows.setFixedWidth(rows.sizeHint().width())

    # ------------------------------------------------------------------------------------------------------------------
    def _update_footer(self):
        """
        Shows the status text and how many rows the last edit limited.

        """
        data = self._model.data_
        if self._status:
            text = self._status
        else:
            text = f"{data.row_count()} {self._noun(count=data.row_count())}, {data.column_count()} columns"
        self._status_label.setText(text)

        limited = int(np.count_nonzero(self._model.limited))
        if limited:
            self._limited_label.setText(f"{limited} {self._noun(count=limited)} held back by locks or the row sum")
        else:
            self._limited_label.setText("")

    # ------------------------------------------------------------------------------------------------------------------
    def _noun(self, count: int) -> str:
        """
        Gives what a row is called for a count of them.

        Args:
            count: How many.

        Returns:
            The singular or the plural.

        """
        return self._row_noun[0] if count == 1 else self._row_noun[1]

    # -- Selection
    # ------------------------------------------------------------------------------------------------------------------
    def selected_cells(self, include_unavailable: bool = False) -> tuple:
        """
        Gives the selected cells.

        Args:
            include_unavailable: True to include cells which do not exist.

        Returns:
            ((cells,) rows, (cells,) data columns), both int64.

        """
        data = self._model.data_
        all_rows = []
        all_columns = []
        for selected in self._table.selectionModel().selection():
            rows = np.arange(selected.top(), selected.bottom() + 1, dtype=np.int64)
            shown = np.arange(selected.left(), selected.right() + 1, dtype=np.int64)
            columns = self._model.columns[shown]
            grid_rows, grid_columns = np.meshgrid(rows, columns, indexing="ij")
            all_rows.append(grid_rows.ravel())
            all_columns.append(grid_columns.ravel())

        if not all_rows:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty

        rows = np.concatenate(all_rows)
        columns = np.concatenate(all_columns)

        # -- Ranges can overlap, so each cell is kept once
        flat = np.unique(rows * max(data.column_count(), 1) + columns)
        rows = flat // max(data.column_count(), 1)
        columns = flat % max(data.column_count(), 1)

        if not include_unavailable:
            keep = data.available[rows, columns]
            rows = rows[keep]
            columns = columns[keep]

        return rows, columns

    # ------------------------------------------------------------------------------------------------------------------
    def select_cells(self, rows: np.ndarray, data_columns: np.ndarray):
        """
        Selects the given cells, replacing the selection. Cells in hidden
        columns are left out.

        Args:
            rows: Each cell's row.
            data_columns: Each cell's data column, parallel to rows.

        """
        self._select(rows=np.asarray(rows, dtype=np.int64), data_columns=np.asarray(data_columns, dtype=np.int64))

    # ------------------------------------------------------------------------------------------------------------------
    def _select(self, rows: np.ndarray, data_columns: np.ndarray):
        """
        Selects cells by data column, as runs of rows per column so a big
        selection is still quick.

        Args:
            rows: Each cell's row.
            data_columns: Each cell's data column, parallel to rows.

        """
        selection_model = self._table.selectionModel()
        if not len(rows):
            selection_model.clearSelection()
            return

        place = np.full(self._model.data_.column_count(), -1, dtype=np.int64)
        place[self._model.columns] = np.arange(len(self._model.columns))
        shown = place[data_columns]
        keep = shown >= 0
        rows = rows[keep]
        shown = shown[keep]

        selection = QtCore.QItemSelection()
        for column in np.unique(shown):
            column_rows = np.sort(rows[shown == column])
            breaks = np.flatnonzero(np.diff(column_rows) != 1)
            starts = np.concatenate([[0], breaks + 1])
            ends = np.concatenate([breaks, [len(column_rows) - 1]])
            for start, end in zip(starts, ends):
                selection.select(
                    self._model.index(int(column_rows[start]), int(column)),
                    self._model.index(int(column_rows[end]), int(column)),
                )

        selection_model.select(selection, QtCore.QItemSelectionModel.SelectionFlag.ClearAndSelect)

    # -- Editing
    # ------------------------------------------------------------------------------------------------------------------
    def begin_edit(self, operation: Operation = None) -> bool:
        """
        Starts an edit of the selected cells. preview_edit changes them and
        finish_edit or cancel_edit ends it.

        Args:
            operation: The operation, or None for the one picked.

        Returns:
            True if there were cells to edit.

        """
        self._throttle.stop()
        rows, columns = self.selected_cells()
        if not len(rows):
            self._session = None
            return False

        self._session = _Session(
            rows=rows,
            columns=columns,
            operation=operation or self.operation(),
            values=self._model.data_.values,
        )

        # -- A new edit starts with no rows limited
        self._model.limited[:] = False
        self.edit_started.emit()
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def preview_edit(self, amount: float):
        """
        Changes the cells of the edit in progress to the amount, measured from
        before the edit began. When the last change was slow it waits, so the
        table keeps up with the mouse.

        Args:
            amount: The amount.

        """
        session = self._session
        if session is None:
            return

        session.pending = float(amount)
        if self._throttle.isActive():
            return

        if session.last_ms > FRAME_BUDGET:
            self._throttle.start(int(session.last_ms))
            return

        self._apply_pending()

    # ------------------------------------------------------------------------------------------------------------------
    def finish_edit(self):
        """
        Ends the edit in progress, keeping it, and emits values_committed with
        the rows it touched. Nothing is emitted if nothing changed.

        """
        session = self._session
        if session is None:
            return

        self._throttle.stop()
        self._apply_pending()
        self._session = None

        values = self._model.data_.values
        after = values[session.touched].copy()
        self._update_footer()
        self._reveal_used_columns()

        if np.array_equal(after, session.before):
            return

        self.values_committed.emit(session.touched, session.before, after)

    # ------------------------------------------------------------------------------------------------------------------
    def cancel_edit(self):
        """
        Ends the edit in progress, putting its cells back, and emits
        edit_cancelled with the rows it touched.

        """
        session = self._session
        if session is None:
            return

        self._throttle.stop()
        self._session = None
        self._model.data_.values[session.touched] = session.before
        self._model.limited[:] = False
        self._model.rows_changed(rows=session.touched)
        self._table.verticalHeader().viewport().update()
        self._update_footer()
        self.edit_cancelled.emit(session.touched)

    # ------------------------------------------------------------------------------------------------------------------
    def apply(self, amount: float, operation: Operation = None) -> bool:
        """
        Applies an amount to the selected cells in one go, as one edit.

        Args:
            amount: The amount.
            operation: The operation, or None for the one picked.

        Returns:
            True if there were cells to edit.

        """
        if not self.begin_edit(operation=operation):
            return False

        self._session.pending = float(amount)
        self.finish_edit()
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def _apply_pending(self):
        """
        Applies the amount waiting in the edit in progress, if any, and emits
        values_previewed with the rows it changed.

        """
        session = self._session
        if session is None or session.pending is None:
            return

        began = time.perf_counter()
        data = self._model.data_
        result = apply_edit(
            values=data.values,
            rows=session.rows,
            columns=session.columns,
            operation=session.operation,
            amount=session.pending,
            locked=self._model.locked,
            start=session.start,
            row_sum=data.row_sum,
        )
        session.pending = None

        data.values[result.rows] = result.block
        self._model.limited[session.touched] = False
        self._model.limited[result.limited] = True
        self._model.rows_changed(rows=result.rows)
        self._table.verticalHeader().viewport().update()

        session.last_ms = (time.perf_counter() - began) * 1000.0
        self.values_previewed.emit(result.rows)

    # -- Locks
    # ------------------------------------------------------------------------------------------------------------------
    def set_locks(self, kind: str, indices, locked: bool):
        """
        Locks or unlocks rows, columns or cells, and emits locks_changed.

        Args:
            kind: "row", "column" or "cell".
            indices: Rows or data columns as an int array, or for cells a
                (rows, data columns) pair of arrays.
            locked: True to lock.

        """
        data = self._model.data_
        if kind == "row":
            indices = np.asarray(indices, dtype=np.int64)
            data.row_locks[indices] = locked
        elif kind == "column":
            indices = np.asarray(indices, dtype=np.int64)
            data.column_locks[indices] = locked
        elif kind == "cell":
            rows, columns = indices
            indices = (np.asarray(rows, dtype=np.int64), np.asarray(columns, dtype=np.int64))
            data.cell_locks[indices] = locked
        else:
            raise ValueError(f"Unknown lock kind {kind!r}")

        self._model.everything_changed()
        self._table.viewport().update()
        self._table.horizontalHeader().viewport().update()
        self._table.verticalHeader().viewport().update()
        self.locks_changed.emit(kind, indices, locked)

    # ------------------------------------------------------------------------------------------------------------------
    def _lock_menu(self, global_point: QtCore.QPoint):
        """
        Shows the menu which locks or unlocks the selected cells, or their
        rows or columns.

        Args:
            global_point: Where to show it, on the screen.

        """
        rows, columns = self.selected_cells(include_unavailable=True)
        menu = QtWidgets.QMenu(self)

        # -- A menu is a window, which does not take the palette of its parent
        menu.setPalette(theme.dark_palette())
        has_cells = bool(len(rows))

        entries = (
            ("Lock selected cells", "cell", True),
            ("Unlock selected cells", "cell", False),
            (None, None, None),
            (f"Lock selected {self._row_noun[1]}", "row", True),
            (f"Unlock selected {self._row_noun[1]}", "row", False),
            (None, None, None),
            ("Lock selected columns", "column", True),
            ("Unlock selected columns", "column", False),
        )
        for label, kind, locked in entries:
            if label is None:
                menu.addSeparator()
                continue

            action = menu.addAction(label)
            action.setEnabled(has_cells)
            action.setData((kind, locked))

        chosen = menu.exec(global_point)
        if chosen is None:
            return

        kind, locked = chosen.data()
        if kind == "cell":
            self.set_locks(kind="cell", indices=(rows, columns), locked=locked)
        elif kind == "row":
            self.set_locks(kind="row", indices=np.unique(rows), locked=locked)
        else:
            self.set_locks(kind="column", indices=np.unique(columns), locked=locked)

    # -- Slots
    # ------------------------------------------------------------------------------------------------------------------
    def _on_operation_toggled(self, checked: bool):
        """
        Picks the operation whose button was checked.

        Args:
            checked: Whether the button which sent this is now checked.

        """
        if not checked:
            return

        for operation, button in self._operation_buttons.items():
            if button.isChecked():
                self._set_view(key="operation", value=operation.value)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_slider_started(self, _value: float):
        """
        Starts an edit when the slider starts being dragged.

        Args:
            _value: The slider's value, always 0 here.

        """
        self.begin_edit()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_slider_changed(self, value: float):
        """
        Previews the slider's amount while it is dragged.

        Args:
            value: The slider's value.

        """
        if self._slider.dragging():
            self.preview_edit(amount=value)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_slider_finished(self, value: float):
        """
        Keeps the slider's edit. The slider springs back to 0 by itself.

        Args:
            value: The slider's value at release.

        """
        self.preview_edit(amount=value)
        self.finish_edit()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_amount_clicked(self):
        """
        Applies the amount of the amount button which was clicked.

        """
        self.apply(amount=self.sender().amount)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_typed(self, row: int, column: int, value: float):
        """
        Sets every selected cell to a value typed into one of them, selecting
        that cell too if it was not.

        Args:
            row: The row typed into.
            column: The shown column typed into.
            value: The value typed.

        """
        index = self._model.index(row, column)
        selection_model = self._table.selectionModel()
        if not selection_model.isSelected(index):
            selection_model.select(index, QtCore.QItemSelectionModel.SelectionFlag.ClearAndSelect)

        self.apply(amount=value, operation=Operation.SET)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_hide_zero_toggled(self, checked: bool):
        """
        Hides or shows the columns with no value.

        Args:
            checked: True to hide them.

        """
        self._set_view(key="hide_zero", value=checked)
        self._reshow_columns(keep=False)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_heatmap_toggled(self, checked: bool):
        """
        Turns the heatmap on or off.

        Args:
            checked: True for on.

        """
        self._set_view(key="heatmap", value=checked)
        self._table.viewport().update()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_heat_alpha_changed(self, value: float):
        """
        Changes the heatmap's strength.

        Args:
            value: The strength, 0 to 1.

        """
        self._set_view(key="heat_alpha", value=value)
        self._table.viewport().update()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_order_changed(self, flat: bool):
        """
        Orders the columns A to Z or as the hierarchy.

        Args:
            flat: True for A to Z.

        """
        self._set_view(key="flat", value=bool(flat))
        self._reshow_columns(keep=True)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_column_lock_clicked(self, column: int):
        """
        Toggles the lock of a column whose padlock was clicked.

        Args:
            column: The shown column.

        """
        data_column = self._model.data_column(column)
        locked = not bool(self._model.data_.column_locks[data_column])
        self.set_locks(kind="column", indices=np.array([data_column]), locked=locked)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_row_lock_clicked(self, row: int):
        """
        Toggles the lock of a row whose padlock was clicked.

        Args:
            row: The row.

        """
        locked = not bool(self._model.data_.row_locks[row])
        self.set_locks(kind="row", indices=np.array([row]), locked=locked)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_table_menu(self, point: QtCore.QPoint):
        """
        Shows the lock menu for a right-click in the table.

        Args:
            point: Where, in the table's viewport.

        """
        self._lock_menu(global_point=self._table.viewport().mapToGlobal(point))

    # ------------------------------------------------------------------------------------------------------------------
    def _on_column_menu(self, point: QtCore.QPoint):
        """
        Shows the lock menu for a right-click on the column header.

        Args:
            point: Where, in the header.

        """
        header = self._table.horizontalHeader()
        self._lock_menu(global_point=header.mapToGlobal(point))

    # ------------------------------------------------------------------------------------------------------------------
    def _on_row_menu(self, point: QtCore.QPoint):
        """
        Shows the lock menu for a right-click on the row header.

        Args:
            point: Where, in the header.

        """
        header = self._table.verticalHeader()
        self._lock_menu(global_point=header.mapToGlobal(point))

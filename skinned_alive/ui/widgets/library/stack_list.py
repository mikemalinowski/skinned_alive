"""
A list of named rows in an order which matters, such as layers. Rows can be
dragged to another place, renamed and made active.

The list never changes itself. It says what the user asked for, and whoever
owns it changes the real thing and calls set_rows with the result:

    layers = StackList(pinned_bottom=1)
    layers.moved.connect(on_moved)
    layers.set_rows(names=["fix", "pose", "base"], active="pose")

Rows are known by their name, so no two can have the same one. A row which is
still there after set_rows is kept, along with its widgets, so the list can be
updated while the user is dragging a value on one of them.
"""
from collections.abc import Callable, Mapping, Sequence

from Qt import QtCore, QtGui, QtWidgets

from .context_menu import ContextMenu, add_context_menu
from .flat_icon_button import FlatIconButton
from ..supporting import pixmaps, theme
from .... import resources


# ----------------------------------------------------------------------------------------------------------------------
class StackListRow(QtWidgets.QWidget):
    """
    One row of a StackList: a grip while the mouse is over it, the name, and any
    widgets which were made for it. The active row is tinted.
    """

    # -- A click which was not the start of a drag, without and with ctrl held
    clicked = QtCore.Signal(str)
    ctrl_clicked = QtCore.Signal(str)

    # -- The row's name, and the name typed
    renamed = QtCore.Signal(str, str)

    # -- The row's name, and where the pointer is on the screen
    dragged = QtCore.Signal(str, QtCore.QPoint)
    dropped = QtCore.Signal(str)

    HEIGHT = 24

    # -- The line along the bottom, which separates it from the row below
    SEPARATOR_COLOUR = theme.rgba(0.0, 0.0, 0.0, 0.35)

    # -- Where the name starts, after the grip
    NAME_LEFT = 24

    # -- An icon goes where the name would start, and moves the name along
    ICON_SIZE = QtCore.QSize(14, 14)
    ICON_GAP = 6

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        name: str,
        widgets: Sequence[QtWidgets.QWidget] = (),
        colour: QtGui.QColor = theme.ACCENT,
        parent: QtWidgets.QWidget | None = None,
    ):
        """
        Creates a row which is neither active nor pinned.

        Args:
            name: The name of the row.
            widgets: What to show at the end of the row, from left to right.
            colour: The colour of the row while it is active.
            parent: The parent widget.

        """
        super().__init__(parent)
        self._name = name
        self._label = name
        self._icon_path: str | None = None
        self._widgets = list(widgets)
        self._active = False
        self._pinned = False
        self._colour = colour

        # -- Where the left button went down, while it is held
        self._press_position: QtCore.QPoint | None = None
        self._dragging = False

        self.setFixedHeight(self.HEIGHT)

        # -- Draw it again when the mouse comes and goes
        self.setAttribute(QtCore.Qt.WA_Hover)

        # -- The field for typing a name is only there while renaming
        self._editor = QtWidgets.QLineEdit(self)
        self._editor.hide()
        self._editor.editingFinished.connect(self._finish_editing)
        self._editor.installEventFilter(self)

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(self.NAME_LEFT, 0, 6, 0)
        layout.setSpacing(4)
        layout.addStretch(1)
        for widget in self._widgets:
            layout.addWidget(widget)

    # ------------------------------------------------------------------------------------------------------------------
    def name(self) -> str:
        """
        Gives the name of the row.

        Returns:
            The name.

        """
        return self._name

    # ------------------------------------------------------------------------------------------------------------------
    def widgets(self) -> list[QtWidgets.QWidget]:
        """
        Gives the widgets at the end of the row.

        Returns:
            The widgets, from left to right.

        """
        return list(self._widgets)

    # ------------------------------------------------------------------------------------------------------------------
    def is_pinned(self) -> bool:
        """
        Says whether the row can be moved, renamed and removed.

        Returns:
            True if it can not.

        """
        return self._pinned

    # ------------------------------------------------------------------------------------------------------------------
    def set_look(self, label: str, active: bool, pinned: bool, icon_path: str | None = None) -> None:
        """
        Sets how the row is drawn, and whether it can be changed.

        Args:
            label: The text to show for the row, which is usually its name.
            active: True for the one row which is active.
            pinned: True when it can not be moved, renamed or removed.
            icon_path: The path of an icon to show before the text, or None.

        """
        self._label = label
        self._active = active
        self._pinned = pinned
        self._icon_path = icon_path
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def edit_name(self) -> None:
        """
        Lets the user type another name. Enter or clicking away keeps it, and
        escape goes back. Does nothing on a pinned row.

        """
        if self._pinned:
            return

        self._editor.setText(self._label)
        self._place_editor()
        self._editor.show()
        self._editor.selectAll()
        self._editor.setFocus()

    # ------------------------------------------------------------------------------------------------------------------
    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # noqa: N802
        """
        Keeps the field over the name. A new row is only given its size after
        it may already be being named.

        Args:
            event: The resize event.

        """
        super().resizeEvent(event)
        self._place_editor()

    # ------------------------------------------------------------------------------------------------------------------
    def is_editing(self) -> bool:
        """
        Says whether a name is being typed.

        Returns:
            True while the field is there.

        """
        return not self._editor.isHidden()

    # ------------------------------------------------------------------------------------------------------------------
    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:  # noqa: N802
        """
        Stops renaming when escape is pressed.

        Args:
            watched: The field.
            event: Any event it gets.

        Returns:
            True for escape, which goes no further.

        """
        if event.type() == QtCore.QEvent.KeyPress and event.key() == QtCore.Qt.Key_Escape:

            # -- Hiding the field ends the editing, which must find it unchanged
            self._editor.setText(self._label)
            self._editor.hide()
            return True
        return super().eventFilter(watched, event)

    # ------------------------------------------------------------------------------------------------------------------
    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        """
        Notes where the button went down, as it may be a click or a drag.

        Args:
            event: The mouse event.

        """
        if event.button() == QtCore.Qt.LeftButton:
            self._press_position = event.pos()

    # ------------------------------------------------------------------------------------------------------------------
    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        """
        Starts dragging once the pointer has moved far enough.

        Args:
            event: The mouse event.

        """
        if self._press_position is None or self._pinned:
            return

        distance = (event.pos() - self._press_position).manhattanLength()
        if distance >= QtWidgets.QApplication.startDragDistance():
            self._dragging = True

        if self._dragging:
            self.dragged.emit(self._name, self.mapToGlobal(event.pos()))

    # ------------------------------------------------------------------------------------------------------------------
    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        """
        Ends a drag, or otherwise counts as a click when it is on the row.

        Args:
            event: The mouse event.

        """
        if event.button() != QtCore.Qt.LeftButton or self._press_position is None:
            return

        was_dragging = self._dragging
        self._press_position = None
        self._dragging = False

        if was_dragging:
            self.dropped.emit(self._name)
        elif self.rect().contains(event.pos()):
            with_ctrl = bool(event.modifiers() & QtCore.Qt.ControlModifier)
            clicked = self.ctrl_clicked if with_ctrl else self.clicked
            clicked.emit(self._name)

    # ------------------------------------------------------------------------------------------------------------------
    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        """
        Starts renaming.

        Args:
            event: The mouse event.

        """
        if event.button() == QtCore.Qt.LeftButton:
            self.edit_name()

    # ------------------------------------------------------------------------------------------------------------------
    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802
        """
        Draws everything but the widgets.

        Args:
            event: The paint event.

        """
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        # -- Only the active row and the one under the mouse have a background
        if self._active:
            painter.fillRect(self.rect(), self._tint(amount=0.22))
        elif self.underMouse():
            painter.fillRect(self.rect(), theme.ROW)

        painter.fillRect(0, self.height() - 1, self.width(), 1, self.SEPARATOR_COLOUR)

        # -- The grip, which a pinned row does not have as it can not be moved
        if self.underMouse() and not self._pinned:
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(theme.TEXT_DIM)
            middle = self.height() * 0.5
            for x in (9, 13):
                for y in (-4, 0, 4):
                    painter.drawEllipse(QtCore.QPointF(x, middle + y), 0.9, 0.9)

        name_rect = self._name_rect()
        if self._icon_path:
            icon_rect = QtCore.QRect(QtCore.QPoint(self.NAME_LEFT, 0), self.ICON_SIZE)
            icon_rect.moveTop((self.height() - icon_rect.height()) // 2)
            painter.drawPixmap(
                icon_rect,
                pixmaps.tinted_pixmap(
                    path=self._icon_path,
                    size=self.ICON_SIZE,
                    colour=self._colour if self._active else theme.TEXT_DIM,
                    device_pixel_ratio=self.devicePixelRatioF(),
                ),
            )

        # -- The name, cut short when there is no room for it
        painter.setPen(theme.TEXT_STRONG if self._active else theme.TEXT)
        painter.drawText(
            name_rect,
            QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft,
            self.fontMetrics().elidedText(
                self._label,
                QtCore.Qt.ElideRight,
                name_rect.width(),
            ),
        )
        painter.end()

    # ------------------------------------------------------------------------------------------------------------------
    def _tint(self, amount: float) -> QtGui.QColor:
        """
        Gives a darker shade of the row's colour.

        Args:
            amount: How much of the colour there is, from 0 to 1.

        Returns:
            The shade.

        """
        return theme.mixed(
            colour=self._colour,
            background=theme.ROW,
            amount=amount,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _name_rect(self) -> QtCore.QRect:
        """
        Gives the space for the name, which ends where the widgets start.

        Returns:
            The rectangle.

        """
        right = min(
            [
                widget.x()
                for widget in self._widgets
                if not widget.isHidden()
            ],
            default=self.width(),
        )
        left = self.NAME_LEFT
        if self._icon_path:
            left += self.ICON_SIZE.width() + self.ICON_GAP
        return QtCore.QRect(
            left,
            0,
            max(right - 6 - left, 0),
            self.height(),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _place_editor(self) -> None:
        """
        Puts the field for typing a name over the name.

        """
        # -- The widgets say where the name ends, so they go first
        self.layout().activate()
        self._editor.setGeometry(self._name_rect().adjusted(-3, 3, 0, -3))

    # ------------------------------------------------------------------------------------------------------------------
    def _finish_editing(self) -> None:
        """
        Takes the field away and emits renamed if the name typed is another
        one. An empty name counts as changing nothing.

        """
        # -- Hiding the field takes its focus, which ends the editing again
        if not self.is_editing():
            return
        self._editor.hide()

        new_name = self._editor.text().strip()
        if new_name and new_name != self._label:
            self.renamed.emit(self._name, new_name)


# ----------------------------------------------------------------------------------------------------------------------
class StackList(QtWidgets.QWidget):
    """
    The rows, with buttons below them to add, remove and move. The buttons work
    on the active row.
    """

    # -- The name of the row to make active
    activated = QtCore.Signal(str)

    # -- The name of a row clicked with ctrl held, whether or not it is active.
    # -- What it does is up to the owner, and activated is not emitted as well.
    ctrl_clicked = QtCore.Signal(str)

    # -- The name of the row, and the name the user typed. It may not be allowed,
    # -- in which case leave the rows as they are.
    renamed = QtCore.Signal(str, str)

    # -- The name of the row, and the index it should have, where 0 is the top
    moved = QtCore.Signal(str, int)

    add_requested = QtCore.Signal()
    remove_requested = QtCore.Signal(str)

    # -- The gap between rows
    SPACING = 1

    # -- The size to start with, which has room for a name of some length
    DEFAULT_SIZE = QtCore.QSize(260, 200)

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        pinned_bottom: int = 0,
        create_widgets: Callable[[str], Sequence[QtWidgets.QWidget]] | None = None,
        create_menu: Callable[[str], ContextMenu | None] | None = None,
        fits_rows: bool = False,
        colour: QtGui.QColor = theme.ACCENT,
        parent: QtWidgets.QWidget | None = None,
    ):
        """
        Creates an empty list.

        Args:
            pinned_bottom: How many rows at the bottom can not be moved, renamed
                or removed.
            create_widgets: Called with the name of each new row, for the
                widgets to show at its end.
            create_menu: Called with the name of a row which was right-clicked,
                for the menu to show, or None for that row to have none. Without
                it there are no menus.
            fits_rows: True to always be as tall as the rows need, for a list
                among others in something which scrolls. Otherwise it takes the
                room there is, and scrolls by itself.
            colour: The colour of the active row, and of a button while the
                mouse is over it.
            parent: The parent widget.

        """
        super().__init__(parent)
        self._pinned_bottom = pinned_bottom
        self._fits_rows = fits_rows
        self._create_widgets = create_widgets
        self._create_menu = create_menu
        self._colour = colour
        self._rows: list[StackListRow] = []
        self._active: str | None = None
        self._labels: dict[str, str] = {}
        self._icons: dict[str, str] = {}

        # -- Where the row being dragged would go
        self._drop_index: int | None = None

        self._container = QtWidgets.QWidget(self)
        self._row_layout = QtWidgets.QVBoxLayout(self._container)
        self._row_layout.setContentsMargins(0, 2, 0, 2)
        self._row_layout.setSpacing(self.SPACING)
        self._row_layout.addStretch(1)

        # -- Shows between two rows while dragging, on top of the layout
        self._drop_line = QtWidgets.QFrame(self._container)
        self._drop_line.setStyleSheet(f"background: {colour.name()};")
        self._drop_line.hide()

        self._scroll_area = QtWidgets.QScrollArea(self)
        self._scroll_area.setWidgetResizable(True)
        self._scroll_area.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._scroll_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self._scroll_area.setWidget(self._container)
        self._scroll_area.verticalScrollBar().setStyleSheet(theme.SCROLL_BAR_STYLE)

        self._add_button = self._create_button(icon="plus", tool_tip="Add")
        self._remove_button = self._create_button(icon="minus", tool_tip="Remove")
        self._up_button = self._create_button(icon="up", tool_tip="Move up")
        self._down_button = self._create_button(icon="down", tool_tip="Move down")
        self._add_button.clicked.connect(self.add_requested)
        self._remove_button.clicked.connect(self._on_remove_clicked)
        self._up_button.clicked.connect(self._on_up_clicked)
        self._down_button.clicked.connect(self._on_down_clicked)

        self._footer = QtWidgets.QWidget(self)
        footer = QtWidgets.QHBoxLayout(self._footer)
        footer.setContentsMargins(6, 4, 6, 4)
        footer.setSpacing(4)
        footer.addWidget(self._add_button)
        footer.addWidget(self._remove_button)
        footer.addStretch(1)
        footer.addWidget(self._up_button)
        footer.addWidget(self._down_button)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._scroll_area, 1)
        layout.addWidget(self._footer)

        if fits_rows:
            self._scroll_area.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
            self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        self._update_rows()

    # ------------------------------------------------------------------------------------------------------------------
    def sizeHint(self) -> QtCore.QSize:  # noqa: N802
        """
        Gives the size the list would like.

        Returns:
            The size, whatever is in it, as it can scroll. Only a list which
            fits its rows has a height which depends on them.

        """
        if self._fits_rows:
            return QtCore.QSize(self.DEFAULT_SIZE.width(), super().sizeHint().height())
        return self.DEFAULT_SIZE

    # ------------------------------------------------------------------------------------------------------------------
    def take_buttons(self) -> list[QtWidgets.QWidget]:
        """
        Gives the buttons to add and to remove, for the owner to put somewhere
        else, such as in a heading. They work as before. Those to move a row are
        no longer shown, as rows can be dragged.

        Returns:
            The add button and the remove button.

        """
        self._footer.hide()
        return [
            self._add_button,
            self._remove_button,
        ]

    # -- Rows
    # ------------------------------------------------------------------------------------------------------------------
    def rows(self) -> list[str]:
        """
        Gives the names of the rows, from the top.

        Returns:
            The names.

        """
        return [
            row.name()
            for row in self._rows
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def active(self) -> str | None:
        """
        Gives the active row.

        Returns:
            Its name, or None.

        """
        return self._active

    # ------------------------------------------------------------------------------------------------------------------
    def set_rows(
        self,
        names: Sequence[str],
        active: str | None = None,
        labels: Mapping[str, str] | None = None,
        tool_tips: Mapping[str, str] | None = None,
        icons: Mapping[str, str | None] | None = None,
    ) -> None:
        """
        Shows these rows. Those which are already there are kept with their
        widgets, and nothing is emitted.

        Args:
            names: The names, from the top. A ValueError is raised if one is
                there twice.
            active: The name of the active row, or None.
            labels: What to show for the rows which do not show their name, as
                {name: label}.
            tool_tips: What to say about a row when the pointer is over it, as
                {name: text}.
            icons: The icons to show before the names, as {name: path}.

        """
        if len(set(names)) != len(names):
            raise ValueError(f"Every row needs a name of its own, got {list(names)}")

        existing = {
            row.name(): row
            for row in self._rows
        }
        self._rows = [
            existing.pop(name, None) or self._create_row(name=name)
            for name in names
        ]
        for row in existing.values():
            self._row_layout.removeWidget(row)
            row.hide()
            row.deleteLater()

        # -- Only move what is out of place, so that nothing loses the focus
        for index, row in enumerate(self._rows):
            if self._row_layout.indexOf(row) != index:
                self._row_layout.removeWidget(row)
                self._row_layout.insertWidget(index, row)

        self._active = active if active in names else None
        self._labels = dict(labels or {})
        self._icons = dict(icons or {})
        for row in self._rows:
            row.setToolTip((tool_tips or {}).get(row.name(), ""))
        self._update_rows()

    # ------------------------------------------------------------------------------------------------------------------
    def row_widgets(self, name: str) -> list[QtWidgets.QWidget]:
        """
        Gives the widgets create_widgets made for a row, for keeping what they
        show up to date.

        Args:
            name: The name of the row, which must be there.

        Returns:
            The widgets.

        """
        return self._row(name=name).widgets()

    # ------------------------------------------------------------------------------------------------------------------
    def edit_name(self, name: str) -> None:
        """
        Lets the user type another name for a row, such as one just added.

        Args:
            name: The name of the row, which must be there.

        """
        row = self._row(name=name)
        self._container.layout().activate()
        self._scroll_area.ensureWidgetVisible(row)
        row.edit_name()

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _create_button(self, icon: str, tool_tip: str) -> FlatIconButton:
        """
        Creates one of the buttons below the rows.

        Args:
            icon: The name of its icon.
            tool_tip: What it does.

        Returns:
            The button.

        """
        return FlatIconButton(
            icon_path=resources.icon(icon),
            tool_tip=tool_tip,
            hover_colour=self._colour,
            parent=self,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _create_row(self, name: str) -> StackListRow:
        """
        Creates a row and connects it.

        Args:
            name: The name of the row.

        Returns:
            The row.

        """
        row = StackListRow(
            name=name,
            widgets=self._create_widgets(name) if self._create_widgets else (),
            colour=self._colour,
            parent=self._container,
        )
        row.clicked.connect(self._on_row_clicked)
        row.ctrl_clicked.connect(self.ctrl_clicked)
        row.renamed.connect(self.renamed)
        row.dragged.connect(self._on_row_dragged)
        row.dropped.connect(self._on_row_dropped)
        if self._create_menu is not None:
            add_context_menu(
                widget=row,
                create_menu=lambda: self._create_menu(name),
            )
        return row

    # ------------------------------------------------------------------------------------------------------------------
    def _row(self, name: str) -> StackListRow:
        """
        Finds a row, raising a KeyError if it is not there.

        Args:
            name: The name of the row.

        Returns:
            The row.

        """
        for row in self._rows:
            if row.name() == name:
                return row
        raise KeyError(f"There is no row called {name!r}")

    # ------------------------------------------------------------------------------------------------------------------
    def _movable_count(self) -> int:
        """
        Gives how many rows can be moved, which are those above the pinned.

        Returns:
            The number of rows.

        """
        return max(len(self._rows) - self._pinned_bottom, 0)

    # ------------------------------------------------------------------------------------------------------------------
    def _update_rows(self) -> None:
        """
        Marks which rows are active and pinned, and enables the buttons which
        would do something.

        """
        movable = self._movable_count()
        for index, row in enumerate(self._rows):
            row.set_look(
                label=self._labels.get(row.name(), row.name()),
                active=row.name() == self._active,
                pinned=index >= movable,
                icon_path=self._icons.get(row.name()),
            )

        if self._fits_rows:
            # -- Worked out here, as a layout leaves out rows not shown yet
            margins = self._row_layout.contentsMargins()
            rows_height = len(self._rows) * (StackListRow.HEIGHT + self.SPACING) - self.SPACING
            self._scroll_area.setFixedHeight(max(rows_height, 0) + margins.top() + margins.bottom())

        names = self.rows()
        index = names.index(self._active) if self._active in names else -1
        can_change = 0 <= index < movable
        self._remove_button.setEnabled(can_change)
        self._up_button.setEnabled(can_change and index > 0)
        self._down_button.setEnabled(can_change and index < movable - 1)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_row_clicked(self, name: str) -> None:
        """
        Asks for a row to be made active, unless it already is.

        Args:
            name: The name of the row.

        """
        if name != self._active:
            self.activated.emit(name)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_remove_clicked(self) -> None:
        """
        Asks for the active row to be removed.

        """
        self.remove_requested.emit(self._active)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_up_clicked(self) -> None:
        """
        Asks for the active row to go one up.

        """
        self.moved.emit(self._active, self.rows().index(self._active) - 1)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_down_clicked(self) -> None:
        """
        Asks for the active row to go one down.

        """
        self.moved.emit(self._active, self.rows().index(self._active) + 1)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_row_dragged(self, name: str, position: QtCore.QPoint) -> None:
        """
        Shows where a row being dragged would go.

        Args:
            name: The name of the row.
            position: Where the pointer is on the screen.

        """
        # -- It goes below every row whose middle is above the pointer, but
        # -- never among the pinned ones
        y = self._container.mapFromGlobal(position).y()
        movable = self._rows[:self._movable_count()]
        gap = sum(
            row.geometry().center().y() < y
            for row in movable
        )

        # -- Taking the row out of its old place moves those below it up
        index = self.rows().index(name)
        self._drop_index = gap - 1 if gap > index else gap

        if gap < len(movable):
            line_y = movable[gap].y() - self.SPACING
        else:
            line_y = movable[-1].geometry().bottom() + 1

        self._drop_line.setGeometry(
            4,
            line_y,
            self._container.width() - 8,
            2,
        )
        self._drop_line.show()
        self._drop_line.raise_()

        # -- Scroll when the pointer is near an end of a long list
        self._scroll_area.ensureVisible(0, y, 0, StackListRow.HEIGHT)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_row_dropped(self, name: str) -> None:
        """
        Asks for a row to be moved, if it was let go of in another place.

        Args:
            name: The name of the row.

        """
        self._drop_line.hide()
        index, self._drop_index = self._drop_index, None

        # -- The rows may have changed while it was being dragged
        if index is None or name not in self.rows():
            return
        if index != self.rows().index(name):
            self.moved.emit(name, index)

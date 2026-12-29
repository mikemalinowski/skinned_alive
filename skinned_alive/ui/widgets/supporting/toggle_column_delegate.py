"""
An on and off icon in a column of a list, table or tree, such as a lock.
"""
from Qt import QtCore, QtGui, QtWidgets

from . import theme
from .pixmaps import tinted_pixmap


# ----------------------------------------------------------------------------------------------------------------------
class ToggleColumnDelegate(QtWidgets.QStyledItemDelegate):
    """
    Draws one column of a view as an icon, by the CheckStateRole of the model.
    Partially checked is the on icon, dimmed. A cell for which the model gives no
    state is left empty.

    Clicking the icon emits toggled and changes nothing itself. The click goes no
    further, so it does not select the row:

        delegate = ToggleColumnDelegate(view=view, column=0, ...)
        delegate.toggled.connect(on_toggled)

    The delegate puts itself on the column and belongs to the view.
    """

    # -- The index clicked, and what it should become. Something partially
    # -- checked becomes on.
    toggled = QtCore.Signal(QtCore.QModelIndex, bool)

    ICON_SIZE = QtCore.QSize(14, 14)

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        view: QtWidgets.QAbstractItemView,
        column: int,
        on_icon: str,
        off_icon: str,
        colour: QtGui.QColor = theme.ACCENT,
        on_shows_on_hover: bool = False,
    ):
        """
        Takes over a column of a view.

        Args:
            view: The view.
            column: The column.
            on_icon: The path of the icon for checked.
            off_icon: The path of the icon for unchecked.
            colour: The colour of the icon for checked.
            on_shows_on_hover: True to show the icon for checked only while the
                mouse is over the row, for when that is how things usually are.

        """
        super().__init__(view)
        self._view = view

        # -- Kept, as the view can no longer be asked while it is being deleted
        self._viewport = view.viewport()
        self._column = column
        self._on_icon = on_icon
        self._off_icon = off_icon
        self._on_colour = colour
        self._on_shows_on_hover = on_shows_on_hover
        self._partial_colour = theme.mixed(colour=colour, background=theme.PANEL, amount=0.45)

        # -- Where the button went down, while it is held
        self._pressed = QtCore.QPersistentModelIndex()

        # -- So that the row under the mouse is known, and drawn again
        if on_shows_on_hover:
            self._viewport.setAttribute(QtCore.Qt.WA_Hover)

        view.setItemDelegateForColumn(column, self)
        self._viewport.installEventFilter(self)

    # ------------------------------------------------------------------------------------------------------------------
    def paint(
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex,
    ) -> None:
        """
        Draws the icon in the middle, over the background of the row.

        Args:
            painter: The painter.
            option: Where and how to draw.
            index: What to draw.

        """
        super().paint(painter, option, index)

        state = self._state(index=index)
        is_hovered = bool(option.state & QtWidgets.QStyle.State_MouseOver)
        if state is None or (state == QtCore.Qt.Checked and self._on_shows_on_hover and not is_hovered):
            return

        # -- What is off is faint, but not so faint as to be lost on a selected row
        is_selected = bool(option.state & QtWidgets.QStyle.State_Selected)
        off_colour = theme.TEXT if is_selected else theme.TEXT_DISABLED
        icon, colour = {
            QtCore.Qt.Checked: (self._on_icon, self._on_colour),
            QtCore.Qt.PartiallyChecked: (self._on_icon, self._partial_colour),
        }.get(state, (self._off_icon, off_colour))

        rect = QtCore.QRect(QtCore.QPoint(0, 0), self.ICON_SIZE)
        rect.moveCenter(option.rect.center())
        painter.drawPixmap(
            rect,
            tinted_pixmap(
                path=icon,
                size=self.ICON_SIZE,
                colour=colour,
                device_pixel_ratio=painter.device().devicePixelRatioF(),
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def initStyleOption(  # noqa: N802
        self,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex,
    ) -> None:
        """
        Leaves out the box Qt would draw for something which can be checked.

        Args:
            option: Filled in with how to draw.
            index: What is drawn.

        """
        super().initStyleOption(option, index)
        option.features &= ~QtWidgets.QStyleOptionViewItem.HasCheckIndicator

    # ------------------------------------------------------------------------------------------------------------------
    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:  # noqa: N802
        """
        Takes the clicks on the column before the view does.

        Args:
            watched: The viewport of the view, or an editor.
            event: Any event it gets.

        Returns:
            True for a click on the column, which goes no further.

        """
        if watched is not self._viewport:
            return super().eventFilter(watched, event)

        is_press = event.type() in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.MouseButtonDblClick)
        is_release = event.type() == QtCore.QEvent.MouseButtonRelease
        if not (is_press or is_release) or event.button() != QtCore.Qt.LeftButton:
            return False

        index = self._view.indexAt(event.position().toPoint())
        if is_press:
            if not index.isValid() or index.column() != self._column or self._state(index=index) is None:
                return False
            self._pressed = QtCore.QPersistentModelIndex(index)
            return True

        # -- A release belongs to the press before it, wherever it is
        if not self._pressed.isValid():
            return False
        was_pressed = index == self._pressed
        self._pressed = QtCore.QPersistentModelIndex()
        if was_pressed:
            self.toggled.emit(index, self._state(index=index) != QtCore.Qt.Checked)
        return True

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _state(index: QtCore.QModelIndex) -> QtCore.Qt.CheckState | None:
        """
        Gives whether something is on.

        Args:
            index: The index.

        Returns:
            The check state, or None when the model gives none.

        """
        state = index.data(QtCore.Qt.CheckStateRole)
        return None if state is None else QtCore.Qt.CheckState(state)

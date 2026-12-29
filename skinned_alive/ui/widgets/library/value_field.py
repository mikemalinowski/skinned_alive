"""
A small field with a number, which is changed by dragging it or by typing.
"""
import math

from Qt import QtCore, QtGui, QtWidgets

from .drag_button import DragButton
from .layered_icon_button import LayeredIconButton
from ..supporting import theme

EDITOR_STYLE = """
QLineEdit {{
    color: {text};
    background: {field};
    border: 1px solid {border};
    border-radius: 4px;
    padding: 0px 2px;
}}
"""


# ----------------------------------------------------------------------------------------------------------------------
class ValueField(DragButton):
    """
    Shows a number after the letter it goes by. Drag it sideways to change the number,
    or click it to type one. Enter, tab or a click elsewhere keeps what was typed, and
    escape goes back, which also stops a drag.

    The number has no limits. set_value is for showing one, with the signals blocked,
    and value_changed is then only for a drag:

        field = ValueField(letter="X", label="Move X", colour=orange, letter_colour=red)
        field.drag_started.connect(...)     value_changed      a change to preview
        field.drag_finished.connect(...)    drag_cancelled     what to keep of it
        field.typed.connect(...)                               a number to keep
    """

    # -- Emitted when escape stops a drag, which is then not finished
    drag_cancelled = QtCore.Signal()

    # -- Emitted with the number the user typed, if it is another one
    typed = QtCore.Signal(float)

    # -- Emitted after typing when tab is pressed, with 1, or -1 for shift and tab
    left = QtCore.Signal(int)

    # -- As wide as two ColourButtons beside each other in a container
    SIZE = QtCore.QSize(60, 26)

    # -- Where the letter is, and the size of the text
    LETTER_LEFT = 5
    TEXT_RIGHT = 5
    TEXT_PIXELS = 11

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        letter: str,
        label: str,
        colour: QtGui.QColor,
        letter_colour: QtGui.QColor,
        decimals: int = 2,
        parent: QtWidgets.QWidget | None = None,
    ):
        """
        Creates the field, at 0.

        Args:
            letter: What is in front of the number.
            label: What the number is called, which the tool tip starts with.
            colour: The colour while it is dragged or typed in.
            letter_colour: The colour of the letter.
            decimals: How many decimals to show, when there is room.
            parent: The parent widget.

        """
        super().__init__(
            min_value=-math.inf,
            max_value=math.inf,
            colour=colour,
            parent=parent,
        )
        self._letter = letter
        self._letter_colour = QtGui.QColor(letter_colour)
        self._label = label
        self._decimals = decimals

        # -- What the keys went to before the user began to type
        self._focus_before: QtWidgets.QWidget | None = None

        self.set_flat(True)
        self.setFixedSize(self.SIZE)
        self.setFocusPolicy(QtCore.Qt.NoFocus)
        self.setCursor(QtCore.Qt.SizeHorCursor)
        self.setAccessibleName(label)

        self._editor = QtWidgets.QLineEdit(self)
        self._editor.setGeometry(self.rect())
        self._editor.setAlignment(QtCore.Qt.AlignRight)
        self._editor.setAccessibleName(label)
        self._editor.hide()
        self._editor.editingFinished.connect(self._keep_typed)
        self._editor.textEdited.connect(lambda text: self._show_problem(is_wrong=False))
        self._editor.installEventFilter(self)

        self.drag_started.connect(self._on_drag_started)
        self.drag_finished.connect(self._on_drag_ended)
        self.value_changed.connect(self._update_tool_tip)
        self._update_tool_tip()

    # ------------------------------------------------------------------------------------------------------------------
    def set_value(self, value: float) -> None:
        """
        Sets the number.

        Args:
            value: The number.

        """
        super().set_value(value)

        # -- Also when the signals are blocked
        self._update_tool_tip()

    # ------------------------------------------------------------------------------------------------------------------
    def set_letter_colour(self, colour: QtGui.QColor) -> None:
        """
        Sets the colour of the letter.

        Args:
            colour: The colour.

        """
        self._letter_colour = QtGui.QColor(colour)
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def text(self) -> str:
        """
        Gives the number as it is shown, with fewer decimals when there is no room.

        Returns:
            The text, such as "-12.50" or "123k", or nothing while it is disabled.

        """
        if not self.isEnabled():
            return ""

        metrics = QtGui.QFontMetrics(self._text_font())
        room = self._text_rect().width()
        for decimals in range(self._decimals, -1, -1):
            text = _written(value=self.value(), decimals=decimals)
            if metrics.horizontalAdvance(text) <= room:
                return text
        for size, suffix in ((1e3, "k"), (1e6, "M"), (1e9, "G")):
            text = _written(value=self.value() / size, decimals=0) + suffix
            if metrics.horizontalAdvance(text) <= room:
                return text
        return f"{self.value():.0e}".replace("e+0", "e").replace("e+", "e")

    # -- Typing
    # ------------------------------------------------------------------------------------------------------------------
    def is_typing(self) -> bool:
        """
        Says whether the user is typing a number.

        Returns:
            True while there is a field for it.

        """
        return not self._editor.isHidden()

    # ------------------------------------------------------------------------------------------------------------------
    def start_typing(self) -> None:
        """
        Lets the user type a number, over the one there is.

        """
        if not self.isEnabled() or self.is_typing():
            return
        self._focus_before = QtWidgets.QApplication.focusWidget()
        self._show_problem(is_wrong=False)
        self._editor.setText(self._full_text())
        self._editor.show()
        self._editor.setFocus(QtCore.Qt.MouseFocusReason)
        self._editor.selectAll()

    # ------------------------------------------------------------------------------------------------------------------
    def cancel(self) -> None:
        """
        Goes back on a drag or on what is being typed.

        """
        if self.is_typing():
            self._stop_typing()
        if self.dragging():
            self._press_position = None
            self._dragging = False
            self.setDown(False)
            self._on_drag_ended()
            self.drag_cancelled.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def click_event(self) -> None:
        """
        Lets the user type.

        """
        super().click_event()
        self.start_typing()

    # ------------------------------------------------------------------------------------------------------------------
    def hideEvent(self, event: QtGui.QHideEvent) -> None:  # noqa: N802
        """
        Goes back on a change which can no longer be finished.

        Args:
            event: The hide event.

        """
        self.cancel()
        super().hideEvent(event)

    # ------------------------------------------------------------------------------------------------------------------
    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:  # noqa: N802
        """
        Handles the keys which end typing or a drag.

        Args:
            watched: The field for typing, or anything during a drag.
            event: Any event it gets.

        Returns:
            True for those keys, which go no further.

        """
        if event.type() != QtCore.QEvent.KeyPress:
            return False
        key = event.key()
        if key == QtCore.Qt.Key_Escape and (self.dragging() or watched is self._editor):
            self.cancel()
            return True
        if watched is not self._editor:
            return False

        if key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            if _read(text=self._editor.text()) is None:
                self._show_problem(is_wrong=True)
            else:
                self._keep_typed()
            return True
        if key in (QtCore.Qt.Key_Tab, QtCore.Qt.Key_Backtab):
            self._keep_typed()
            self.left.emit(1 if key == QtCore.Qt.Key_Tab else -1)
            return True
        return False

    # ------------------------------------------------------------------------------------------------------------------
    def _keep_typed(self) -> None:
        """
        Ends typing, and emits typed if there is another number. Anything which is not
        a number changes nothing.

        """
        # -- Hiding the editor takes its focus, which ends the editing again
        if not self.is_typing():
            return
        text = self._editor.text()
        self._stop_typing()
        number = _read(text=text)
        if number is not None and text.strip() != self._full_text():
            self.typed.emit(number)

    # ------------------------------------------------------------------------------------------------------------------
    def _stop_typing(self) -> None:
        """
        Takes the editor away, and gives the keys back.

        """
        had_focus = self._editor.hasFocus()
        self._editor.setText("")

        # -- Without its signals, as this is not the user finishing
        with QtCore.QSignalBlocker(self._editor):
            self._editor.hide()
        before, self._focus_before = self._focus_before, None
        if had_focus and before is not None:
            try:
                before.setFocus()
            except RuntimeError:
                # -- It was deleted while the user was typing
                pass

    # ------------------------------------------------------------------------------------------------------------------
    def _show_problem(self, is_wrong: bool) -> None:
        """
        Shows whether what is typed is a number.

        Args:
            is_wrong: True for a red border.

        """
        self._editor.setStyleSheet(
            EDITOR_STYLE.format(
                text=theme.TEXT_STRONG.name(),
                field=theme.FIELD.name(),
                border="#e2534b" if is_wrong else self.colour().name(),
            ),
        )

    # -- Dragging
    # ------------------------------------------------------------------------------------------------------------------
    def _on_drag_started(self, value: float) -> None:
        """
        Listens for escape, wherever the keys go.

        Args:
            value: The number when the drag began, which is not used.

        """
        QtWidgets.QApplication.instance().installEventFilter(self)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_drag_ended(self, *args) -> None:
        """
        Stops listening for escape.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        QtWidgets.QApplication.instance().removeEventFilter(self)
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def _drag_distance(self, delta: QtCore.QPointF) -> float:
        """
        Only counts how far a drag has gone sideways.

        Args:
            delta: How far the mouse is from where it was pressed.

        Returns:
            The pixels, which are below 0 for the left.

        """
        return delta.x()

    # -- Drawing
    # ------------------------------------------------------------------------------------------------------------------
    def _full_text(self) -> str:
        """
        Writes the number out for typing and for the tool tip.

        Returns:
            The text, with up to 4 decimals.

        """
        text = _written(value=self.value(), decimals=4).rstrip("0").rstrip(".")
        return text or "0"

    # ------------------------------------------------------------------------------------------------------------------
    def _update_tool_tip(self, *args) -> None:
        """
        Says what the number is.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self.setToolTip(f"{self._label}: {self._full_text()}\nDrag to change it, click to type")

    # ------------------------------------------------------------------------------------------------------------------
    def _text_font(self) -> QtGui.QFont:
        """
        Gives the font of the letter and the number.

        Returns:
            The font.

        """
        font = QtGui.QFont(self.font())
        font.setPixelSize(self.TEXT_PIXELS)
        return font

    # ------------------------------------------------------------------------------------------------------------------
    def _text_rect(self) -> QtCore.QRect:
        """
        Gives where the number goes.

        Returns:
            The rectangle.

        """
        letter_width = QtGui.QFontMetrics(self._text_font()).horizontalAdvance(self._letter)
        return self.rect().adjusted(self.LETTER_LEFT + letter_width + 2, 0, -self.TEXT_RIGHT, 0)

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_background(self, painter: QtGui.QPainter) -> None:
        """
        Paints the body, in the colour of the field while it is dragged. There is no
        slider, as there are no limits.

        Args:
            painter: The painter, already active on this widget.

        """
        LayeredIconButton._paint_background(self, painter)
        if self.dragging():
            painter.setBrush(self._slider_colour())
            painter.drawRoundedRect(self._button_rect(), self.CORNER_RADIUS, self.CORNER_RADIUS)

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_content(self, painter: QtGui.QPainter) -> None:
        """
        Paints the letter and the number.

        Args:
            painter: The painter, already active on this widget.

        """
        painter.setFont(self._text_font())
        painter.setPen(self._letter_colour if self.isEnabled() else theme.TEXT_DISABLED)
        painter.drawText(
            self.rect().adjusted(self.LETTER_LEFT, 0, 0, 0),
            QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
            self._letter,
        )
        painter.setPen(theme.TEXT_STRONG)
        painter.drawText(
            self._text_rect(),
            QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
            self.text(),
        )


# ----------------------------------------------------------------------------------------------------------------------
def _written(value: float, decimals: int) -> str:
    """
    Writes a number.

    Args:
        value: The number.
        decimals: How many decimals it has.

    Returns:
        The text, which is never minus zero.

    """
    text = f"{value:.{decimals}f}"
    return text.lstrip("-") if float(text) == 0.0 else text


# ----------------------------------------------------------------------------------------------------------------------
def _read(text: str) -> float | None:
    """
    Reads what the user typed.

    Args:
        text: The text, in which a comma is as good as a point.

    Returns:
        The number, or None if it is not one.

    """
    try:
        number = float(text.strip().replace(",", "."))
    except ValueError:
        return None
    return number if math.isfinite(number) else None

"""
A small button which holds a number, shows it, and changes it when dragged.
"""
import math
from collections.abc import Callable
from typing import Any

from Qt import QtCore, QtGui

from .drag_button import DragButton


# ----------------------------------------------------------------------------------------------------------------------
class NumberButton(DragButton):
    """
    A DragButton with its value written below its icon. A click does nothing, and a
    double click resets the value if it was given one to go back to.

    It can be logarithmic, for a number which may be tiny or huge. Dragging then
    multiplies it, so it is as easy to set at either end.

    Connect value_changed to preview the number, and drag_finished and value_reset to
    keep it.
    """

    # -- Emitted with the value when a double click resets it
    value_reset = QtCore.Signal(float)

    # -- The same as a ColourButton beside it
    DEFAULT_SIZE = 26

    # -- The height of the number, and the size of its text
    TEXT_HEIGHT = 11
    TEXT_PIXELS = 9
    SMALLEST_TEXT_PIXELS = 7

    # -- How many pixels to drag across the whole range, or to double a number
    # -- which is logarithmic
    DRAG_PIXELS = 200.0
    DOUBLING_PIXELS = 50.0

    # -- Whether it only holds whole numbers. Here so that it is there while the
    # -- DragButton is being created.
    _whole = False

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        label: str,
        value: float,
        min_value: float,
        max_value: float,
        icon_path: str | None = None,
        tool_tip: str = "",
        logarithmic: bool = False,
        whole: bool = False,
        reset_value: float | None = None,
        decimals: int | None = None,
        colour: QtGui.QColor = None,
        parent: Any = None,
    ):
        """
        Creates the button.

        Args:
            label: What the number is called, which its tool tip starts with.
            value: The number to start with.
            min_value: The lowest it can be, which is above 0 if logarithmic.
            max_value: The highest it can be.
            icon_path: The file path of the icon.
            tool_tip: More about it, below the label.
            logarithmic: Whether dragging multiplies the number.
            whole: Whether it only holds whole numbers.
            reset_value: What a double click goes back to, or None for it to do nothing.
            decimals: How many decimal places to show at most, or None for as few as say
                roughly what it is, such as "1e-3" for a tiny number.
            colour: The colour of the icon and of the fill.
            parent: The parent widget.

        """
        super().__init__(
            value=value,
            min_value=min_value,
            max_value=max_value,
            drag_step=(max_value - min_value) / self.DRAG_PIXELS,
            colour=colour,
            parent=parent,
        )
        self._icon_path = icon_path
        self._logarithmic = logarithmic
        self._whole = whole
        self._label = label
        self._tool_tip = tool_tip
        self._reset_value = reset_value
        self._decimals = decimals
        self._hint = "Drag to change" if reset_value is None else "Drag to change, double-click to reset"

        # -- Whether the last press was a click, rather than a drag
        self._was_clicked = False

        self.set_flat(True)
        self.setFocusPolicy(QtCore.Qt.NoFocus)
        self.setCursor(QtCore.Qt.SizeHorCursor)
        self.setAccessibleName(label)
        self.setProperty("skinned_alive_hint", self._hint)
        self.setProperty("skinned_alive_icon", icon_path)
        self.value_changed.connect(self._update_tool_tip)
        self._update_tool_tip()

    # ------------------------------------------------------------------------------------------------------------------
    def fraction(self) -> float:
        """
        Where the number sits between the lowest and the highest.

        Returns:
            From 0 to 1.

        """
        if not self._logarithmic:
            return super().fraction()
        lowest = math.log(self.min_value())
        return (math.log(self.value()) - lowest) / (math.log(self.max_value()) - lowest)

    # ------------------------------------------------------------------------------------------------------------------
    def follow(self, changed: Any, get_value: Callable[[], float]) -> None:
        """
        Keeps the button on the number in use, however it was changed. This does
        not emit value_changed, which is then only for the user. It lets go of
        the signal once the button is destroyed.

        Args:
            changed: The signal which is emitted when the number may have changed.
            get_value: Gives the number in use.

        """
        def on_changed(*args: Any) -> None:
            """
            Shows the number in use, unless the user is dragging it.

            Args:
                *args: Whatever the signal passes, which is not used.

            """
            if self.dragging():
                return
            with QtCore.QSignalBlocker(self):
                self.set_value(get_value())
            self._update_tool_tip()

        on_changed()
        changed.connect(on_changed)
        self.destroyed.connect(lambda *args: changed.disconnect(on_changed))

    # ------------------------------------------------------------------------------------------------------------------
    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        """
        Forgets the last click.

        Args:
            event: The mouse event.

        """
        self._was_clicked = False
        super().mousePressEvent(event)

    # ------------------------------------------------------------------------------------------------------------------
    def click_event(self) -> None:
        """
        Notes the click, as it may be the first half of a double click.

        """
        self._was_clicked = True
        super().click_event()

    # ------------------------------------------------------------------------------------------------------------------
    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        """
        Resets the value.

        Args:
            event: The mouse event.

        """
        # -- Not straight after a drag, as that is the user starting another
        is_reset = self._was_clicked and self._reset_value is not None
        if event.button() != QtCore.Qt.LeftButton or not is_reset:
            super().mouseDoubleClickEvent(event)
            return
        self.set_value(self._reset_value)
        self.value_reset.emit(self.value())
        event.accept()

    # ------------------------------------------------------------------------------------------------------------------
    def text(self) -> str:
        """
        Gives the number as it is written, short enough to fit.

        Returns:
            The text, such as "0.25" or "12k".

        """
        value = self.value()
        if self._decimals is not None:
            text = f"{value:.{self._decimals}f}"
            return text.rstrip("0").rstrip(".") if self._decimals else text
        for size, suffix in ((1e6, "M"), (1e3, "k")):
            if abs(value) >= size:
                return f"{value / size:.3g}{suffix}"
        if 0.0 < abs(value) < 0.01:
            return f"{value:.0e}".replace("e-0", "e-")
        return f"{value:.2g}" if abs(value) < 10.0 else f"{value:.3g}"

    # ------------------------------------------------------------------------------------------------------------------
    def _value_after_drag(self, pixels: float) -> float:
        """
        Gives the number once it has been dragged.

        Args:
            pixels: How far, which is above 0 for right or up.

        Returns:
            The number.

        """
        if self._logarithmic:
            # -- Kept within what a float can hold before it is clamped
            doublings = max(-200.0, min(200.0, pixels / self.DOUBLING_PIXELS))
            return self._press_value * 2.0 ** doublings
        return super()._value_after_drag(pixels)

    # ------------------------------------------------------------------------------------------------------------------
    def _clamp(self, value: float) -> float:
        """
        Keeps a number within the range, and whole if it has to be.

        Args:
            value: The number.

        Returns:
            The nearest one it can hold.

        """
        return super()._clamp(round(value) if self._whole else value)

    # ------------------------------------------------------------------------------------------------------------------
    def set_tool_tip(self, tool_tip: str) -> None:
        """
        Changes what the tool tip says below the number.

        Args:
            tool_tip: The text.

        """
        self._tool_tip = tool_tip
        self._update_tool_tip()

    # ------------------------------------------------------------------------------------------------------------------
    def _update_tool_tip(self, *args: Any) -> None:
        """
        Says what the number is.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        value = f"{self.value():.4g}" if self._decimals is None else self.text()
        lines = [f"{self._label}: {value}", self._tool_tip, self._hint]
        self.setProperty("skinned_alive_value", value)
        self.setToolTip("\n".join(filter(None, lines)))

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_content(self, painter: QtGui.QPainter) -> None:
        """
        Paints the icon with the number below it.

        Args:
            painter: The painter, already active on this widget.

        """
        text_rect = QtCore.QRectF(0, self.height() - self.TEXT_HEIGHT - 1, self.width(), self.TEXT_HEIGHT)
        if not self._icon_path:
            text_rect = QtCore.QRectF(self.rect())
        else:
            size = int(text_rect.top()) - 1
            pixmap = self._cached_pixmap(
                path=self._icon_path,
                size=QtCore.QSize(size, size),
                colour=self.colour(),
            )
            ratio = pixmap.devicePixelRatio()
            width, height = pixmap.width() / ratio, pixmap.height() / ratio
            painter.drawPixmap(
                QtCore.QRectF((self.width() - width) * 0.5, 2 + (size - height) * 0.5, width, height),
                pixmap,
                QtCore.QRectF(pixmap.rect()),
            )

        font = painter.font()
        font.setPixelSize(self.TEXT_PIXELS)

        # -- A long number is written smaller, rather than cut off
        while (
            font.pixelSize() > self.SMALLEST_TEXT_PIXELS
            and QtGui.QFontMetricsF(font).horizontalAdvance(self.text()) > self.width() - 2
        ):
            font.setPixelSize(font.pixelSize() - 1)
        painter.setFont(font)
        painter.setPen(self.palette().color(QtGui.QPalette.ButtonText))
        painter.drawText(text_rect, QtCore.Qt.AlignCenter, self.text())

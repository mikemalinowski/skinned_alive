"""
A SnapSliderWidget which goes up and down, to fit in the tools column.
"""
from typing import Any

from Qt import QtCore, QtGui

from .layered_icon_button import LayeredIconButton
from .number_button import NumberButton
from .snap_slider_widget import SnapSliderWidget


# ----------------------------------------------------------------------------------------------------------------------
class VerticalSnapSlider(SnapSliderWidget):
    """
    A slider with its highest value at the top, which springs back when let go of.
    Unlike the horizontal one it takes the same distance to drag across its range
    whatever its size, as it is far shorter.
    """

    DEFAULT_SIZE = NumberButton.DEFAULT_SIZE
    DEFAULT_HEIGHT = 84

    # -- The height of the handle and of the label at each end
    HANDLE_HEIGHT = 14
    LABEL_HEIGHT = 14
    TEXT_PIXELS = 9

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        min_value: float = 0.0,
        max_value: float = 1.0,
        rest_value: float = 0.5,
        drag_pixels: float = 200.0,
        top_label: str = "",
        bottom_label: str = "",
        colour: QtGui.QColor = None,
        parent: Any = None,
    ):
        """
        Creates the slider at its rest value.

        Args:
            min_value: The value at the bottom.
            max_value: The value at the top.
            rest_value: The value it springs back to.
            drag_pixels: How far to drag to go from one end to the other.
            top_label: What is written at the top.
            bottom_label: What is written at the bottom.
            colour: The colour of the handle and the labels.
            parent: The parent widget.

        """
        self._drag_pixels = drag_pixels
        self._top_label = top_label
        self._bottom_label = bottom_label
        super().__init__(
            min_value=min_value,
            max_value=max_value,
            rest_value=rest_value,
            colour=colour,
            parent=parent,
        )
        self.set_flat(True)
        self.setFocusPolicy(QtCore.Qt.NoFocus)
        self.setCursor(QtCore.Qt.SizeVerCursor)

    # ------------------------------------------------------------------------------------------------------------------
    def sizeHint(self) -> QtCore.QSize:  # noqa: N802
        """
        Gives the size it would like to be.

        Returns:
            As wide as a button.

        """
        return QtCore.QSize(self.DEFAULT_SIZE, self.DEFAULT_HEIGHT)

    # ------------------------------------------------------------------------------------------------------------------
    def _drag_distance(self, delta: QtCore.QPointF) -> float:
        """
        Only counts how far up the mouse went.

        Args:
            delta: How far it went from the press.

        Returns:
            The pixels.

        """
        return -delta.y()

    # ------------------------------------------------------------------------------------------------------------------
    def _update_drag_step(self) -> None:
        """
        Makes dragging as far as asked for cross the whole range.

        """
        self.set_drag_step((self.max_value() - self.min_value()) / self._drag_pixels)

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_background(self, painter: QtGui.QPainter) -> None:
        """
        Paints the body, the track and the label at each end.

        Args:
            painter: The painter, already active on this widget.

        """
        LayeredIconButton._paint_background(self, painter)
        top = self.LABEL_HEIGHT
        painter.fillRect(
            QtCore.QRectF(self.width() * 0.5 - 1, top, 2, self.height() - 2 * top),
            self.palette().color(QtGui.QPalette.Mid),
        )

        self._set_text_size(painter=painter)
        painter.setPen(self._accent_colour())
        for y, label in ((0, self._top_label), (self.height() - top, self._bottom_label)):
            painter.drawText(
                QtCore.QRectF(0, y, self.width(), top),
                QtCore.Qt.AlignCenter,
                label,
            )

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_content(self, painter: QtGui.QPainter) -> None:
        """
        Paints the handle, which has how much of the way up it is as a percentage
        while it is dragged.

        Args:
            painter: The painter, already active on this widget.

        """
        room = self.height() - 2 * self.LABEL_HEIGHT - self.HANDLE_HEIGHT
        handle = QtCore.QRectF(
            2.5,
            self.LABEL_HEIGHT + room * (1.0 - self.fraction()) + 0.5,
            self.width() - 5,
            self.HANDLE_HEIGHT - 1,
        )
        colour = self._accent_colour()
        fill = QtGui.QColor(colour)
        fill.setAlpha(self.slider_drag_alpha() if self.dragging() else self.slider_alpha())
        painter.setPen(QtGui.QPen(colour, 1))
        painter.setBrush(fill)
        painter.drawRoundedRect(handle, self.CORNER_RADIUS, self.CORNER_RADIUS)

        if self.dragging():
            self._set_text_size(painter=painter)
            painter.setPen(self.palette().color(QtGui.QPalette.ButtonText))
            painter.drawText(handle, QtCore.Qt.AlignCenter, f"{self.fraction() * 100:.0f}")

    # ------------------------------------------------------------------------------------------------------------------
    def _set_text_size(self, painter: QtGui.QPainter) -> None:
        """
        Makes text small enough to fit.

        Args:
            painter: The painter.

        """
        font = painter.font()
        font.setPixelSize(self.TEXT_PIXELS)
        painter.setFont(font)

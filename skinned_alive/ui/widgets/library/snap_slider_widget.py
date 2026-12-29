"""
This holds the SnapSliderWidget, a wide DragButton whose value only lasts while
it is dragged. It rests at a value (0 by default), follows the mouse while
dragged, and snaps back to rest when released.

It suits live edits: connect drag_started to begin an edit, value_changed (while
dragging() is True) to preview it, and drag_finished to keep it. The value is
shown as a handle on a track between the minimum and maximum, rather than as the
fill from the left which a DragButton draws.
"""
from Qt import QtCore
from Qt import QtGui
from Qt import QtWidgets

from .drag_button import DragButton
from .layered_icon_button import LayeredIconButton


# ----------------------------------------------------------------------------------------------------------------------
class SnapSliderWidget(DragButton):
    """
    A slider which springs back to its rest value when released. Dragging across
    the whole track moves the value from the minimum to the maximum, whatever
    the width of the button: the drag speed is worked out as each press begins.

    drag_finished is emitted with the value at release, and only then does the
    value go back to rest. That last value_changed comes after dragging() has
    become False, so a listener previewing live edits can tell it apart.
    """

    # -- How many times the button's height its width is when nothing else decides it
    DEFAULT_WIDTH_FACTOR = 7

    # -- How much wider than the button is high the handle is
    HANDLE_WIDTH_FACTOR = 1.3

    # -- The gap between the handle and the top and bottom of the button
    HANDLE_MARGIN = 3

    # -- The size of the corner marker, when it is shown
    CORNER_SIZE = 6.0

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
            self,
            min_value: float = -1.0,
            max_value: float = 1.0,
            rest_value: float = 0.0,
            value_format: str = "{:.2g}",
            show_corner: bool = False,
            colour: QtGui.QColor = None,
            parent: QtWidgets.QWidget = None,
    ):
        """
        Sets up the slider at its rest value.

        Args:
            min_value: The value at the left end of the track.
            max_value: The value at the right end of the track.
            rest_value: The value it starts at and springs back to.
            value_format: How the value on the handle is written, as for
                str.format.
            show_corner: True to draw a small triangle in the top right
                corner, as some panels use to mark buttons which act on them.
            colour: The colour of the handle, the end labels and the corner.
            parent: The parent widget.

        """
        super(SnapSliderWidget, self).__init__(
            value=rest_value,
            min_value=min_value,
            max_value=max_value,
            colour=colour,
            parent=parent,
        )

        self._rest_value = self._clamp(rest_value)
        self._value_format = value_format
        self._show_corner = bool(show_corner)

        self.drag_finished.connect(self._spring_back)
        self._update_drag_step()

    # ------------------------------------------------------------------------------------------------------------------
    def rest_value(self) -> float:
        """
        The value the slider rests at and springs back to.

        Returns:
            The rest value.

        """
        return self._rest_value

    # ------------------------------------------------------------------------------------------------------------------
    def set_rest_value(self, rest_value: float):
        """
        Sets the value the slider rests at, and moves it there unless it is
        being dragged.

        Args:
            rest_value: The new rest value, clamped to the range.

        """
        self._rest_value = self._clamp(rest_value)

        if not self.dragging():
            self.set_value(self._rest_value)

    # ------------------------------------------------------------------------------------------------------------------
    def sizeHint(self) -> QtCore.QSize:
        """
        The size the slider would like to be.

        Returns:
            DEFAULT_WIDTH_FACTOR times DEFAULT_SIZE wide, and DEFAULT_SIZE high.

        """
        return QtCore.QSize(self.DEFAULT_SIZE * self.DEFAULT_WIDTH_FACTOR, self.DEFAULT_SIZE)

    # ------------------------------------------------------------------------------------------------------------------
    def mousePressEvent(self, event: QtGui.QMouseEvent):
        """
        Works out the drag speed for the width and range as they are now, so
        the whole track spans the range, then starts the press as usual.

        Args:
            event: The mouse event.

        """
        self._update_drag_step()
        super(SnapSliderWidget, self).mousePressEvent(event)

    # ------------------------------------------------------------------------------------------------------------------
    def _spring_back(self, _value: float):
        """
        Puts the value back to rest once a drag has finished.

        Args:
            _value: The value at release, which listeners have already had.

        """
        self.set_value(self._rest_value)

    # ------------------------------------------------------------------------------------------------------------------
    def _update_drag_step(self):
        """
        Sets how much a pixel of dragging moves the value, so dragging across
        the whole track moves it from the minimum to the maximum.

        """
        width = max(1.0, self._track().width())
        self.set_drag_step((self.max_value() - self.min_value()) / width)

    # ------------------------------------------------------------------------------------------------------------------
    def _label_width(self) -> float:
        """
        The width of the space for each end label. The ends are square.

        Returns:
            The width in pixels.

        """
        return float(self.height())

    # ------------------------------------------------------------------------------------------------------------------
    def _track(self) -> QtCore.QRectF:
        """
        The line the handle runs along, between the end labels.

        Returns:
            The rectangle of the track.

        """
        label_width = self._label_width()
        return QtCore.QRectF(
            label_width,
            self.height() * 0.5 - 1,
            self.width() - 2 * label_width,
            2,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _accent_colour(self) -> QtGui.QColor:
        """
        The colour the handle, the labels and the corner are drawn in.

        Returns:
            The colour of the button, or the highlight colour when it has none.

        """
        if self.colour() is not None:
            return QtGui.QColor(self.colour())

        return self.palette().color(QtGui.QPalette.ColorRole.Highlight)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _number_text(value: float) -> str:
        """
        Writes an end value: whole numbers without a point.

        Args:
            value: The value.

        Returns:
            The text, such as "-1" or "0.5".

        """
        if float(value).is_integer():
            return str(int(value))

        return f"{value:g}"

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_background(self, painter: QtGui.QPainter):
        """
        Paints the body, the track and the minimum and maximum at its ends. The
        fill from the left which a DragButton draws is left out, as the handle
        shows the value.

        Args:
            painter: The painter, already active on this widget.

        """
        LayeredIconButton._paint_background(self, painter)

        painter.fillRect(self._track(), self.palette().color(QtGui.QPalette.ColorRole.Mid))

        label_width = self._label_width()
        painter.setPen(self._accent_colour())
        painter.drawText(
            QtCore.QRectF(0, 0, label_width, self.height()),
            QtCore.Qt.AlignmentFlag.AlignCenter,
            self._number_text(self.min_value()),
        )
        painter.drawText(
            QtCore.QRectF(self.width() - label_width, 0, label_width, self.height()),
            QtCore.Qt.AlignmentFlag.AlignCenter,
            self._number_text(self.max_value()),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_content(self, painter: QtGui.QPainter):
        """
        Paints the handle at the value with the value written on it, and the
        corner marker when it is shown.

        Args:
            painter: The painter, already active on this widget.

        """
        colour = self._accent_colour()
        track = self._track()

        handle_width = self.height() * self.HANDLE_WIDTH_FACTOR
        centre = track.left() + track.width() * self.fraction()
        handle = QtCore.QRectF(
            centre - handle_width * 0.5,
            self.HANDLE_MARGIN,
            handle_width,
            self.height() - 2 * self.HANDLE_MARGIN,
        )

        # -- Brighter while dragged, like the fill of a DragButton
        fill = QtGui.QColor(colour)
        fill.setAlpha(self.slider_drag_alpha() if self.dragging() else self.slider_alpha())
        painter.setPen(QtGui.QPen(colour, 1))
        painter.setBrush(fill)
        painter.drawRoundedRect(handle, self.CORNER_RADIUS, self.CORNER_RADIUS)

        painter.setPen(self.palette().color(QtGui.QPalette.ColorRole.ButtonText))
        painter.drawText(
            handle,
            QtCore.Qt.AlignmentFlag.AlignCenter,
            self._value_format.format(self.value()),
        )

        if self._show_corner:
            self._paint_corner(painter=painter, colour=colour)

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_corner(self, painter: QtGui.QPainter, colour: QtGui.QColor):
        """
        Paints the small triangle in the top right corner.

        Args:
            painter: The painter, already active on this widget.
            colour: The colour to fill it with.

        """
        size = self.CORNER_SIZE
        right = self.width() - 1.0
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

"""
This holds the DragButton, which acts as a normal button when it is clicked but acts
as a slider when it is clicked and dragged. Its background is painted as a slider which
shows where its value sits between its minimum and maximum.
"""
from Qt import QtCore
from Qt import QtGui
from Qt import QtWidgets

from .layered_icon_button import LayeredIconButton


# ----------------------------------------------------------------------------------------------------------------------
class DragButton(LayeredIconButton):
    """
    A button which emits clicked when it is clicked and released without moving, and
    changes its value when it is clicked and dragged.

    Dragging right or up increases the value, and dragging left or down decreases it.
    Every pixel dragged changes the value by drag_step, or by less while ctrl is held
    and by more while shift is.
    """

    # -- How much faster a drag goes while each key is held
    CTRL_SPEED = 0.25
    SHIFT_SPEED = 2.0

    # -- Emitted with the new value whenever the value changes
    value_changed = QtCore.Signal(float)

    # -- Emitted when a drag begins, with the value at the start of the drag
    drag_started = QtCore.Signal(float)

    # -- Emitted when a drag ends, with the value at the end of the drag
    drag_finished = QtCore.Signal(float)

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
            self,
            value: float = 0.0,
            min_value: float = 0.0,
            max_value: float = 1.0,
            drag_step: float = 0.01,
            colour: QtGui.QColor = None,
            parent: QtWidgets.QWidget = None,
    ):
        """
        Sets up the button with its value range.

        Args:
            value: The starting value, which is clamped to the range.
            min_value: The lowest value the button can be dragged to.
            max_value: The highest value the button can be dragged to.
            drag_step: How much the value changes for each pixel that is dragged.
            colour: The colour which the icons and the slider are drawn in.
            parent: The parent widget.

        """
        super(DragButton, self).__init__(colour=colour, parent=parent)

        self._min_value = float(min(min_value, max_value))
        self._max_value = float(max(min_value, max_value))
        self._drag_step = float(drag_step)
        self._value = self._clamp(value)

        # -- How opaque the slider fill is when idle and when being dragged
        self._slider_alpha = 70
        self._slider_drag_alpha = 130

        # -- The state of the mouse interaction which is in progress
        self._press_position = None
        self._press_value = self._value
        self._dragging = False

        # -- How far the mouse is from the press, and how far that counts as once the
        # -- keys which were held are allowed for
        self._mouse_pixels = 0.0
        self._counted_pixels = 0.0

    # ------------------------------------------------------------------------------------------------------------------
    def value(self) -> float:
        """
        The current value of the button.

        Returns:
            The value, which is always within min_value and max_value.

        """
        return self._value

    # ------------------------------------------------------------------------------------------------------------------
    def set_value(self, value: float):
        """
        Sets the value of the button, clamped to its range. The value_changed signal
        is emitted if the value changes.

        Args:
            value: The new value.

        """
        value = self._clamp(value)

        if value == self._value:
            return

        self._value = value
        self.update()
        self.value_changed.emit(self._value)

    # ------------------------------------------------------------------------------------------------------------------
    def min_value(self) -> float:
        """
        The lowest value the button can have.

        Returns:
            The minimum value.

        """
        return self._min_value

    # ------------------------------------------------------------------------------------------------------------------
    def set_min_value(self, min_value: float):
        """
        Sets the lowest value the button can have, pulling the maximum and the current
        value along with it if they fall below it.

        Args:
            min_value: The new minimum value.

        """
        self._min_value = float(min_value)
        self._max_value = max(self._max_value, self._min_value)
        self.set_value(self._value)
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def max_value(self) -> float:
        """
        The highest value the button can have.

        Returns:
            The maximum value.

        """
        return self._max_value

    # ------------------------------------------------------------------------------------------------------------------
    def set_max_value(self, max_value: float):
        """
        Sets the highest value the button can have, pulling the minimum and the current
        value along with it if they fall above it.

        Args:
            max_value: The new maximum value.

        """
        self._max_value = float(max_value)
        self._min_value = min(self._min_value, self._max_value)
        self.set_value(self._value)
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def drag_step(self) -> float:
        """
        How much the value changes for each pixel that is dragged.

        Returns:
            The drag step.

        """
        return self._drag_step

    # ------------------------------------------------------------------------------------------------------------------
    def set_drag_step(self, drag_step: float):
        """
        Sets how much the value changes for each pixel that is dragged.

        Args:
            drag_step: The new drag step.

        """
        self._drag_step = float(drag_step)

    # ------------------------------------------------------------------------------------------------------------------
    def slider_alpha(self) -> int:
        """
        How opaque the slider fill is while the button is not being dragged.

        Returns:
            The alpha, from 0 (invisible) to 255 (solid).

        """
        return self._slider_alpha

    # ------------------------------------------------------------------------------------------------------------------
    def set_slider_alpha(self, slider_alpha: int):
        """
        Sets how opaque the slider fill is while the button is not being dragged.

        Args:
            slider_alpha: The alpha, from 0 (invisible) to 255 (solid).

        """
        self._slider_alpha = max(0, min(255, int(slider_alpha)))
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def slider_drag_alpha(self) -> int:
        """
        How opaque the slider fill is while the button is being dragged.

        Returns:
            The alpha, from 0 (invisible) to 255 (solid).

        """
        return self._slider_drag_alpha

    # ------------------------------------------------------------------------------------------------------------------
    def set_slider_drag_alpha(self, slider_drag_alpha: int):
        """
        Sets how opaque the slider fill is while the button is being dragged.

        Args:
            slider_drag_alpha: The alpha, from 0 (invisible) to 255 (solid).

        """
        self._slider_drag_alpha = max(0, min(255, int(slider_drag_alpha)))
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def dragging(self) -> bool:
        """
        Whether the button is currently being dragged.

        Returns:
            True while a drag is in progress.

        """
        return self._dragging

    # ------------------------------------------------------------------------------------------------------------------
    def fraction(self) -> float:
        """
        Where the value sits between the minimum and the maximum.

        Returns:
            A value between 0 and 1. This is 0 when the range is empty.

        """
        span = self._max_value - self._min_value

        if span <= 0:
            return 0.0

        return (self._value - self._min_value) / span

    # ------------------------------------------------------------------------------------------------------------------
    def mousePressEvent(self, event: QtGui.QMouseEvent):
        """
        Remembers where the press happened, as it is not yet known whether this is a
        click or the start of a drag.

        Args:
            event: The mouse event.

        """
        if event.button() != QtCore.Qt.LeftButton:
            super(DragButton, self).mousePressEvent(event)
            return

        self._press_position = event.position()
        self._press_value = self._value
        self._mouse_pixels = 0.0
        self._counted_pixels = 0.0
        self._dragging = False

        self.setDown(True)
        event.accept()

    # ------------------------------------------------------------------------------------------------------------------
    def mouseMoveEvent(self, event: QtGui.QMouseEvent):
        """
        Turns the press into a drag once the mouse has moved far enough, and then
        changes the value by the distance dragged.

        Args:
            event: The mouse event.

        """
        if self._press_position is None:
            super(DragButton, self).mouseMoveEvent(event)
            return

        pixels = self._drag_distance(event.position() - self._press_position)

        # -- Small wobbles during a click should not count as a drag
        if not self._dragging:
            if abs(pixels) < QtWidgets.QApplication.startDragDistance():
                event.accept()
                return

            self._dragging = True
            self.drag_started.emit(self._value)

        # -- Only what was moved since the last event, so that pressing or letting go of a
        # -- key during a drag does not make the value jump
        self._counted_pixels += (pixels - self._mouse_pixels) * self._drag_speed(modifiers=event.modifiers())
        self._mouse_pixels = pixels
        self.set_value(self._value_after_drag(self._counted_pixels))
        event.accept()

    # ------------------------------------------------------------------------------------------------------------------
    def mouseReleaseEvent(self, event: QtGui.QMouseEvent):
        """
        Ends the interaction, emitting drag_finished if this was a drag or clicked
        if it was a click which was released over the button.

        Args:
            event: The mouse event.

        """
        if event.button() != QtCore.Qt.LeftButton or self._press_position is None:
            super(DragButton, self).mouseReleaseEvent(event)
            return

        was_dragging = self._dragging

        self._press_position = None
        self._dragging = False
        self.setDown(False)
        event.accept()

        if was_dragging:
            self.drag_finished.emit(self._value)
            return

        # -- A press which wanders off the button before release is not a click
        if self.rect().contains(event.position().toPoint()):
            self.click_event()

    # ------------------------------------------------------------------------------------------------------------------
    def click_event(self):
        """
        Called when the button is clicked without dragging. This emits the clicked
        signal (toggling the button first if it is checkable), and is there for
        subclasses to extend.

        """
        self.click()

    # ------------------------------------------------------------------------------------------------------------------
    def _drag_distance(self, delta: QtCore.QPointF) -> float:
        """
        Works out how far a drag has gone. Right and up both read as an increase.

        Args:
            delta: How far the mouse is from where it was pressed.

        Returns:
            The pixels, which are below 0 for a decrease.

        """
        return delta.x() - delta.y()

    # ------------------------------------------------------------------------------------------------------------------
    def _drag_speed(self, modifiers: QtCore.Qt.KeyboardModifiers) -> float:
        """
        Works out how much each pixel of a drag counts for.

        Args:
            modifiers: The keys which are held.

        Returns:
            1.0 with neither ctrl nor shift. With both, each has its effect.

        """
        speed = 1.0
        if modifiers & QtCore.Qt.ControlModifier:
            speed *= self.CTRL_SPEED
        if modifiers & QtCore.Qt.ShiftModifier:
            speed *= self.SHIFT_SPEED
        return speed

    # ------------------------------------------------------------------------------------------------------------------
    def _value_after_drag(self, pixels: float) -> float:
        """
        Works out the value for a drag from where it was pressed. Subclasses can
        re-implement this for a value which does not change evenly.

        Args:
            pixels: How far it was dragged, which is above 0 for right or up.

        Returns:
            The value, which does not have to be within the range.

        """
        return self._press_value + (pixels * self._drag_step)

    # ------------------------------------------------------------------------------------------------------------------
    def _clamp(self, value: float) -> float:
        """
        Keeps a value within the range of the button.

        Args:
            value: The value to clamp.

        Returns:
            The value, limited to min_value and max_value.

        """
        return max(self._min_value, min(self._max_value, float(value)))

    # ------------------------------------------------------------------------------------------------------------------
    def _slider_colour(self) -> QtGui.QColor:
        """
        The colour of the slider fill.

        Returns:
            The colour of the button if it has one, otherwise the highlight colour,
            made see-through so the icons stay readable.

        """
        if self.colour() is not None:
            colour = QtGui.QColor(self.colour())

        else:
            colour = self.palette().color(QtGui.QPalette.Highlight)

        colour.setAlpha(self._slider_drag_alpha if self._dragging else self._slider_alpha)

        return colour

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_background(self, painter: QtGui.QPainter):
        """
        Paints the body of the button, and then fills it from the left as far as the
        value reaches, like a slider.

        Args:
            painter: The painter, already active on this widget.

        """
        super(DragButton, self)._paint_background(painter)

        fraction = self.fraction()

        if fraction <= 0:
            return

        # -- Clip to the rounded body so the fill keeps its rounded corners
        body = QtGui.QPainterPath()
        body.addRoundedRect(
            self._button_rect(),
            self.CORNER_RADIUS,
            self.CORNER_RADIUS,
        )

        fill_rect = QtCore.QRectF(self._button_rect())
        fill_rect.setWidth(fill_rect.width() * fraction)

        painter.save()
        painter.setClipPath(body)
        painter.fillRect(fill_rect, self._slider_colour())
        painter.restore()

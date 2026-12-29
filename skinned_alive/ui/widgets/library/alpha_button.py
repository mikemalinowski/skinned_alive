"""
A small slider for an alpha, which shows its number. Drag it to change the
alpha, and click it to mute and to bring back what it was. The slider only fills
while the mouse is on it, so that a list of these stays quiet.
"""
from Qt import QtCore, QtGui, QtWidgets

from .drag_button import DragButton
from .layered_icon_button import LayeredIconButton
from ..supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class AlphaButton(DragButton):
    """
    A DragButton from 0 to 1. While it is muted it shows the alpha it would go
    back to, struck through.

    A whole edit ends in one signal, so that it can be one undo step:

        button.previewed.connect(show_alpha)       # many times during a drag
        button.committed.connect(set_alpha)        # once, for a drag or a click
    """

    # -- Emitted while dragging, with the alpha so far
    previewed = QtCore.Signal(float)

    # -- Emitted at the end of an edit, with the alpha before it and the new one
    committed = QtCore.Signal(float, float)

    SIZE = QtCore.QSize(48, 18)
    CORNER_RADIUS = 3

    # -- In points
    FONT_SIZE = 8

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        value: float = 1.0,
        colour: QtGui.QColor = theme.ACCENT,
        parent: QtWidgets.QWidget | None = None,
    ):
        """
        Creates the button.

        Args:
            value: The alpha to start with, from 0 to 1.
            colour: The colour of the slider.
            parent: The parent widget.

        """
        super().__init__(
            value=value,
            colour=colour,
            parent=parent,
        )

        # -- What a click brings back when the alpha is 0
        self._restore_value = self.value() or 1.0

        # -- The alpha when the drag began
        self._start_value = self.value()

        self.set_flat(True)
        self.setFixedSize(self.SIZE)
        self.setToolTip("Drag to change the alpha, click to mute")
        self.drag_started.connect(self._on_drag_started)
        self.value_changed.connect(self._on_value_changed)
        self.drag_finished.connect(self._on_drag_finished)

    # ------------------------------------------------------------------------------------------------------------------
    def restore_value(self) -> float:
        """
        Gives the alpha which a click on the muted button brings back.

        Returns:
            The alpha, which is never 0.

        """
        return self._restore_value

    # ------------------------------------------------------------------------------------------------------------------
    def set_restore_value(self, value: float) -> None:
        """
        Sets the alpha which a click on the muted button brings back. This is
        for a button which takes the place of another.

        Args:
            value: The alpha. 0 is ignored, as it would bring nothing back.

        """
        if value > 0.0:
            self._restore_value = self._clamp(value)
            self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def click_event(self) -> None:
        """
        Mutes, or brings back the alpha from before it was muted.

        """
        before = self.value()
        self.set_value(0.0 if before > 0.0 else self._restore_value)
        self.committed.emit(before, self.value())
        super().click_event()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_drag_started(self, value: float) -> None:
        """
        Notes the alpha before the drag.

        Args:
            value: The alpha.

        """
        self._start_value = value

    # ------------------------------------------------------------------------------------------------------------------
    def _on_value_changed(self, value: float) -> None:
        """
        Shows the drag as it goes, and notes what a click should bring back.
        During a drag that waits for the end, as a drag down to 0 passes every
        small number on its way.

        Args:
            value: The new alpha.

        """
        if self.dragging():
            self.previewed.emit(value)
        else:
            self.set_restore_value(value=value)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_drag_finished(self, value: float) -> None:
        """
        Emits the drag as one edit, unless it ended where it began.

        Args:
            value: The alpha at the end of the drag.

        """
        self.set_restore_value(value=value or self._start_value)
        if value != self._start_value:
            self.committed.emit(self._start_value, value)

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_background(self, painter: QtGui.QPainter) -> None:
        """
        Draws the body, and fills it like a slider only while it is being used.

        Args:
            painter: The painter, already active on this widget.

        """
        if self.dragging() or (self.isEnabled() and self.underMouse()):
            super()._paint_background(painter)
        else:
            LayeredIconButton._paint_background(self, painter)

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_content(self, painter: QtGui.QPainter) -> None:
        """
        Writes the alpha in the middle.

        Args:
            painter: The painter, already active on this widget.

        """
        muted = self.value() <= 0.0 and not self.dragging()
        font = self.font()
        font.setPointSize(self.FONT_SIZE)
        font.setStrikeOut(muted)
        painter.setFont(font)

        # -- In full is the usual, so only another alpha stands out
        is_quiet = muted or self.value() >= 1.0
        painter.setPen(theme.TEXT_DIM if is_quiet else theme.TEXT)
        painter.drawText(
            self.rect(),
            QtCore.Qt.AlignCenter,
            f"{self._restore_value if muted else self.value():.2f}",
        )

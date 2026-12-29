"""
The thin border, in the dimmed colour of a domain, which is round each panel and round
the viewport.
"""
from Qt import QtCore, QtGui, QtWidgets

from .bordered_container import BorderedContainer
from ..supporting import theme

# -- How much of the colour is in the border, from 0.0 to 1.0
COLOUR_AMOUNT = 0.35

# -- The room for the border on every side of what is inside
MARGIN = 3


# ----------------------------------------------------------------------------------------------------------------------
def paint_colour_frame(widget: QtWidgets.QWidget, colour: QtGui.QColor | None) -> None:
    """
    Draws the border along the edges of a widget. Call it from its paintEvent.

    Args:
        widget: The widget, which keeps MARGIN free on every side.
        colour: The colour, which is dimmed here, or None for grey.

    """
    painter = QtGui.QPainter(widget)
    painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
    painter.setPen(frame_colour(colour=colour))
    painter.setBrush(QtCore.Qt.NoBrush)

    # -- Inset by half the line, so that all of it is inside the widget
    radius = BorderedContainer.CORNER_RADIUS
    painter.drawRoundedRect(QtCore.QRectF(widget.rect()).adjusted(0.5, 0.5, -0.5, -0.5), radius, radius)
    painter.end()


# ----------------------------------------------------------------------------------------------------------------------
def frame_colour(colour: QtGui.QColor | None) -> QtGui.QColor:
    """
    Gives the colour the border is drawn in.

    Args:
        colour: The colour of the domain, or None if there is none.

    Returns:
        The colour, dimmed, or grey.

    """
    if colour is None:
        return QtGui.QColor(theme.LINE)
    return theme.mixed(
        colour=colour,
        background=theme.PANEL,
        amount=COLOUR_AMOUNT,
    )


# ----------------------------------------------------------------------------------------------------------------------
class ColourFrame(QtWidgets.QWidget):
    """
    Holds one widget, with the border round it. The colour can be changed at any time,
    which does not move the widget.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, widget: QtWidgets.QWidget, parent: QtWidgets.QWidget | None = None):
        """
        Puts the widget inside, with a grey border.

        Args:
            widget: The widget, which this takes ownership of.
            parent: The parent widget.

        """
        super().__init__(parent)
        self._colour: QtGui.QColor | None = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(MARGIN, MARGIN, MARGIN, MARGIN)
        layout.addWidget(widget)

    # ------------------------------------------------------------------------------------------------------------------
    def colour(self) -> QtGui.QColor | None:
        """
        Gives the colour it was given.

        Returns:
            The colour before it is dimmed, or None.

        """
        return self._colour

    # ------------------------------------------------------------------------------------------------------------------
    def set_colour(self, colour: QtGui.QColor | None) -> None:
        """
        Changes the colour of the border.

        Args:
            colour: The colour, which is dimmed, or None for grey.

        """
        self._colour = QtGui.QColor(colour) if colour is not None else None
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802
        """
        Draws the border.

        Args:
            event: The paint event.

        """
        paint_colour_frame(widget=self, colour=self._colour)

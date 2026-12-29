"""
A small icon button with no background until the mouse is over it, for title
bars, search fields and the rows of a list.
"""
from Qt import QtCore, QtGui, QtWidgets

from .layered_icon_button import LayeredIconButton
from ..supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class FlatIconButton(LayeredIconButton):
    """
    An icon which can be clicked. It is dimmed while the button is disabled.
    """

    DEFAULT_SIZE = 18
    ICON_MARGIN = 3
    CORNER_RADIUS = 3

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        icon_path: str,
        tool_tip: str = "",
        colour: QtGui.QColor = theme.TEXT_DIM,
        hover_colour: QtGui.QColor | None = None,
        parent: QtWidgets.QWidget | None = None,
    ):
        """
        Creates the button with its one icon.

        Args:
            icon_path: The file path of the icon.
            tool_tip: What the button does, shown when the mouse is over it.
            colour: The colour of the icon.
            hover_colour: The colour while the mouse is over it, or None for the
                same.
            parent: The parent widget.

        """
        super().__init__(
            colour=colour,
            parent=parent,
        )
        self._hover_colour = hover_colour
        self._icon = self.add_layered_icon(icon_path=icon_path)
        self.setToolTip(tool_tip)

    # ------------------------------------------------------------------------------------------------------------------
    def set_icon(self, icon_path: str) -> None:
        """
        Changes the icon.

        Args:
            icon_path: The file path of the new icon.

        """
        self.remove_layered_icon(icon=self._icon)
        self._icon = self.add_layered_icon(icon_path=icon_path)

    # ------------------------------------------------------------------------------------------------------------------
    def icon_colour(self, icon) -> QtGui.QColor:
        """
        Gives the colour to draw the icon in, which is dim when disabled.

        Args:
            icon: The LayeredIcon being drawn.

        Returns:
            The colour.

        """
        if not self.isEnabled():
            return theme.TEXT_DISABLED
        if self._hover_colour is not None and self.underMouse():
            return self._hover_colour
        return super().icon_colour(icon=icon)

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_background(self, painter: QtGui.QPainter) -> None:
        """
        Fills the button only while the mouse is over it.

        Args:
            painter: The painter, already active on this widget.

        """
        if not self.isEnabled() or not self.underMouse():
            return

        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(theme.LINE_STRONG if self.isDown() else theme.LINE)
        painter.drawRoundedRect(
            self._button_rect(),
            self.CORNER_RADIUS,
            self.CORNER_RADIUS,
        )

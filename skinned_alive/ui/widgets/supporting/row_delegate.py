"""
Draws the rows of a list or tree whose model gives the colour of the text.
"""
from Qt import QtCore, QtGui, QtWidgets

from . import theme


# ----------------------------------------------------------------------------------------------------------------------
class RowDelegate(QtWidgets.QStyledItemDelegate):
    """
    Keeps the text of a selected row readable, which would otherwise be in the
    colour of a row which is not.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def initStyleOption(  # noqa: N802
        self,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex,
    ) -> None:
        """
        Sets the colour of a selected row, which Qt takes from the model.

        Args:
            option: Filled in with how to draw.
            index: What is drawn.

        """
        super().initStyleOption(option, index)
        option.palette.setColor(QtGui.QPalette.HighlightedText, theme.TEXT_STRONG)

        # -- The dotted line round the cell which was clicked
        option.state &= ~QtWidgets.QStyle.State_HasFocus

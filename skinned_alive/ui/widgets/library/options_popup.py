"""
A popup with the options of something, such as a tool.
"""
from Qt import QtCore, QtGui, QtWidgets

from ..supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class OptionsPopup(QtWidgets.QFrame):
    """
    Some options below a title. It closes when the user clicks
    somewhere else or presses escape.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, title: str, options: QtWidgets.QWidget, parent: QtWidgets.QWidget):
        """
        Lays out the popup.

        Args:
            title: What the options are for.
            options: The widget with the options, which becomes part of this.
            parent: The parent widget.

        """
        super().__init__(parent, QtCore.Qt.Popup)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.setFrameShape(QtWidgets.QFrame.StyledPanel)

        # -- A window does not take the palette of its parent
        self.setPalette(theme.dark_palette())

        heading = QtWidgets.QLabel(title, self)
        heading.setContentsMargins(10, 8, 10, 0)
        palette = heading.palette()
        palette.setColor(QtGui.QPalette.WindowText, theme.TEXT_STRONG)
        heading.setPalette(palette)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(heading)
        layout.addWidget(options)

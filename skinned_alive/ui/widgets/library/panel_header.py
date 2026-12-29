"""
The title bar of a panel, which looks the same whether the panel is docked or
floating. It only says what was clicked: whoever owns the panel does the rest.
"""
from Qt import QtCore, QtGui, QtWidgets

from .flat_icon_button import FlatIconButton
from ..supporting import pixmaps, theme
from .... import resources


# ----------------------------------------------------------------------------------------------------------------------
class PanelHeader(QtWidgets.QWidget):
    """
    A collapse arrow, an icon, a title, room for a few widgets, and buttons to
    float and to close.

    Clicks anywhere else are left alone, so that a dock with this as its title
    bar can still be dragged by it.
    """

    # -- Emitted with True when the panel should show only its header
    collapse_toggled = QtCore.Signal(bool)

    float_requested = QtCore.Signal()
    close_requested = QtCore.Signal()

    # -- The width is what a panel with nothing to say about its own size gets
    HEIGHT = 24
    WIDTH = 180
    ICON_SIZE = 14

    # -- How much of the colour there is in the background, from 0.0 to 1.0
    COLOUR_AMOUNT = 0.15

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        title: str,
        icon_path: str | None = None,
        colour: QtGui.QColor = theme.ACCENT,
        parent: QtWidgets.QWidget | None = None,
    ):
        """
        Lays out the header.

        Args:
            title: The text to show.
            icon_path: The file path of an icon to show beside it, or None.
            colour: The colour of the icon, and faintly of the background.
            parent: The parent widget.

        """
        super().__init__(parent)
        self._collapsed = False
        self.setFixedHeight(self.HEIGHT)

        self._collapse_button = FlatIconButton(
            icon_path=resources.icon("chevron_down"),
            tool_tip="Collapse",
            parent=self,
        )
        self._collapse_button.clicked.connect(self._on_collapse_clicked)

        self._icon_path = icon_path
        self._icon_colour = colour
        self._background_colour = theme.mixed(
            colour=colour,
            background=theme.HEADER,
            amount=self.COLOUR_AMOUNT,
        )
        self._icon_label = QtWidgets.QLabel(self)
        self._icon_label.setVisible(bool(icon_path))

        self._title_label = QtWidgets.QLabel(title, self)
        self._title_label.setMinimumWidth(0)
        self._title_label.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored,
            QtWidgets.QSizePolicy.Preferred,
        )

        # -- Set on the label itself, as a floating window does not take the
        # -- palette of the main window
        palette = self._title_label.palette()
        palette.setColor(QtGui.QPalette.WindowText, theme.TEXT)
        self._title_label.setPalette(palette)

        self._float_button = FlatIconButton(
            icon_path=resources.icon("float"),
            tool_tip="Float or dock",
            parent=self,
        )
        self._float_button.clicked.connect(self.float_requested)
        self._close_button = FlatIconButton(
            icon_path=resources.icon("close"),
            tool_tip="Close",
            parent=self,
        )
        self._close_button.clicked.connect(self.close_requested)

        # -- The widgets of the panel go in a layout of their own, so they stay
        # -- between the title and the buttons
        self._extra_layout = QtWidgets.QHBoxLayout()
        self._extra_layout.setSpacing(2)

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(4)
        layout.addWidget(self._collapse_button)
        layout.addWidget(self._icon_label)
        layout.addWidget(self._title_label, 1)
        layout.addLayout(self._extra_layout)
        layout.addWidget(self._float_button)
        layout.addWidget(self._close_button)

    # ------------------------------------------------------------------------------------------------------------------
    def sizeHint(self) -> QtCore.QSize:  # noqa: N802
        """
        Gives the size the header would like. Qt gives a title bar this height,
        whatever height was set on it.

        Returns:
            The size.

        """
        return QtCore.QSize(self.WIDTH, self.HEIGHT)

    # ------------------------------------------------------------------------------------------------------------------
    def title(self) -> str:
        """
        Gives the text shown.

        Returns:
            The title.

        """
        return self._title_label.text()

    # ------------------------------------------------------------------------------------------------------------------
    def set_title(self, title: str) -> None:
        """
        Changes the text shown.

        Args:
            title: The new title.

        """
        self._title_label.setText(title)

    # ------------------------------------------------------------------------------------------------------------------
    def add_widget(self, widget: QtWidgets.QWidget) -> None:
        """
        Adds a widget after the title and any added before.

        Args:
            widget: The widget, which this takes ownership of.

        """
        self._extra_layout.addWidget(widget)

    # ------------------------------------------------------------------------------------------------------------------
    def set_can_float(self, can_float: bool) -> None:
        """
        Shows or hides the button which floats and docks the panel.

        Args:
            can_float: False when the panel cannot change between them.

        """
        self._float_button.setVisible(can_float)

    # ------------------------------------------------------------------------------------------------------------------
    def is_collapsed(self) -> bool:
        """
        Says whether the arrow shows the panel as collapsed.

        Returns:
            True if it is collapsed.

        """
        return self._collapsed

    # ------------------------------------------------------------------------------------------------------------------
    def set_collapsed(self, collapsed: bool) -> None:
        """
        Turns the arrow, without emitting anything.

        Args:
            collapsed: True when only the header is shown.

        """
        self._collapsed = collapsed
        self._collapse_button.set_icon(
            icon_path=resources.icon("chevron_right" if collapsed else "chevron_down"),
        )
        self._collapse_button.setToolTip("Expand" if collapsed else "Collapse")

    # ------------------------------------------------------------------------------------------------------------------
    def showEvent(self, event: QtGui.QShowEvent) -> None:  # noqa: N802
        """
        Draws the icon now that it is known which screen it is for.

        Args:
            event: The show event.

        """
        super().showEvent(event)
        if self._icon_path:
            self._icon_label.setPixmap(
                pixmaps.tinted_pixmap(
                    path=self._icon_path,
                    size=QtCore.QSize(self.ICON_SIZE, self.ICON_SIZE),
                    colour=self._icon_colour,
                    device_pixel_ratio=self.devicePixelRatioF(),
                ),
            )

    # ------------------------------------------------------------------------------------------------------------------
    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802
        """
        Fills the header, with a line below it.

        Args:
            event: The paint event.

        """
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), self._background_colour)
        painter.fillRect(
            0,
            self.height() - 1,
            self.width(),
            1,
            theme.APP,
        )
        painter.end()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_collapse_clicked(self) -> None:
        """
        Turns the arrow and asks for the panel to be collapsed or expanded.

        """
        self.set_collapsed(collapsed=not self._collapsed)
        self.collapse_toggled.emit(self._collapsed)

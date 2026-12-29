"""
A line edit for searching. It waits for a short pause in the typing before it
says that the search changed, so a long list is not filtered on every key.
"""
from Qt import QtCore, QtGui, QtWidgets

from ..supporting import pixmaps, theme
from .... import resources

# -- The line edit's look. The border is coloured while there is a search.
STYLE = """
QLineEdit {{
    background: {field};
    color: {text};
    border: 1px solid {line};
    border-radius: 3px;
    padding: 2px 2px;
    selection-background-color: {selection};
}}
"""


# ----------------------------------------------------------------------------------------------------------------------
class SearchField(QtWidgets.QLineEdit):
    """
    A flat field with a search icon, and a button to clear it which shows while
    there is text. Escape clears it too.
    """

    # -- Emitted with the text once the user pauses, and at once when it is
    # -- cleared or enter is pressed. Spaces round the text are left out.
    search_changed = QtCore.Signal(str)

    ICON_SIZE = 14

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        placeholder: str = "Search",
        delay: int = 150,
        colour: QtGui.QColor = theme.ACCENT,
        parent: QtWidgets.QWidget | None = None,
    ):
        """
        Creates the field, empty.

        Args:
            placeholder: What to show while it is empty.
            delay: How long to wait after the last key, in milliseconds.
            colour: The colour of the border while there is a search.
            parent: The parent widget.

        """
        super().__init__(parent)
        self.setPlaceholderText(placeholder)
        self._line_colour = theme.mixed(colour=colour, background=theme.FIELD, amount=0.45)

        # -- What search_changed last gave, so it never gives the same twice
        self._search = ""

        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(delay)
        self._timer.timeout.connect(self._emit_search)

        self.addAction(
            self._icon(name="search", colour=theme.TEXT_DIM),
            QtWidgets.QLineEdit.LeadingPosition,
        )
        self._clear_action = self.addAction(
            self._icon(name="close", colour=theme.TEXT),
            QtWidgets.QLineEdit.TrailingPosition,
        )
        self._clear_action.setToolTip("Clear")
        self._clear_action.setVisible(False)
        self._clear_action.triggered.connect(self.clear)

        self.textChanged.connect(self._on_text_changed)
        self.returnPressed.connect(self._emit_search)
        self._update_style()

    # ------------------------------------------------------------------------------------------------------------------
    def search(self) -> str:
        """
        Gives what is being searched for, which is what search_changed last
        gave.

        Returns:
            The text, which is empty for no search.

        """
        return self._search

    # ------------------------------------------------------------------------------------------------------------------
    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:  # noqa: N802
        """
        Clears the field on escape. With nothing to clear, escape is left for
        whatever is around the field.

        Args:
            event: The key event.

        """
        if event.key() == QtCore.Qt.Key_Escape and self.text():
            self.clear()
            event.accept()
            return
        super().keyPressEvent(event)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_text_changed(self, text: str) -> None:
        """
        Waits for the typing to pause, or goes straight ahead when the field
        has been emptied.

        Args:
            text: The text in the field.

        """
        self._clear_action.setVisible(bool(text))
        self._update_style()

        if text:
            self._timer.start()
        else:
            self._emit_search()

    # ------------------------------------------------------------------------------------------------------------------
    def _emit_search(self) -> None:
        """
        Emits search_changed if the search is not the same as before.

        """
        self._timer.stop()
        search = self.text().strip()
        if search != self._search:
            self._search = search
            self.search_changed.emit(search)

    # ------------------------------------------------------------------------------------------------------------------
    def _update_style(self) -> None:
        """
        Sets the colours, which depend on whether there is any text.

        """
        self.setStyleSheet(
            STYLE.format(
                field=theme.FIELD.name(),
                text=theme.TEXT.name(),
                line=(self._line_colour if self.text() else theme.LINE).name(),
                selection=theme.SELECTION.name(),
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _icon(self, name: str, colour: QtGui.QColor) -> QtGui.QIcon:
        """
        Loads one of the icons inside the field.

        Args:
            name: The name of the icon.
            colour: The colour to draw it in.

        Returns:
            The icon.

        """
        return QtGui.QIcon(
            pixmaps.tinted_pixmap(
                path=resources.icon(name),
                size=QtCore.QSize(self.ICON_SIZE, self.ICON_SIZE),
                colour=colour,
                device_pixel_ratio=self.devicePixelRatioF(),
            ),
        )

"""
Pages with a column of names down the left to choose between them, which read
upwards.
"""
import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

from Qt import QtCore, QtGui, QtWidgets

from ..supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class VerticalTab(NamedTuple):
    """
    One tab, and how to make its page.
    """

    # -- What the tab is asked for by
    key: str

    # -- The text on the tab
    label: str

    # -- Makes the widget for the page, or gives None if there is nothing to show
    create: Callable[[], QtWidgets.QWidget | None]


# ----------------------------------------------------------------------------------------------------------------------
class VerticalTabButton(QtWidgets.QAbstractButton):
    """
    The name of a tab, turned to read upwards. It is cut short when there is not
    the height for all of it.
    """

    # -- Round the text, along it and across it
    PADDING_ALONG = 8
    PADDING_ACROSS = 4
    MINIMUM_HEIGHT = 24
    CORNER_RADIUS = 3

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, label: str, colour: QtGui.QColor, parent: QtWidgets.QWidget | None = None):
        """
        Creates the button, which is not that of the page which is shown.

        Args:
            label: The text.
            colour: The colour of the text while its page is shown.
            parent: The parent widget.

        """
        super().__init__(parent)
        self._colour = colour
        self.setText(label)
        self.setToolTip(label)
        self.setCheckable(True)
        self.setFocusPolicy(QtCore.Qt.NoFocus)

        # -- As tall as its text, or less when there is no room
        self.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Maximum)

    # ------------------------------------------------------------------------------------------------------------------
    def nextCheckState(self) -> None:
        """
        Leaves it as it is when clicked, as the tab widget says which is shown.

        """

    # ------------------------------------------------------------------------------------------------------------------
    def sizeHint(self) -> QtCore.QSize:
        """
        Gives the size which shows all of the text.

        Returns:
            The size.

        """
        # -- Rounded up, as text has parts of a pixel when the screen is scaled
        metrics = QtGui.QFontMetricsF(self.font())
        return QtCore.QSize(
            math.ceil(metrics.height()) + self.PADDING_ACROSS * 2,
            math.ceil(metrics.horizontalAdvance(self.text())) + self.PADDING_ALONG * 2,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def minimumSizeHint(self) -> QtCore.QSize:
        """
        Gives the least it can be, which cuts the text short.

        Returns:
            The size.

        """
        size = self.sizeHint()
        return QtCore.QSize(size.width(), min(size.height(), self.MINIMUM_HEIGHT))

    # ------------------------------------------------------------------------------------------------------------------
    def shown_text(self) -> str:
        """
        Gives the text there is room for.

        Returns:
            All of the text, or the start of it when the button is too short.

        """
        if self.height() >= self.sizeHint().height():
            return self.text()
        return QtGui.QFontMetricsF(self.font()).elidedText(
            self.text(),
            QtCore.Qt.ElideRight,
            max(self.height() - self.PADDING_ALONG * 2, 0),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def enterEvent(self, event: QtCore.QEvent) -> None:
        """
        Draws it again, as it is lighter with the mouse over it.

        Args:
            event: The Qt event.

        """
        super().enterEvent(event)
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def leaveEvent(self, event: QtCore.QEvent) -> None:
        """
        Draws it again once the mouse has left.

        Args:
            event: The Qt event.

        """
        super().leaveEvent(event)
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """
        Draws the text over a background, which it only has while its page is
        shown or the mouse is over it.

        Args:
            event: The Qt event.

        """
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        if self.isChecked() or self.underMouse():
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(theme.SECTION if self.isChecked() else theme.ROW)
            painter.drawRoundedRect(self.rect(), self.CORNER_RADIUS, self.CORNER_RADIUS)

        # -- Turned about the bottom left corner, so along the text is up
        painter.translate(0, self.height())
        painter.rotate(-90)
        painter.setPen(self._colour if self.isChecked() else theme.TEXT_DIM)
        painter.drawText(
            QtCore.QRect(0, 0, self.height(), self.width()),
            QtCore.Qt.AlignCenter,
            self.shown_text(),
        )


# ----------------------------------------------------------------------------------------------------------------------
class VerticalTabWidget(QtWidgets.QWidget):
    """
    Shows one page at a time. A page is only made when it is first shown, and
    scrolls when it is taller than there is room for.
    """

    # -- Emitted with the key of a tab the user clicked
    tab_clicked = QtCore.Signal(str)

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, colour: QtGui.QColor = theme.ACCENT, parent: QtWidgets.QWidget | None = None):
        """
        Creates the widget with no tabs.

        Args:
            colour: The colour of the name of the page which is shown.
            parent: The parent widget.

        """
        super().__init__(parent)
        self._colour = colour
        self._current: str | None = None
        self._tabs: dict[str, VerticalTab] = {}
        self._buttons: dict[str, VerticalTabButton] = {}

        # -- Only those which have been shown
        self._pages: dict[str, QtWidgets.QWidget] = {}

        self._tab_layout = QtWidgets.QVBoxLayout()
        self._tab_layout.setContentsMargins(4, 4, 4, 4)
        self._tab_layout.setSpacing(2)
        self._tab_layout.addStretch(1)
        self._stack = QtWidgets.QStackedWidget(self)

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(self._tab_layout)
        layout.addWidget(self._stack, 1)

    # ------------------------------------------------------------------------------------------------------------------
    def keys(self) -> list[str]:
        """
        Gives the tabs there are.

        Returns:
            Their keys, from the top.

        """
        return list(self._tabs)

    # ------------------------------------------------------------------------------------------------------------------
    def current(self) -> str | None:
        """
        Gives the tab whose page is shown.

        Returns:
            Its key, or None if there are no tabs.

        """
        return self._current

    # ------------------------------------------------------------------------------------------------------------------
    def set_tabs(self, tabs: Sequence[VerticalTab], current: str | None = None) -> None:
        """
        Replaces every tab and deletes the pages of those there were.

        Args:
            tabs: The tabs, from the top.
            current: The key of the one to show. The first is shown when there is
                none with this key.

        """
        for button in self._buttons.values():
            self._tab_layout.removeWidget(button)
            button.hide()
            button.deleteLater()
        for page in self._pages.values():
            self._stack.removeWidget(page)
            page.hide()
            page.deleteLater()

        self._current = None
        self._pages = {}
        self._buttons = {}
        self._tabs = {
            tab.key: tab
            for tab in tabs
        }
        for position, tab in enumerate(self._tabs.values()):
            button = VerticalTabButton(
                label=tab.label,
                colour=self._colour,
                parent=self,
            )

            # -- Not a partial or lambda, which would keep this widget alive until its
            # -- buttons are deleted, and then delete it from within the last of them
            button.clicked.connect(self._on_clicked)
            self._tab_layout.insertWidget(position, button)
            self._buttons[tab.key] = button

        if self._tabs:
            self.set_current(key=current if current in self._tabs else next(iter(self._tabs)))

    # ------------------------------------------------------------------------------------------------------------------
    def set_current(self, key: str) -> None:
        """
        Shows the page of a tab, which is made now if it has not been shown.

        Args:
            key: The key of the tab, which must be one there is.

        """
        if key not in self._pages:
            page = self._create_page(tab=self._tabs[key])
            self._pages[key] = page
            self._stack.addWidget(page)

        self._current = key
        self._stack.setCurrentWidget(self._pages[key])
        for button_key, button in self._buttons.items():
            button.setChecked(button_key == key)

    # ------------------------------------------------------------------------------------------------------------------
    def _create_page(self, tab: VerticalTab) -> QtWidgets.QScrollArea:
        """
        Makes the page of a tab.

        Args:
            tab: The tab.

        Returns:
            The widget the tab gives, in an area which scrolls.

        """
        widget = tab.create()
        if widget is None:
            widget = QtWidgets.QLabel("Nothing to show")
            widget.setContentsMargins(8, 8, 8, 8)
            widget.setStyleSheet(f"color: {theme.TEXT_DIM.name()};")

        body = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(widget)

        # -- One which does not want all the height goes at the top
        if not widget.sizePolicy().expandingDirections() & QtCore.Qt.Vertical:
            layout.addStretch(1)

        area = QtWidgets.QScrollArea(self)
        area.setWidgetResizable(True)
        area.setFrameShape(QtWidgets.QFrame.NoFrame)
        area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        area.verticalScrollBar().setStyleSheet(theme.SCROLL_BAR_STYLE)
        area.setWidget(body)
        return area

    # ------------------------------------------------------------------------------------------------------------------
    def _on_clicked(self) -> None:
        """
        Shows the page of the tab whose button was clicked.

        """
        button = self.sender()
        for key, other in self._buttons.items():
            if other is button:
                self.set_current(key=key)
                self.tab_clicked.emit(key)
                return

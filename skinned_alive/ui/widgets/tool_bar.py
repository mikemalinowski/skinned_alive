"""
The column of tools down the right of the viewport. It shows the widget which
each tool of the active domain gives from Tool.ui, and knows nothing about what
is in it.
"""
import logging

from Qt import QtCore, QtGui, QtWidgets

from ... import application
from ...extensions.domains.base import domain_factory
from .supporting import theme

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------------------------------------------------
class ToolBar(QtWidgets.QWidget):
    """
    The widgets of the tools in a domain, one below the other with a black line
    between each. It is as wide as they need, and scrolls when they are taller than
    it is.
    """

    # -- As wide as a column of icon buttons, so that it is the same when empty
    MINIMUM_WIDTH = 44

    # -- The space for the scroll bar, which is only there while it is needed
    SCROLL_BAR_WIDTH = 6

    # -- How thick the line between two tools is
    SEPARATOR_HEIGHT = 1

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, app: application.App, parent: QtWidgets.QWidget | None = None):
        """
        Creates the column, which is empty until it is given a domain.

        Args:
            app: The App whose tools to show.
            parent: The parent widget.

        """
        super().__init__(parent)
        self._app = app
        self._tool_widgets: dict[str, QtWidgets.QWidget] = {}
        self._separators: list[QtWidgets.QWidget] = []
        self.setMinimumWidth(self.MINIMUM_WIDTH)
        self.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Preferred)

        # -- The background of the window shows through
        self._content = QtWidgets.QWidget()
        self._content.setObjectName("tools")
        self._scroll_area = QtWidgets.QScrollArea()
        self._scroll_area.setWidget(self._content)
        self._scroll_area.setWidgetResizable(True)
        self._scroll_area.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._scroll_area.setFocusPolicy(QtCore.Qt.NoFocus)
        self._scroll_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self._scroll_area.verticalScrollBar().setStyleSheet(theme.SCROLL_BAR_STYLE)
        self._scroll_area.viewport().setAutoFillBackground(False)
        self._content.setAutoFillBackground(False)

        outer_layout = QtWidgets.QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.addWidget(self._scroll_area)

        self._layout = QtWidgets.QVBoxLayout(self._content)
        self._layout.setContentsMargins(4, 4, 4, 4)
        self._layout.setSpacing(6)
        self._layout.addStretch(1)

        # -- The width follows the tools, which can change after they are made
        self._content.installEventFilter(self)

    # ------------------------------------------------------------------------------------------------------------------
    def sizeHint(self) -> QtCore.QSize:  # noqa: N802
        """
        Asks for the width of the widest tool, and of the scroll bar if there is
        one.

        Returns:
            The size.

        """
        content = self._layout.sizeHint()
        width = max(content.width(), self.MINIMUM_WIDTH)
        if content.height() > self.height() and self._tool_widgets:
            width += self.SCROLL_BAR_WIDTH
        return QtCore.QSize(width, content.height())

    # ------------------------------------------------------------------------------------------------------------------
    def minimumSizeHint(self) -> QtCore.QSize:  # noqa: N802
        """
        Lets it be as short as anything else in the window, as it can scroll.

        Returns:
            The size.

        """
        return QtCore.QSize(self.sizeHint().width(), 0)

    # ------------------------------------------------------------------------------------------------------------------
    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # noqa: N802
        """
        Makes room for the scroll bar when the tools no longer fit.

        Args:
            event: The resize event.

        """
        super().resizeEvent(event)
        self.updateGeometry()

    # ------------------------------------------------------------------------------------------------------------------
    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:  # noqa: N802
        """
        Asks for a new width when a tool changes its size.

        Args:
            watched: What holds the tools.
            event: What happened to it.

        Returns:
            False, as it still gets the event.

        """
        if event.type() == QtCore.QEvent.LayoutRequest:
            self.updateGeometry()
        return False

    # ------------------------------------------------------------------------------------------------------------------
    def tool_widgets(self) -> dict[str, QtWidgets.QWidget]:
        """
        Gives what is shown.

        Returns:
            {tool identifier: its widget}, from the top.

        """
        return dict(self._tool_widgets)

    # ------------------------------------------------------------------------------------------------------------------
    def set_domain(self, identifier: str | None) -> None:
        """
        Shows the tools of a domain. Whatever is running goes on, so selecting
        can be used along with the tools of another domain.

        Args:
            identifier: The identifier of the domain, or None for no tools.

        """
        for widget in [*self._tool_widgets.values(), *self._separators]:
            self._layout.removeWidget(widget)
            widget.hide()
            widget.deleteLater()
        self._tool_widgets = {}
        self._separators = []

        domain = next(
            (
                domain
                for domain in domain_factory().domains()
                if domain.identifier == identifier
            ),
            None,
        )

        # -- The colour for the help of everything in here, see ui/rich_tool_tips.py
        self.setProperty(
            "skinned_alive_colour",
            theme.domain_colour([identifier]) if identifier else None,
        )

        # -- Those which are mainly for this domain are first
        tools = sorted(
            (
                tool
                for tool in self._app.tools()
                if identifier in tool.expose_to_domains
            ),
            key=lambda tool: (tool.expose_to_domains[0] != identifier, tool.order, tool.identifier),
        )
        for tool in tools:
            # -- One broken tool must not take the others with it
            try:
                widget = tool.ui(domain=domain)
            except Exception:
                log.exception("The tool '%s' failed to make its widget", tool.identifier)
                continue

            if widget is None:
                continue
            if self._tool_widgets:
                self._add_separator()

            # -- The last thing in the layout is the stretch
            self._layout.insertWidget(
                self._layout.count() - 1,
                widget,
                0,
                QtCore.Qt.AlignLeft,
            )

            # -- Otherwise Qt shows it a little later, and its size is not known until then
            widget.show()
            self._tool_widgets[tool.identifier] = widget

        self.updateGeometry()

    # ------------------------------------------------------------------------------------------------------------------
    def _add_separator(self) -> None:
        """
        Adds a black line below the tools which are there so far.

        """
        separator = QtWidgets.QFrame()
        separator.setFixedHeight(self.SEPARATOR_HEIGHT)
        separator.setStyleSheet("background: #000000; border: none;")
        self._layout.insertWidget(self._layout.count() - 1, separator)
        separator.show()
        self._separators.append(separator)

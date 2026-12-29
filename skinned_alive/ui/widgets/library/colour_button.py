"""
A flat icon button in a colour of its own, such as that of a domain.
"""
import math
from collections.abc import Callable, Iterable
from typing import Any

from Qt import QtCore, QtGui, QtWidgets

from .context_menu import ContextMenu
from .options_popup import OptionsPopup
from ..supporting import pixmaps, theme

# -- A black border, which takes the colour of the button while it is checked
STYLE = """
QToolButton {{
    color: {colour};
    background: {body};
    border: 1px solid {border};
    border-radius: 4px;
    padding: {padding}px;
}}
QToolButton:hover {{
    background: {hover};
}}
QToolButton:checked {{
    background: {active};
    border-color: {line};
}}
"""


# ----------------------------------------------------------------------------------------------------------------------
class ColourButton(QtWidgets.QToolButton):
    """
    A button which is tinted in its colour while it is checked. A small mark in
    its bottom right corner says that a right-click shows options, and one in the
    top right that it shows a menu. A switch, which is a setting rather than
    something to do, has one in the bottom left.

    For a tool which runs until it is stopped, follow keeps it checked while the
    tool runs:

        button = ColourButton(label="Paint", colour=red, create_options=self.options_ui)
        button.clicked.connect(self.toggle_painting)
        button.follow(is_active=self.is_painting, changed=self.painting_changed)
    """

    # -- The size of the icon, without its shadow
    ICON_SIZE = QtCore.QSize(16, 16)

    # -- The gap between the icon, without its shadow, and the border
    PADDING = 4

    # -- The length of the sides of the mark
    MARK_SIZE = 4

    # -- How long a pulsing overlay takes to fade in and out again, in seconds, how
    # -- faint it gets, and the milliseconds between the pictures of it
    PULSE_SECONDS = 2.0
    PULSE_FAINTEST = 0.1
    PULSE_INTERVAL = 40

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        label: str,
        colour: QtGui.QColor,
        icon_path: str | None = None,
        tool_tip: str = "",
        key: str | None = None,
        create_options: Callable[[], QtWidgets.QWidget] | None = None,
        create_menu: Callable[[], ContextMenu] | None = None,
        is_switch: bool = False,
        parent: QtWidgets.QWidget | None = None,
    ):
        """
        Creates the button.

        Args:
            label: What the button is called, which its tool tip starts with.
            colour: The colour of the icon.
            icon_path: The file path of the icon. Without one, the first letters
                of the label are shown.
            tool_tip: More about it, below the label.
            key: The key which does the same, such as "ctrl+z", to show in the
                tool tip. For one the user can change use follow_shortcut.
            create_options: Called on each right-click for a new widget to show
                in a popup, or None when there are no options.
            create_menu: Called on each right-click for a new menu to show, or
                None when there is no menu. Use this or create_options.
            is_switch: Whether it turns a setting on and off. See
                library.switch_setting.
            parent: The parent widget.

        """
        super().__init__(parent)
        if create_options is not None and create_menu is not None:
            raise ValueError(f"The button '{label}' can have options or a menu, not both")

        self._colour = colour
        self._label = label
        self._create_options = create_options
        self._create_menu = create_menu
        self._is_switch = is_switch

        # -- Says whether what it follows is running, if it follows something
        self._is_active: Callable[[], bool] | None = None

        # -- What is drawn over the icon, as (pixmap, whether it pulses), and what
        # -- draws it again while any of it pulses
        self._overlays: list[tuple[QtGui.QPixmap, bool]] = []
        self._pulse_clock = QtCore.QElapsedTimer()
        self._pulse_timer = QtCore.QTimer(self)
        self._pulse_timer.setInterval(self.PULSE_INTERVAL)
        self._pulse_timer.timeout.connect(self.update)

        self.setAccessibleName(label)
        hint = ""
        if create_options is not None:
            hint = "Right-click for options"
        elif create_menu is not None:
            hint = "Right-click for a menu"
        self._key = key
        self._tool_tip = tool_tip
        self._hint = hint
        self._update_tool_tip()

        # -- For the help, see ui/rich_tool_tips.py
        self.setProperty("skinned_alive_hint", hint)
        self.setProperty("skinned_alive_icon", icon_path)

        # -- The keys stay with the viewport after a click
        self.setFocusPolicy(QtCore.Qt.NoFocus)
        padding = self.PADDING
        if icon_path:
            # -- The shadow takes its space from the padding, so that the button
            # -- stays the same size
            margin = pixmaps.DROP_SHADOW_MARGIN
            padding -= margin
            self.setIconSize(self.ICON_SIZE + QtCore.QSize(margin, margin) * 2)
            self.setIcon(
                QtGui.QIcon(
                    pixmaps.drop_shadowed_pixmap(
                        pixmap=pixmaps.tinted_pixmap(
                            path=icon_path,
                            size=self.ICON_SIZE,
                            colour=colour,
                            device_pixel_ratio=self.devicePixelRatioF(),
                        ),
                    ),
                ),
            )
        else:
            self.setIconSize(self.ICON_SIZE)
            self.setText(label[:2])

        self.setStyleSheet(
            STYLE.format(
                padding=padding,
                colour=colour.name(),
                body=theme.BUTTON.name(),
                border=theme.BUTTON_BORDER.name(),
                hover=theme.BUTTON_HOVER.name(),
                active=theme.mixed(colour=colour, background=theme.ROW, amount=0.25).name(),
                line=theme.mixed(colour=colour, background=theme.ROW, amount=0.5).name(),
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def follow(self, is_active: Callable[[], bool], changed: Any) -> None:
        """
        Keeps the button checked while something runs, however it was started. A
        click then no longer checks it by itself, so it stays up when nothing
        started. It lets go of the signal once the button is destroyed.

        Args:
            is_active: Says whether it is running.
            changed: The signal which is emitted whenever that changes.

        """
        self._is_active = is_active
        self.setCheckable(True)
        self._update_checked()

        # -- Qt drops connections to a widget's own methods before it emits
        # -- destroyed, so this is a function which holds what it needs
        on_changed = self._update_checked
        changed.connect(on_changed)
        self.destroyed.connect(lambda *args: changed.disconnect(on_changed))

    # ------------------------------------------------------------------------------------------------------------------
    def follow_shortcut(self, shortcuts: Any, identifier: str) -> None:
        """
        Keeps the key in the tool tip the one which does the same, as the user can
        change it, and shows it in the rich tool tip. It lets go of the signal once the
        button is destroyed.

        Args:
            shortcuts: The shortcuts of the App.
            identifier: The shortcut which does the same as the button.

        """
        def on_changed() -> None:
            """
            Shows the key there is now.

            """
            self._key = shortcuts.key(identifier=identifier)
            self._update_tool_tip()

        on_changed()
        self.setProperty("skinned_alive_shortcuts", [identifier])
        changed = shortcuts.changed
        changed.connect(on_changed)
        self.destroyed.connect(lambda *args: changed.disconnect(on_changed))

    # ------------------------------------------------------------------------------------------------------------------
    def set_tool_tip(self, tool_tip: str) -> None:
        """
        Changes what the tool tip says below the label.

        Args:
            tool_tip: The text.

        """
        self._tool_tip = tool_tip
        self._update_tool_tip()

    # ------------------------------------------------------------------------------------------------------------------
    def _update_tool_tip(self) -> None:
        """
        Writes the label with its key, more about it, and what a right-click does.

        """
        name = f"{self._label} ({self._key.title()})" if self._key else self._label
        self.setToolTip("\n".join(filter(None, [name, self._tool_tip, self._hint])))

    # ------------------------------------------------------------------------------------------------------------------
    def set_overlays(self, overlays: Iterable[Any]) -> None:
        """
        Draws images over the icon, in place of any there were.

        Args:
            overlays: The overlays with the lowest first, each with an icon, a colour
                and a pulse, such as an IconOverlay of a domain.

        """
        self._overlays = [
            (
                pixmaps.tinted_pixmap(
                    path=overlay.icon,
                    size=self.ICON_SIZE,
                    colour=QtGui.QColor(overlay.colour),
                    device_pixel_ratio=self.devicePixelRatioF(),
                ),
                overlay.pulse,
            )
            for overlay in overlays
        ]

        # -- Only while there is something to fade
        if not self.is_pulsing():
            self._pulse_timer.stop()
        elif not self._pulse_timer.isActive():
            self._pulse_clock.start()
            self._pulse_timer.start()
        self.update()

    # ------------------------------------------------------------------------------------------------------------------
    def is_pulsing(self) -> bool:
        """
        Says whether any overlay fades in and out.

        Returns:
            True if one does.

        """
        return any(
            pulse
            for _, pulse in self._overlays
        )

    # ------------------------------------------------------------------------------------------------------------------
    def show_options(self) -> None:
        """
        Shows the options to the left of the button, until the user clicks
        somewhere else.

        """
        # -- Not inside the button, whose style sheet would change the options
        popup = OptionsPopup(
            title=self._label,
            options=self._create_options(),
            parent=self.parentWidget(),
        )
        popup.adjustSize()
        popup.move(self.mapToGlobal(QtCore.QPoint(-popup.width() - 8, 0)))
        popup.show()

    # ------------------------------------------------------------------------------------------------------------------
    def nextCheckState(self) -> None:  # noqa: N802
        """
        Checks or unchecks the button on a click, unless it follows something.

        """
        if self._is_active is None:
            super().nextCheckState()

    # ------------------------------------------------------------------------------------------------------------------
    def _update_checked(self, *args: Any) -> None:
        """
        Shows whether what it follows is running.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self.setChecked(bool(self._is_active()))

    # ------------------------------------------------------------------------------------------------------------------
    def contextMenuEvent(self, event: QtGui.QContextMenuEvent) -> None:  # noqa: N802
        """
        Asks for the options or the menu, if there are any.

        Args:
            event: The event of the right-click.

        """
        if self._create_options is not None:
            self.show_options()
        elif self._create_menu is not None:
            self._create_menu().show_for(
                widget=self,
                position=event.globalPos() if event is not None else None,
            )

    # ------------------------------------------------------------------------------------------------------------------
    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802
        """
        Draws the button, what is over its icon, and the mark in one of its corners.

        Args:
            event: The paint event.

        """
        super().paintEvent(event)
        self._paint_overlays()
        left, top = 3, 3
        right, bottom = self.width() - 3, self.height() - 3
        size = self.MARK_SIZE
        if self._is_switch:
            corners = ((left, bottom), (left + size, bottom), (left, bottom - size))
        elif self._create_menu is not None:
            corners = ((right, top), (right - size, top), (right, top + size))
        elif self._create_options is not None:
            corners = ((right, bottom), (right - size, bottom), (right, bottom - size))
        else:
            return

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        painter.setPen(QtCore.Qt.NoPen)
        is_lit = self._is_switch and self.isChecked()
        painter.setBrush(theme.mixed(colour=self._colour, background=theme.PANEL, amount=1.0 if is_lit else 0.6))
        painter.drawPolygon(
            QtGui.QPolygonF(
                [
                    QtCore.QPointF(*corner)
                    for corner in corners
                ],
            ),
        )
        painter.end()

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_overlays(self) -> None:
        """
        Draws the overlays in the middle of the button, which is where the icon is.

        """
        if not self._overlays:
            return

        # -- It starts at its strongest, so that it shows at once
        turn = self._pulse_clock.elapsed() / 1000.0 / self.PULSE_SECONDS if self.is_pulsing() else 0.0
        strength = 0.5 + 0.5 * math.cos(turn * 2.0 * math.pi)
        corner = QtCore.QPoint(
            (self.width() - self.ICON_SIZE.width()) // 2,
            (self.height() - self.ICON_SIZE.height()) // 2,
        )

        painter = QtGui.QPainter(self)
        for pixmap, pulse in self._overlays:
            painter.setOpacity(self.PULSE_FAINTEST + (1.0 - self.PULSE_FAINTEST) * strength if pulse else 1.0)
            painter.drawPixmap(corner, pixmap)
        painter.end()

"""
A button which switches something in the viewport on and off, and sets how
opaque it is.
"""
from collections.abc import Callable
from typing import Any

from Qt import QtCore, QtGui, QtWidgets

from .drag_button import DragButton
from .layered_icon_button import LayeredIconButton
from ..supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class OpacityButton(DragButton):
    """
    Click to switch it on or off, and drag for the opacity, which it fills up to.
    Dragging one which is off switches it on. The icon is grey while it is off.

        button = OpacityButton(label="Edges", icon_path=path, colour=blue)
        button.switched.connect(set_edges_shown)
        button.value_changed.connect(set_edges_opacity)
        button.follow(changed=settings.changed, get_state=edges_state)
    """

    # -- Emitted with True or False when the user switches it
    switched = QtCore.Signal(bool)

    SIZE = QtCore.QSize(38, 26)

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        label: str,
        icon_path: str,
        colour: QtGui.QColor,
        parent: QtWidgets.QWidget | None = None,
    ):
        """
        Creates the button, switched on and in full.

        Args:
            label: What it is for, which the tool tip starts with.
            icon_path: The file path of the icon.
            colour: The colour of the icon and of the fill.
            parent: The parent widget.

        """
        super().__init__(
            value=1.0,
            colour=colour,
            parent=parent,
        )
        self._label = label
        self._on = True

        self.add_layered_icon(icon_path)
        self.set_flat(True)
        self.setFixedSize(self.SIZE)
        self.setFocusPolicy(QtCore.Qt.NoFocus)
        self.setAccessibleName(label)
        self._update_tool_tip()

        self.drag_started.connect(self._on_drag_started)
        self.value_changed.connect(self._update_tool_tip)

    # ------------------------------------------------------------------------------------------------------------------
    def is_on(self) -> bool:
        """
        Says whether it is switched on.

        Returns:
            True if it is.

        """
        return self._on

    # ------------------------------------------------------------------------------------------------------------------
    def set_on(self, on: bool) -> None:
        """
        Switches it on or off, emitting switched if that is a change.

        Args:
            on: True to switch it on.

        """
        if on == self._on:
            return

        self._on = on
        self._update_tool_tip()
        self.update()
        self.switched.emit(on)

    # ------------------------------------------------------------------------------------------------------------------
    def follow(self, changed: Any, get_state: Callable[[], tuple[bool, float]]) -> None:
        """
        Keeps the button as things are, however they were changed. This emits
        nothing, so the signals are then only for the user. It lets go of the
        signal once the button is destroyed.

        Args:
            changed: The signal which is emitted when the state may have changed.
            get_state: Gives whether it is on, and the opacity.

        """
        def on_changed(*args: Any) -> None:
            """
            Shows the state.

            Args:
                *args: Whatever the signal passes, which is not used.

            """
            on, opacity = get_state()
            with QtCore.QSignalBlocker(self):
                self.set_on(bool(on))
                self.set_value(opacity)
            self._update_tool_tip()

        on_changed()
        changed.connect(on_changed)
        self.destroyed.connect(lambda *args: changed.disconnect(on_changed))

    # ------------------------------------------------------------------------------------------------------------------
    def click_event(self) -> None:
        """
        Switches it on or off.

        """
        self.set_on(not self._on)
        super().click_event()

    # ------------------------------------------------------------------------------------------------------------------
    def icon_colour(self, icon: Any) -> QtGui.QColor:
        """
        Greys out the icon while it is off.

        Args:
            icon: The LayeredIcon being drawn.

        Returns:
            The colour to draw it in.

        """
        return super().icon_colour(icon) if self._on else theme.TEXT_DISABLED

    # ------------------------------------------------------------------------------------------------------------------
    def _on_drag_started(self, value: float) -> None:
        """
        Switches it on, as there is no opacity to see while it is off.

        Args:
            value: The opacity when the drag began, which is not used.

        """
        self.set_on(True)

    # ------------------------------------------------------------------------------------------------------------------
    def _update_tool_tip(self, *args: Any) -> None:
        """
        Says what it is for, and how it is now.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        state = f"{round(self.value() * 100)}%" if self._on else "off"
        self.setToolTip(f"{self._label}: {state}\nClick to show or hide, drag for the opacity")

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_background(self, painter: QtGui.QPainter) -> None:
        """
        Fills the button up to the opacity, but not while it is off.

        Args:
            painter: The painter, already active on this widget.

        """
        if self._on:
            super()._paint_background(painter)
        else:
            LayeredIconButton._paint_background(self, painter)

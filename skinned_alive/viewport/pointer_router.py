"""
Decides who gets the mouse in a viewport: the tool which is running, or what is
always there below it, which is how the select tool goes on working while another
tool runs.

A press goes to the tool if it is of a button the tool asked for, and the tool does
not turn it down. Any other press goes to what is below. Whoever took a press also
gets the release, and until then the other one gets no presses.
"""
from collections.abc import Callable, Iterable
from typing import Any

EVENT_TYPES = ("pointer_down", "pointer_move", "pointer_up")


# ----------------------------------------------------------------------------------------------------------------------
class PointerRouter:
    """
    Passes the pointer events of one viewport to a tool, and to what is below it.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self) -> None:
        """
        Starts with nobody to pass anything to.

        """
        self._tool: dict[str, Callable] = {}
        self._tool_buttons: frozenset[int] | None = None
        self._underlying: dict[str, Callable] = {}

        # -- {button: the handlers of whoever took the press}, for the buttons
        # -- which are down
        self._held: dict[int, dict[str, Callable]] = {}

    # ------------------------------------------------------------------------------------------------------------------
    def set_tool(self, handlers: dict[str, Callable], buttons: Iterable[int] | None) -> None:
        """
        Changes the tool. A button which the last one had taken is forgotten, so its
        release goes nowhere.

        Args:
            handlers: Event type to callable, or empty for no tool.
            buttons: The pygfx numbers of the buttons it wants, or None for all.

        """
        self._held = {
            button: owner
            for button, owner in self._held.items()
            if owner is self._underlying
        }
        self._tool = handlers
        self._tool_buttons = None if buttons is None else frozenset(buttons)

    # ------------------------------------------------------------------------------------------------------------------
    def set_underlying(self, handlers: dict[str, Callable]) -> None:
        """
        Changes what is below the tools.

        Args:
            handlers: Event type to callable. "pointer_cancel" is called with nothing
                when a press it took will never be released, and "double_click" with
                the button when a press it took is the second of a double click.

        """
        self.cancel_underlying()
        self._underlying = handlers

    # ------------------------------------------------------------------------------------------------------------------
    def underlying_has_mouse(self) -> bool:
        """
        Says whether what is below the tools has taken a press.

        Returns:
            True until it is released.

        """
        return any(
            owner is self._underlying
            for owner in self._held.values()
        )

    # ------------------------------------------------------------------------------------------------------------------
    def cancel_underlying(self) -> None:
        """
        Takes the mouse from what is below the tools, if it has it.

        """
        if not self.underlying_has_mouse():
            return

        self._held = {
            button: owner
            for button, owner in self._held.items()
            if owner is not self._underlying
        }
        cancel = self._underlying.get("pointer_cancel")
        if cancel is not None:
            cancel()

    # ------------------------------------------------------------------------------------------------------------------
    def on_event(self, event: Any) -> None:
        """
        Passes on a pointer event.

        Args:
            event: The pygfx pointer event.

        """
        if event.type == "pointer_down":
            self._on_down(event=event)
        elif event.type == "pointer_up":
            owner = self._held.pop(event.button, None)
            if owner is not None and "pointer_up" in owner:
                owner["pointer_up"](event)
        else:
            # -- The tool sees every move, so that its cursor follows the pointer
            underlying = self._underlying if self.underlying_has_mouse() else {}
            for handlers in (self._tool, underlying):
                if "pointer_move" in handlers:
                    handlers["pointer_move"](event)

    # ------------------------------------------------------------------------------------------------------------------
    def on_double_click(self, event: dict) -> None:
        """
        Tells whoever took a press that it is the second of a double click. The canvas
        says so straight after the press, and before the release.

        Args:
            event: The event of the canvas. It is not the one pygfx makes, which is only
                given when both clicks land on the same thing drawn, and the first click
                can change what is there.

        """
        owner = self._held.get(event["button"])
        if owner is not None and "double_click" in owner:
            owner["double_click"](event["button"])

    # -- Private
    # ------------------------------------------------------------------------------------------------------------------
    def _on_down(self, event: Any) -> None:
        """
        Gives a press to whoever is to have it.

        Args:
            event: The pygfx pointer event.

        """
        # -- A release is never heard when another window took the mouse
        if event.buttons:
            lost = {
                button
                for button in self._held
                if button not in event.buttons or button == event.button
            }
            for button in lost:
                if self._held.get(button) is self._underlying:
                    self.cancel_underlying()
            for button in lost:
                self._held.pop(button, None)

        holder = next(iter(self._held.values()), None)
        wants = self._tool_buttons is None or event.button in self._tool_buttons
        if self._tool and wants and (holder is None or holder is self._tool):
            # -- Taken before it is asked, as it may end itself
            handlers = self._tool
            self._held[event.button] = handlers
            handler = handlers.get("pointer_down")
            if handler is None or handler(event) is not False:
                if handlers is not self._tool:
                    self._held.pop(event.button, None)
                return
            self._held.pop(event.button, None)

        if (holder is None or holder is self._underlying) and "pointer_down" in self._underlying:
            if self._underlying["pointer_down"](event):
                self._held[event.button] = self._underlying

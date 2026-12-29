"""
Shows what tools say to the user, on a line at the bottom of the viewport which
fades away. Only the last message is shown. They are all in the log.
"""
import time
from typing import Any

import skinned_alive
from skinned_alive.viewport import hud_shapes

# -- The colour of each kind of message, and how many seconds it stays before it fades
COLOURS = {
    skinned_alive.MessageKind.REFUSAL: "#f0a050",
    skinned_alive.MessageKind.PARTIAL: "#e8d27a",
    skinned_alive.MessageKind.SUCCESS: "#d8d8d8",
}
SECONDS = {
    skinned_alive.MessageKind.REFUSAL: 5.0,
    skinned_alive.MessageKind.PARTIAL: 5.0,
    skinned_alive.MessageKind.SUCCESS: 2.5,
}
FADE_SECONDS = 0.6

FONT_SIZE = 14

# -- How much of the width of the viewport to leave on each side, as the camera
# -- control is in the corner, and how narrow the text may get
SIDE_ROOM = 230.0
MINIMUM_WIDTH = 160.0


# ----------------------------------------------------------------------------------------------------------------------
class Messages(skinned_alive.HudElement):
    """
    The last message, until it has faded.
    """
    identifier = "messages"
    location = "bottom"
    alignment = "centre"
    order = 10

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, viewport: Any) -> None:
        """
        Listens for messages.

        Args:
            viewport: The viewport it is drawn over.

        """
        super().__init__(viewport)

        # -- The message shown, or None, and when it was given
        self._message: Any = None
        self._started = 0.0

        # -- Whether a frame has been asked for when the fade begins
        self._is_waiting = False
        viewport.message_sent.connect(self._on_message)

    # ------------------------------------------------------------------------------------------------------------------
    def message(self) -> Any:
        """
        Gives what is shown.

        Returns:
            The Message, or None when there is none or it has faded.

        """
        return self._message if self.is_visible() else None

    # ------------------------------------------------------------------------------------------------------------------
    def size(self) -> tuple[float, float]:
        """
        Gives the room the text needs.

        Returns:
            The width and the height, in logical pixels.

        """
        # -- pygfx has no other way to ask for the size of text on the screen
        low, high = self.text._aabb
        return float(high[0] - low[0]), float(high[1] - low[1])

    # ------------------------------------------------------------------------------------------------------------------
    def build(self) -> list:
        """
        Creates the text.

        Returns:
            The pygfx world objects.

        """
        self.text = hud_shapes.text(
            label="",
            colour=(1.0, 1.0, 1.0),
            size=FONT_SIZE,
        )
        self.text.text_align = "center"

        # -- Readable over anything in the scene
        self.text.material.outline_thickness = 0.2
        self.text.material.outline_color = "#1a1a1a"
        return [self.text]

    # ------------------------------------------------------------------------------------------------------------------
    def update(self) -> None:
        """
        Keeps the text the width of the viewport, and fades it.

        """
        width, _ = self.viewport().renderer.logical_size
        max_width = max(width - 2.0 * SIDE_ROOM, MINIMUM_WIDTH)
        if self.text.max_width != max_width:
            self.text.max_width = max_width

        # -- The text is centred on its position, and elements are placed by
        # -- their top left corner
        text_width, text_height = self.size()
        self.text.local.position = (text_width * 0.5, text_height * 0.5, 0.0)

        until_fade = SECONDS[self._message.kind] - self._age()
        self.text.material.opacity = min(1.0, max(0.0, 1.0 + until_fade / FADE_SECONDS))

        # -- Nothing else may ask for a frame, so ask for the first when the
        # -- fade begins and then for one after another
        if until_fade <= 0.0:
            self.request_update()
        elif not self._is_waiting:
            self._is_waiting = True
            self.viewport().call_later(seconds=until_fade, function=self._on_fade)

    # ------------------------------------------------------------------------------------------------------------------
    def is_visible(self) -> bool:
        """
        Says whether there is a message which has not faded.

        Returns:
            True if there is.

        """
        return self._message is not None and self._age() < SECONDS[self._message.kind] + FADE_SECONDS

    # ------------------------------------------------------------------------------------------------------------------
    def contains(self, x: float, y: float) -> bool:
        """
        Leaves the mouse to the scene.

        Args:
            x: Logical pixels from the left of this element.
            y: Logical pixels from the top.

        Returns:
            False.

        """
        return False

    # ------------------------------------------------------------------------------------------------------------------
    def destroy(self) -> None:
        """
        Stops listening.

        """
        viewport = self.viewport()
        if viewport is not None:
            viewport.message_sent.disconnect(self._on_message)

    # -- Private
    # ------------------------------------------------------------------------------------------------------------------
    def _age(self) -> float:
        """
        Gives how long ago the message was given.

        Returns:
            The seconds.

        """
        return time.perf_counter() - self._started

    # ------------------------------------------------------------------------------------------------------------------
    def _on_message(self, message: Any) -> None:
        """
        Shows a message in place of the last one.

        Args:
            message: The Message.

        """
        self._message = message
        self._started = time.perf_counter()
        self.text.set_text(message.text)
        self.text.material.color = COLOURS[message.kind]
        self.request_update()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_fade(self) -> None:
        """
        Asks for a frame when the fade should begin. A newer message may have
        been given since, which that frame then waits for in turn.

        """
        self._is_waiting = False
        self.request_update()

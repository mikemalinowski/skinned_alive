"""
The base class and factory for hud elements: the controls and readouts which are
drawn over a viewport, such as the one which turns the camera.

    class FrameCounter(skinned_alive.HudElement):
        identifier = "frame_counter"
        location = "top"
        alignment = "right"

        def size(self):
            return 60, 20

        def build(self):
            self.text = gfx.Text(...)
            return [self.text]

An element only says which side of the viewport it belongs to, and which end of
that side. The viewport lines up those which share a place, so they never overlap.

They are drawn with pygfx rather than Qt, as a canvas which draws straight to the
screen cannot have widgets on top of it. What an element builds is in pixels from
its own top left corner, with y going down. skinned_alive.viewport.hud_shapes has
buttons which match the rest of the interface.

There is one of each element for each viewport:

    1. __init__(viewport)
    2. build() creates its pygfx objects.
    3. update() is called before the first frame, and before any frame after the
       camera moved or request_update() was called.
    4. pointer_event() is called for the mouse, which elements get before the
       tools and the camera do.
    5. destroy() is called when the viewport closes.
"""
import os
import weakref
from dataclasses import dataclass, field
from typing import Any

import factories

from ... import constants
from ... import preferences
from ..libraries.base import disable_unsupported

# -- The sides of the viewport, and what an element can line up with on each
ALIGNMENTS = {
    "top": ("left", "centre", "right"),
    "bottom": ("left", "centre", "right"),
    "left": ("top", "centre", "bottom"),
    "right": ("top", "centre", "bottom"),
}


# ----------------------------------------------------------------------------------------------------------------------
class HudElementFactory(factories.Factory):
    """
    The factory which finds every HudElement plugin, both in the plugins folder
    next to this file and in the folders given by the plugin environment variable.
    Use as_singular (or hud_element_factory) to get the shared instance.
    """
    instance = None

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        Sets up the factory to look for HudElement plugins, identified by their
        identifier attribute. When two share an identifier, the one with the
        highest priority is used.

        Args:
            *args: Not used.
            **kwargs: Not used.

        """
        super().__init__(
            abstract=HudElement,
            plugin_identifier="identifier",
            versioning_identifier="priority",
            paths=[
                os.path.join(
                    os.path.dirname(__file__),
                    "plugins",
                ),
            ],
            envvar=constants.PLUGIN_ENVVAR,
            regex_filter=constants.PLUGIN_FILENAME_FILTER,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def as_singular(cls) -> "HudElementFactory":
        """
        Returns the shared factory, creating it the first time this is called and
        declaring the preferences of its plugins.

        Returns:
            The HudElementFactory instance.

        """
        if cls.instance is None:
            cls.instance = cls()
            preferences.declare_from_factory(factory=cls.instance)
            disable_unsupported(factory=cls.instance)
        return cls.instance

    # ------------------------------------------------------------------------------------------------------------------
    def elements(self) -> list[type["HudElement"]]:
        """
        Gives every hud element, in the order to line them up.

        Returns:
            The element classes.

        """
        return sorted(
            (
                self.request(identifier)
                for identifier in self.identifiers()
            ),
            key=lambda element: (element.order, element.identifier),
        )


# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class HudPointerEvent:
    """
    What the mouse did over an element.
    """
    # -- "pointer_down", "pointer_move", "pointer_up" or "pointer_leave"
    type: str

    # -- Where the pointer is, in logical pixels from the top left of the element
    x: float
    y: float

    # -- 1 for left, 2 for right, 3 for middle, or 0 for a move
    button: int = 0

    # -- Such as {"shift", "control"}. Never alt, as that is the camera's.
    modifiers: frozenset[str] = field(default_factory=frozenset)


# ----------------------------------------------------------------------------------------------------------------------
class HudElement:
    """
    The base class for every hud element. See the top of this module for how to
    write one.
    """
    identifier = ""

    # -- To replace a built in element use the same identifier and a higher priority
    priority = 0

    # -- The side of the viewport it is on: "top", "bottom", "left" or "right"
    location = "bottom"

    # -- Which end of that side: "left", "centre" or "right" along the top and
    # -- bottom, and "top", "centre" or "bottom" down the left and right
    alignment = "left"

    # -- Elements in the same place go from the lowest to the highest, left to
    # -- right or top to bottom
    order = 100

    # -- The identifiers of the libraries this uses. Without them it is
    # -- disabled. See skinned_alive/extensions/libraries/base.py.
    required_libraries: list[str] = []

    # -- The preferences this reads, as a list of Preference. See
    # -- skinned_alive.preferences.
    preferences: list = []

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, viewport: Any) -> None:
        """
        Called by the viewport, of which only a weak reference is kept.

        Args:
            viewport: The viewport it is drawn over.

        """
        self._viewport_reference = weakref.ref(viewport)
        self._needs_update = True

    # -- For plugins to implement
    # ------------------------------------------------------------------------------------------------------------------
    def size(self) -> tuple[float, float]:
        """
        Gives the room this needs. It can change from one frame to the next.

        Returns:
            The width and the height, in logical pixels.

        """
        raise NotImplementedError

    # ------------------------------------------------------------------------------------------------------------------
    def build(self) -> list[Any]:
        """
        Creates the pygfx objects, in logical pixels from the top left corner
        of this element, with y going down. Their materials should have
        depth_test and depth_write off, or the scene would hide them.

        Returns:
            The pygfx world objects.

        """
        raise NotImplementedError

    # ------------------------------------------------------------------------------------------------------------------
    def update(self) -> None:
        """
        Changes the pygfx objects to suit the camera and the state of this
        element. Called before a frame, but only when one of them has changed.

        """

    # ------------------------------------------------------------------------------------------------------------------
    def is_visible(self) -> bool:
        """
        Says whether to draw this now. What is not drawn takes up no room and
        gets no events. Asked for on every frame.

        Returns:
            True to draw it.

        """
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def contains(self, x: float, y: float) -> bool:
        """
        Says whether a point is on this element. The mouse belongs to the scene
        where it is not, so leave out any gaps.

        Args:
            x: Logical pixels from the left of this element.
            y: Logical pixels from the top.

        Returns:
            True if it is. By default that is anywhere within size().

        """
        width, height = self.size()
        return 0.0 <= x < width and 0.0 <= y < height

    # ------------------------------------------------------------------------------------------------------------------
    def pointer_event(self, event: HudPointerEvent) -> bool:
        """
        Takes an event from the mouse. An element which uses a press is given
        everything up to the release, wherever the pointer goes, and none of it
        reaches the tools or the camera. With no button held it is given the
        moves over it, and a "pointer_leave" when the pointer goes elsewhere.

        Args:
            event: What happened.

        Returns:
            True for a press this uses. It makes no difference for the others.

        """
        return False

    # ------------------------------------------------------------------------------------------------------------------
    def destroy(self) -> None:
        """
        Called when the viewport closes, to let go of any signals.

        """

    # -- For plugins to call
    # ------------------------------------------------------------------------------------------------------------------
    def viewport(self) -> Any:
        """
        Gives the viewport this is drawn over.

        Returns:
            The viewport, or None if it no longer exists.

        """
        return self._viewport_reference()

    # ------------------------------------------------------------------------------------------------------------------
    def request_update(self) -> None:
        """
        Asks for update() to be called and for another frame.

        """
        self._needs_update = True
        viewport = self.viewport()
        if viewport is not None:
            viewport.request_draw()

    # -- For the viewport
    # ------------------------------------------------------------------------------------------------------------------
    def needs_update(self) -> bool:
        """
        Says whether update() should be called before the next frame.

        Returns:
            True if it should.

        """
        return self._needs_update

    # ------------------------------------------------------------------------------------------------------------------
    def set_clean(self) -> None:
        """
        Notes that update() has been called.

        """
        self._needs_update = False


# ----------------------------------------------------------------------------------------------------------------------
def hud_element_factory() -> HudElementFactory:
    """
    Returns the shared factory of hud elements.

    Returns:
        The HudElementFactory instance.

    """
    return HudElementFactory.as_singular()

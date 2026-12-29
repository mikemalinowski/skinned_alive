"""
Draws the hud elements over a viewport, lines them up, and gives them the mouse
before anything else. What they are comes from the plugins, see
skinned_alive/extensions/hud/base.py.
"""
import logging
import weakref
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import pygfx as gfx

from ..extensions.hud.base import ALIGNMENTS, HudElement, HudPointerEvent, hud_element_factory

log = logging.getLogger(__name__)

# -- The room round the edge of the viewport and between two elements, in logical pixels
MARGIN = 12.0
SPACING = 12.0

# -- The canvas events the elements are given before pygfx gets them
EVENT_TYPES = ("pointer_down", "pointer_move", "pointer_up", "pointer_leave", "double_click")


# ----------------------------------------------------------------------------------------------------------------------
def arrange(
        elements: Iterable[tuple[str, str, tuple[float, float]]],
        size: tuple[float, float],
) -> list[tuple[float, float]]:
    """
    Lines up boxes round the edge of the viewport. Those along the top and the
    bottom have the corners, and those down the sides go between them.

    Args:
        elements: The (location, alignment, (width, height)) of each, in order.
        size: The width and the height of the viewport.

    Returns:
        The left and the top of each box, in the order they were given.

    """
    elements = list(elements)
    places: dict[tuple[str, str], list[int]] = {}
    for index, (location, alignment, _) in enumerate(elements):
        places.setdefault((location, alignment), []).append(index)

    # -- How deep the top and the bottom are, with the space below or above them
    depths = {"top": 0.0, "bottom": 0.0}
    for location, _, (_, height) in elements:
        if location in depths:
            depths[location] = max(depths[location], height + SPACING)

    positions = [(0.0, 0.0)] * len(elements)
    for (location, alignment), indices in places.items():
        # -- Elements go one after another along one axis, x for the top and
        # -- the bottom, and sit against the edge on the other
        along = 0 if location in ("top", "bottom") else 1
        start = MARGIN + (depths["top"] if along else 0.0)
        end = size[along] - MARGIN - (depths["bottom"] if along else 0.0)

        lengths = [
            elements[index][2][along]
            for index in indices
        ]
        length = sum(lengths) + SPACING * (len(indices) - 1)
        offset = start
        if alignment == "centre":
            offset = (start + end - length) * 0.5
        elif alignment in ("right", "bottom"):
            offset = end - length

        for index in indices:
            box = elements[index][2]
            across = MARGIN
            if location in ("bottom", "right"):
                across = size[1 - along] - MARGIN - box[1 - along]

            # -- Whole pixels keep the lines sharp
            position = (round(offset), round(across))
            positions[index] = position if along == 0 else position[::-1]
            offset += box[along] + SPACING

    return positions


# ----------------------------------------------------------------------------------------------------------------------
class Hud:
    """
    The hud elements of one viewport.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, viewport: Any) -> None:
        """
        Creates every hud element there is a plugin for.

        Args:
            viewport: The viewport to draw over.

        """
        self._viewport_reference = weakref.ref(viewport)
        self._canvas = viewport.canvas

        # -- One pixel is one unit, with y going down
        self.gfx_scene = gfx.Scene()
        self.camera = gfx.ScreenCoordsCamera(invert_y=True)

        # -- {element: the group of what it built}, in the order they line up
        self._groups: dict[HudElement, gfx.Group] = {}
        for element_class in hud_element_factory().elements():
            self._add_element(element_class=element_class)

        # -- The one which has the mouse until the button is let go, with that
        # -- button, and the one the pointer is over
        self._pressed: HudElement | None = None
        self._pressed_button = 0
        self._hovered: HudElement | None = None

        # -- What the camera was when the elements were last updated
        self._camera_state: tuple | None = None

        # -- Handlers with a lower order go first, and pygfx's has 0
        self._canvas.add_event_handler(self._on_canvas_event, *EVENT_TYPES, order=-1)

    # ------------------------------------------------------------------------------------------------------------------
    def elements(self) -> list[HudElement]:
        """
        Gives the elements of this viewport.

        Returns:
            The elements, whether or not they are visible.

        """
        return list(self._groups)

    # ------------------------------------------------------------------------------------------------------------------
    def element(self, identifier: str) -> HudElement | None:
        """
        Gives one element.

        Args:
            identifier: The identifier of the element.

        Returns:
            The element, or None if there is none with that identifier.

        """
        for element in self._groups:
            if element.identifier == identifier:
                return element
        return None

    # ------------------------------------------------------------------------------------------------------------------
    def position(self, element: HudElement) -> tuple[float, float]:
        """
        Gives where an element was last drawn.

        Args:
            element: The element.

        Returns:
            Its left and top, in logical pixels from the top left of the viewport.

        """
        x, y, _ = self._groups[element].local.position
        return float(x), float(y)

    # ------------------------------------------------------------------------------------------------------------------
    def update(self) -> bool:
        """
        Lines up the elements and updates those which need it, ready to draw.

        Returns:
            True if there is anything to draw.

        """
        viewport = self._viewport_reference()

        camera = viewport.camera
        camera_state = (np.asarray(camera.world.matrix).tobytes(), camera.fov)
        camera_moved = camera_state != self._camera_state
        self._camera_state = camera_state

        visible = []
        boxes = []
        for element, group in self._groups.items():
            group.visible = bool(self._call(element.is_visible, default=False))
            if not group.visible:
                continue

            if camera_moved or element.needs_update():
                # -- Cleared first, so that an update can ask for another
                element.set_clean()
                self._call(element.update)

            visible.append(group)
            boxes.append(
                (element.location, element.alignment, self._call(element.size, default=(0.0, 0.0))),
            )

        positions = arrange(elements=boxes, size=viewport.renderer.logical_size)
        for group, position in zip(visible, positions):
            group.local.position = (*position, 0.0)
        return bool(visible)

    # ------------------------------------------------------------------------------------------------------------------
    def render(self, renderer: gfx.WgpuRenderer) -> None:
        """
        Draws the elements over what has been drawn already.

        Args:
            renderer: The renderer.

        """
        renderer.render(self.gfx_scene, self.camera)

    # ------------------------------------------------------------------------------------------------------------------
    def close(self) -> None:
        """
        Destroys every element and stops listening to the canvas.

        """
        self._canvas.remove_event_handler(self._on_canvas_event, *EVENT_TYPES)
        for element in self._groups:
            self._call(element.destroy)

        self._groups.clear()
        self.gfx_scene.clear()
        self._pressed = None
        self._hovered = None

    # -- Private
    # ------------------------------------------------------------------------------------------------------------------
    def _add_element(self, element_class: type[HudElement]) -> None:
        """
        Creates an element and what it draws. One which fails is left out.

        Args:
            element_class: The class of the element.

        """
        if element_class.alignment not in ALIGNMENTS.get(element_class.location, ()):
            log.error(
                f"{element_class.__name__} cannot be drawn, as there is no place at "
                f"{element_class.location!r} {element_class.alignment!r}",
            )
            return

        group = gfx.Group()
        try:
            element = element_class(self._viewport_reference())
            group.add(*element.build())
        except Exception:
            log.exception(f"{element_class.__name__} could not be built")
            return

        self._groups[element] = group
        self.gfx_scene.add(group)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _call(function: Callable, *args: Any, default: Any = None) -> Any:
        """
        Calls a function of an element, so that one which fails does not stop
        the others or the viewport.

        Args:
            function: The function.
            *args: What to pass it.
            default: What to give when it fails.

        Returns:
            What the function gave.

        """
        try:
            return function(*args)
        except Exception:
            log.exception(f"{function.__qualname__} failed")
            return default

    # ------------------------------------------------------------------------------------------------------------------
    def _element_at(self, x: float, y: float) -> HudElement | None:
        """
        Gives the element at a point.

        Args:
            x: Logical pixels from the left of the viewport.
            y: Logical pixels from the top.

        Returns:
            The element, or None if there is only the scene.

        """
        for element, group in self._groups.items():
            if not group.visible:
                continue

            left, top = self.position(element=element)
            if self._call(element.contains, x - left, y - top, default=False):
                return element
        return None

    # ------------------------------------------------------------------------------------------------------------------
    def _send(self, element: HudElement, event_type: str, event: dict) -> bool:
        """
        Gives an event to an element.

        Args:
            element: The element.
            event_type: The type to give it.
            event: The event of the canvas.

        Returns:
            True if the element used it.

        """
        left, top = self.position(element=element)
        pointer_event = HudPointerEvent(
            type=event_type,
            x=event.get("x", -1.0) - left,
            y=event.get("y", -1.0) - top,
            button=event.get("button", 0),
            modifiers=frozenset(
                modifier.lower()
                for modifier in event.get("modifiers", ())
            ),
        )
        return bool(self._call(element.pointer_event, pointer_event, default=False))

    # ------------------------------------------------------------------------------------------------------------------
    def _set_hovered(self, element: HudElement | None, event: dict) -> None:
        """
        Notes which element the pointer is over, telling the last one that it
        has left.

        Args:
            element: The element, or None.
            event: The event of the canvas.

        """
        if self._hovered is not None and self._hovered is not element:
            self._send(element=self._hovered, event_type="pointer_leave", event=event)
        self._hovered = element

    # ------------------------------------------------------------------------------------------------------------------
    def _on_canvas_event(self, event: dict) -> None:
        """
        Gives an event to the element it is for, and if that uses it, keeps it
        from the tools and the camera.

        Args:
            event: The event of the canvas.

        """
        event_type = event["event_type"]

        # -- An element which was pressed has the mouse until it is let go
        if self._pressed is not None:
            event["stop_propagation"] = True
            element = self._pressed
            if event_type == "pointer_move":
                self._send(element=element, event_type=event_type, event=event)
            elif event_type == "pointer_up" and event["button"] == self._pressed_button:
                self._pressed = None
                self._send(element=element, event_type=event_type, event=event)
            return

        if event_type == "pointer_leave":
            self._set_hovered(element=None, event=event)
            return

        # -- A tool or the camera which is being dragged goes on over an element
        if event_type == "pointer_up":
            return
        if event_type == "pointer_move" and event.get("buttons"):
            self._set_hovered(element=None, event=event)
            return

        # -- Alt is always for the camera
        element = self._element_at(x=event["x"], y=event["y"])
        if event_type != "pointer_move" and "alt" in map(str.lower, event["modifiers"]):
            return

        if event_type == "pointer_move":
            self._set_hovered(element=element, event=event)
            if element is not None:
                self._send(element=element, event_type=event_type, event=event)
        elif event_type == "double_click":
            if element is not None:
                event["stop_propagation"] = True
        elif element is not None and self._send(element=element, event_type=event_type, event=event):
            self._pressed = element
            self._pressed_button = event["button"]
            event["stop_propagation"] = True

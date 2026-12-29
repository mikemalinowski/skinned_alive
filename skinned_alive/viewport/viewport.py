"""
A pygfx viewport onto a scene.

This only keeps track of which items are in the scene and which drawables are
bound to them. How anything looks comes from the drawable plugins, see
skinned_alive/extensions/viewport/base.py, and which ones are used is worked
out in skinned_alive/viewport/drawables.py.

    viewport = Viewport(scene)
    viewport.run()

To put it in a Qt window, give it a canvas from rendercanvas.qt instead.
"""
import logging
import time
import weakref
from dataclasses import dataclass
from typing import Any, Callable, Iterable

import numpy as np
import pygfx as gfx
import signalling
from numpy.typing import ArrayLike

from .. import constants, preferences
from ..core.item import Item
from ..core.scene import Scene
from ..extensions.drawables.base import Drawable, drawable_factory
from ..extensions.drawables.display_settings import DisplaySettings
from . import layers
from .drawables import ItemDrawables, available_drawables, drawable_for_slot, resolve_drawables
from .grid import GRID_PREFERENCES, GRID_VISIBLE_SETTING, apply_grid_preferences, build_ground_grid
from .hud import Hud
from .navigation import FIELD_OF_VIEW, LAG_PREFERENCE, START_DIRECTION, Navigation
from .pointer_router import EVENT_TYPES as POINTER_EVENT_TYPES, PointerRouter

log = logging.getLogger(__name__)

# -- How close frame_points goes, as a part of the size of everything drawn. Much
# -- closer than this, the camera would be inside the mesh round a bone
CLOSEST_FRAMING = 0.25

# -- How much nearer the camera the lines and the points on a surface are drawn, as
# -- a part of how far away they are. Enough for a line a few pixels wide, but too
# -- little for the far side of most thin parts of a mesh to show through. Points
# -- are nearest, so that no line crosses them.
EDGE_LIFT = 0.003
POINT_LIFT = 0.005

# -- The colours behind everything
BACKGROUND_TOP = "#2a2e33"
BACKGROUND_BOTTOM = "#5c6670"


# ----------------------------------------------------------------------------------------------------------------------
def _visible_bounds(world_object: Any) -> np.ndarray | None:
    """
    Gives the box round what can be seen of a world object and everything below
    it. pygfx has this, but counts what is switched off, such as the line of a bone
    with no parent, which is at the origin.

    Args:
        world_object: The pygfx world object.

    Returns:
        The lowest and the highest corner in world space, or None if nothing of
        it can be seen.

    """
    if not world_object.visible:
        return None
    if world_object.geometry is not None or not world_object.children:
        return world_object.get_world_bounding_box()

    boxes = [
        box
        for box in map(_visible_bounds, world_object.children)
        if box is not None
    ]
    if not boxes:
        return None
    return np.array([np.min(boxes, axis=0)[0], np.max(boxes, axis=0)[1]])


# ----------------------------------------------------------------------------------------------------------------------
def _draw_nothing() -> None:
    """
    The draw function a closed viewport leaves its canvas with, so that the
    canvas no longer holds the viewport.

    """


# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class _Interaction:
    """
    What a viewport keeps about the interaction running in it, so that it can
    undo everything begin_interaction did when the interaction ends.
    """
    world_objects: list[Any]
    pointer_handlers: dict[str, Callable]
    key_handler: Callable[[str], bool] | None
    key_up_handler: Callable[[str], None] | None
    on_end: Callable[[], None] | None
    keeps_bones: bool

    # -- The controller's bindings from before, when the interaction took the
    # -- left drag, to put back when it ends
    camera_controls: dict | None


# ----------------------------------------------------------------------------------------------------------------------
class Viewport:
    """
    Draws a scene item and everything below it, using whichever drawable
    plugins can bind to each item.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, scene: Scene, canvas: Any = None) -> None:
        """
        Sets up the pygfx scene, camera and controller, and asks for the first
        frame to be drawn.

        Args:
            scene: The item to draw, along with everything below it.
            canvas: The render canvas to draw into. When None, a window is
                created with rendercanvas.auto.

        """
        # -- Without a canvas we make our own window
        if canvas is None:
            from rendercanvas.auto import RenderCanvas
            canvas = RenderCanvas(title="Skinned Alive", size=(1280, 800))

        self.canvas = canvas
        self.renderer = gfx.WgpuRenderer(canvas)

        # -- Everything the drawables build goes under drawn, so that it can be
        # -- framed without the grid and lights
        self.gfx_scene = gfx.Scene()
        self.drawn = gfx.Group()
        self.gfx_scene.add(gfx.Background.from_color(BACKGROUND_BOTTOM, BACKGROUND_TOP))
        self.ground_grid = build_ground_grid()
        self.gfx_scene.add(self.ground_grid)
        self.gfx_scene.add(gfx.AmbientLight(intensity=0.4))
        self.gfx_scene.add(self.drawn)

        # -- The lines and the points which lie on surfaces, each moved as one
        # -- by _lift_from_surfaces
        self.drawn_edges = gfx.Group()
        self.drawn_points = gfx.Group()
        self.drawn.add(self.drawn_edges, self.drawn_points)

        # -- What an interaction such as a brush or a gizmo draws goes here,
        # -- apart from drawn, so that framing never includes it
        self.interaction_drawn = gfx.Group()
        self.gfx_scene.add(self.interaction_drawn)

        # -- The light is parented to the camera so that it always lights what
        # -- is being looked at
        self.camera = gfx.PerspectiveCamera(FIELD_OF_VIEW, 16 / 10)
        self.camera.add(gfx.DirectionalLight(intensity=2.5))
        self.gfx_scene.add(self.camera)

        # -- How the camera moves. Tools and the hud use this, and the
        # -- controller is what the mouse uses.
        self.navigation = Navigation(camera=self.camera)
        self.navigation.go_to_start()
        self.controller = self.navigation.controller
        self.controller.register_events(self.renderer)

        # -- Maya style: every camera drag needs alt held, so plain clicks and
        # -- drags are free for tools, such as selecting. The wheel still zooms.
        self.controller.controls = {
            "alt+mouse1": ("rotate", "drag", (0.005, 0.005)),
            "alt+mouse3": ("pan", "drag", (1, 1)),
            # -- Right and up both zoom in
            "alt+mouse2": ("zoom_by_drag", "drag", (0.005, -0.005)),
            "wheel": ("zoom", "push", -0.001),
        }

        # -- Emitted at the start of every frame with the seconds since the last
        # -- one, before the drawables are updated
        self.before_draw = signalling.Signal()

        # -- Emitted with each message to show over the viewport, which is up to
        # -- the hud
        self.message_sent = signalling.Signal()

        # -- Which drawables to use. Changing a slot or an overlay chooses the
        # -- drawables again.
        self.display_settings = DisplaySettings()
        self.display_settings.changed.connect(self._on_display_settings_changed)

        # -- The ground grid follows its preferences
        preferences.Preferences.changed.connect(self._on_preference_changed)

        # -- Emitted when something can be drawn which could not be before, or
        # -- the other way round, such as when the first bone is made
        self.available_drawables_changed = signalling.Signal()

        # -- What available_drawables gives, or None to work it out again, and
        # -- what it was when the signal was last emitted
        self._available_drawables: list[type[Drawable]] | None = None
        self._announced_drawables: list[type[Drawable]] = []

        self._scene = scene
        self._item_drawables: dict[Item, ItemDrawables] = {}

        # -- Gather the items again whenever one joins or leaves the scene
        scene.item_added.connect(self._on_scene_items_changed)
        scene.item_removed.connect(self._on_scene_items_changed)
        self._drawables_by_world_object_id: dict[int, Drawable] = {}

        # -- The interaction running, if any. Only one runs at a time.
        self._interaction: _Interaction | None = None

        # -- Emitted when one starts and when it ends
        self.interaction_changed = signalling.Signal()

        # -- Shares the mouse between the interaction and what is below it, which
        # -- set_underlying_interaction gives, along with what that draws
        self._pointer_router = PointerRouter()
        self.renderer.add_event_handler(self._pointer_router.on_event, *POINTER_EVENT_TYPES)

        # -- The renderer does not pass this on, so it comes from the canvas
        self.canvas.add_event_handler(self._pointer_router.on_double_click, "double_click")
        self._underlying_world_objects: list[Any] = []
        self._underlying_key_handler: Callable[[str], bool] | None = None

        self._needs_item_sync = True
        self._needs_rebind: set[Item] = set()
        self._animating = False
        self._last_frame = time.perf_counter()

        # -- Set by close, after which the viewport never draws again
        self._closed = False

        # -- The controls drawn over the scene, such as the one for the camera
        self.hud = Hud(viewport=self)

        self.canvas.request_draw(self._draw)

    # -- Public
    # ------------------------------------------------------------------------------------------------------------------
    def scene(self) -> Scene:
        """
        Gives the scene this viewport was created for.

        Returns:
            The scene this viewport draws.

        """
        return self._scene

    # ------------------------------------------------------------------------------------------------------------------
    def set_scene(self, scene: Scene) -> None:
        """
        Draws a different scene from now on, such as after a file is opened.
        Any interaction is ended first, as it may hold items from the old
        scene, and every drawable of the old scene is destroyed.

        Args:
            scene: The scene to draw.

        """
        if scene is self._scene:
            return

        self.end_interaction()
        self._pointer_router.cancel_underlying()
        self._detach_scene()

        self._scene = scene
        scene.item_added.connect(self._on_scene_items_changed)
        scene.item_removed.connect(self._on_scene_items_changed)

        self._needs_item_sync = True
        self._available_drawables = None
        self.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_scene_items_changed(self, item: Item) -> None:
        """
        Asks for the items in the scene to be gathered again, as one has joined
        or left it.

        Args:
            item: The item which joined or left, which is not used.

        """
        self._needs_item_sync = True
        self._available_drawables = None
        self.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def request_draw(self) -> None:
        """
        Asks the canvas to draw another frame. Does nothing once the viewport
        is closed, as its canvas may already be gone.

        """
        if self._closed:
            return

        self.canvas.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def call_later(self, seconds: float, function: Callable[[], None]) -> None:
        """
        Calls a function after a while, such as one which asks for a frame when
        something begins to change by itself. It is not called if what it
        belongs to is gone by then, or in a canvas which has no event loop.

        Args:
            seconds: How long to wait.
            function: The method to call, which is held weakly.

        """
        # -- rendercanvas only gives the loop of a canvas through its group
        group = getattr(self.canvas, "_rc_canvas_group", None)
        loop = group.get_loop() if group is not None else None
        if loop is None:
            return

        reference = weakref.WeakMethod(function)

        def call() -> None:
            """
            Calls the method, if it is still there and the viewport is open.

            """
            method = reference()
            if method is not None and not method.__self__.viewport().is_closed():
                method()

        loop.call_later(seconds, call)

    # ------------------------------------------------------------------------------------------------------------------
    def close(self) -> None:
        """
        Stops the viewport for good: ends any interaction, destroys every
        drawable, and disconnects from the scene, so nothing keeps it alive
        or draws into its canvas again. Safe to call more than once.

        The canvas belongs to whoever made it, so it is not closed here.

        """
        if self._closed:
            return
        self._closed = True

        self.end_interaction()
        self.set_underlying_interaction()
        self.renderer.remove_event_handler(self._pointer_router.on_event, *POINTER_EVENT_TYPES)
        self.canvas.remove_event_handler(self._pointer_router.on_double_click, "double_click")
        self.interaction_changed.disconnect()
        self.hud.close()

        # -- Shares its teardown with set_scene
        self._detach_scene()

        preferences.Preferences.changed.disconnect(self._on_preference_changed)
        self.display_settings.changed.disconnect(self._on_display_settings_changed)
        self.before_draw.disconnect()
        self.available_drawables_changed.disconnect()
        self.message_sent.disconnect()

        # -- The canvas holds on to its draw function, which would keep this
        # -- viewport alive for as long as the canvas lives. Qt may already
        # -- have deleted the canvas, such as when this is called from its
        # -- destroyed signal, in which case there is nothing to let go of.
        try:
            self.canvas.request_draw(_draw_nothing)
        except RuntimeError:
            pass

        # -- Let go of the GPU side
        self.navigation = None
        self.controller = None
        self.renderer = None
        self.camera = None
        self.gfx_scene = None
        self.ground_grid = None
        self.drawn = None
        self.drawn_edges = None
        self.drawn_points = None
        self.interaction_drawn = None

    # ------------------------------------------------------------------------------------------------------------------
    def is_closed(self) -> bool:
        """
        Says whether close has been called.

        Returns:
            True if the viewport is closed.

        """
        return self._closed

    # ------------------------------------------------------------------------------------------------------------------
    def _detach_scene(self) -> None:
        """
        Disconnects from the scene and destroys every drawable, leaving the
        viewport drawing nothing.

        """
        self._scene.item_added.disconnect(self._on_scene_items_changed)
        self._scene.item_removed.disconnect(self._on_scene_items_changed)

        for item in list(self._item_drawables):
            self._remove_item(item=item)

    # ------------------------------------------------------------------------------------------------------------------
    def request_rebind(self, item: Item) -> None:
        """
        Chooses the drawables for the item again before the next frame.

        Args:
            item: The item to choose the drawables for.

        """
        self._needs_rebind.add(item)
        self._available_drawables = None
        self.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def refresh(self) -> None:
        """
        Chooses the drawables for every item again, such as after drawable
        plugins have been added or a display setting changed.

        """
        self._needs_item_sync = True
        self._available_drawables = None
        self._needs_rebind.update(self._item_drawables)
        self.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def set_animating(self, state: bool) -> None:
        """
        When on, frames are drawn one after another rather than only when
        something changes.

        Args:
            state: True to draw continuously, False to draw only on change.

        """
        self._animating = state
        self.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def frame_all(self, keep_direction: bool = False) -> None:
        """
        Moves the camera so that everything drawn is in view. Does nothing when
        nothing is.

        Args:
            keep_direction: True to go on looking the same way, or False to look
                from the usual corner.

        """
        # -- Sync first so that the framing includes anything not yet built
        self.sync()
        bounds = _visible_bounds(world_object=self.drawn)
        if bounds is None:
            return

        self._look_at(
            bounds=bounds,
            minimum_radius=0.0,
            view_direction=None if keep_direction else START_DIRECTION,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def reset_view(self) -> None:
        """
        Puts the camera where the scene was looked at from when it was saved. A
        scene without that is seen whole, or from the usual place when there is
        nothing in it to see. The App calls this for each scene it opens or makes.

        """
        camera_view = self._scene.camera_view()
        if camera_view is not None:
            self.navigation.set_view(view=camera_view)
        else:
            # -- First, as frame_all does nothing when there is nothing to see
            self.navigation.go_to_start()
            self.frame_all()
        self.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def frame_points(self, points: ArrayLike) -> None:
        """
        Moves the camera so that some points are in view, looking the same way as
        now. Points which are all in one place, such as a single vertex, are seen
        from a distance which suits the size of what is drawn.

        Args:
            points: The world positions, one row for each. Does nothing with none.

        """
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if not len(points):
            return

        self.sync()
        everything = _visible_bounds(world_object=self.drawn)
        size = np.linalg.norm(everything[1] - everything[0]) if everything is not None else 0.0
        self._look_at(
            bounds=np.array([points.min(axis=0), points.max(axis=0)]),
            minimum_radius=size * 0.5 * CLOSEST_FRAMING,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _look_at(self, bounds: np.ndarray, minimum_radius: float, view_direction: tuple | None = None) -> None:
        """
        Moves the camera to see a box, whichever way it is then turned.

        Args:
            bounds: The lowest and the highest corner, in world space.
            minimum_radius: The least to show round the middle of it. When this and
                the box both have no size, a usual amount is shown.
            view_direction: The way to look, or None for the way it looks now.

        """
        middle = bounds.mean(axis=0)
        radius = max(np.linalg.norm(bounds[1] - middle), minimum_radius)

        # -- Something with no size, such as a lone bone, is seen from as far away as
        # -- the origin of an empty scene is
        if radius <= 0.0:
            radius = self.navigation.start_radius()
        self.navigation.frame(
            middle=middle,
            radius=radius,
            view_direction=view_direction,
        )
        self.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def drawables(self, item: Item) -> list[Drawable]:
        """
        Gives the drawables currently bound to an item.

        Args:
            item: The item to get the drawables of.

        Returns:
            The drawables bound to the item, each after the drawables it
            requires, or an empty list if the item is not in the viewport.

        """
        item_drawables = self._item_drawables.get(item)
        return list(item_drawables.drawables.values()) if item_drawables else []

    # ------------------------------------------------------------------------------------------------------------------
    def drawable(self, item: Item, identifier: str) -> Drawable | None:
        """
        Gives the drawable with the given identifier bound to an item.

        Args:
            item: The item to look at.
            identifier: The identifier of the drawable.

        Returns:
            The drawable, or None if no drawable with that identifier is bound
            to the item.

        """
        item_drawables = self._item_drawables.get(item)
        return item_drawables.drawables.get(identifier) if item_drawables else None

    # ------------------------------------------------------------------------------------------------------------------
    def available_drawables(self, slot: str | None = None) -> list[type[Drawable]]:
        """
        Gives the drawables which something in the scene could be drawn with,
        whether or not it is now. One which is switched off is included, and so
        is one for an item which is hidden.

        Args:
            slot: Only give those which fill this slot, or None for all.

        Returns:
            The drawable classes, sorted by their order.

        """
        if self._available_drawables is None:
            found = {
                drawable_class
                for item in self._scene.all_items()
                for drawable_class in available_drawables(item=item, viewport=self)
            }
            self._available_drawables = sorted(
                found,
                key=lambda drawable_class: (drawable_class.order, drawable_class.identifier),
            )
        return [
            drawable_class
            for drawable_class in self._available_drawables
            if slot is None or drawable_class.slot == slot
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def active_drawable(self, slot: str) -> str | None:
        """
        Gives which drawable fills a slot across the viewport. One item may
        still have another, if it has a display setting of its own or can not be
        drawn with this one.

        Args:
            slot: The name of the slot.

        Returns:
            The identifier of the drawable, or None if the slot is empty.

        """
        drawable_class = drawable_for_slot(
            slot=slot,
            eligible=self.available_drawables(slot=slot),
            item=None,
            display_settings=self.display_settings,
        )
        return drawable_class.identifier if drawable_class is not None else None

    # ------------------------------------------------------------------------------------------------------------------
    def drawable_for_world_object(self, world_object: Any) -> Drawable | None:
        """
        Returns the drawable which built the world object, or one of its
        parents, such as for an object found by picking.

        Args:
            world_object: The pygfx world object to look up.

        Returns:
            The drawable, or None if no drawable built it or its parents.

        """
        # -- Walk up the pygfx hierarchy until we find an object a drawable built
        while world_object is not None:
            drawable = self._drawables_by_world_object_id.get(id(world_object))
            if drawable is not None:
                return drawable
            world_object = world_object.parent
        return None

    # ------------------------------------------------------------------------------------------------------------------
    def world_units_per_pixel(self, position: ArrayLike) -> float:
        """
        Gives how far one pixel on the screen is in the world, at a position, so
        that something can be drawn the same size on the screen whatever its
        distance.

        Args:
            position: The world position, as [x, y, z].

        Returns:
            The distance in world units.

        """
        position = np.asarray(position, dtype=np.float64)
        camera_matrix = np.asarray(self.camera.camera_matrix, dtype=np.float64)
        clip = camera_matrix @ np.append(position, 1.0)

        # -- Behind the camera there is no sensible size, so keep it small
        if clip[3] <= 1e-9:
            return 1e-3

        # -- Move one pixel across the screen at the same depth, and see how far
        # -- that is in the world
        width, _ = self.renderer.logical_size
        shifted = clip[:3] / clip[3] + np.array([2.0 / max(width, 1.0), 0.0, 0.0])
        world = np.linalg.inv(camera_matrix) @ np.append(shifted, 1.0)
        return float(np.linalg.norm(world[:3] / world[3] - position))

    # ------------------------------------------------------------------------------------------------------------------
    def run(self) -> None:
        """
        Runs the rendercanvas event loop, which blocks until the window closes.

        """
        from rendercanvas.auto import loop
        loop.run()

    # -- Interactions
    # ------------------------------------------------------------------------------------------------------------------
    def begin_interaction(
            self,
            world_objects: list[Any] | None = None,
            handlers: dict[str, Callable] | None = None,
            on_end: Callable[[], None] | None = None,
            takes_camera: bool = False,
            buttons: Iterable[int] | None = None,
            keeps_bones: bool = False,
    ) -> None:
        """
        Lets a tool take over this viewport's input for a while, such as a
        brush or a gizmo. Any interaction already running is ended first.

        Say which buttons it uses, so that a press of any other still selects. A
        "pointer_down" handler can also return False to let one press select, such
        as one beside a gizmo. Whoever takes a press has the mouse until the release.

        Pointer handlers ("pointer_down", "pointer_move", "pointer_up",
        "wheel" and so on) are given the pygfx event. The "key_down" handler
        is different: it is given the key in canonical form, such as "escape"
        or "ctrl+z", through handle_interaction_key, and returns True if it
        used the key. Keys come from whoever owns the viewport, such as the
        App, so that the interaction always sees them before the shortcuts.

        The "key_up" handler is given the key again once it is let go of, in the
        form it was pressed in even if a modifier was let go of first. It is also
        called when the window loses the focus with the key held. It may be given a
        key which was pressed before the interaction began, such as the one which
        started it.

        Args:
            world_objects: pygfx objects to draw while the interaction runs,
                such as a brush cursor. They are removed when it ends.
            handlers: Event type to callable.
            on_end: Called once when the interaction ends, for any reason.
            takes_camera: When True, a plain left drag goes to the interaction
                rather than orbiting the camera. The other buttons and the
                wheel still move the camera.
            buttons: The pygfx numbers of the mouse buttons it uses, where 1 is
                left, 2 is right and 3 is middle, or None for all of them.
            keeps_bones: When True, selecting in the viewport meanwhile only
                changes which bones are selected, and a click on nothing leaves
                them, as for a brush which paints the selected bone.

        """
        self.end_interaction()

        handlers = dict(handlers or {})
        key_handler = handlers.pop("key_down", None)
        key_up_handler = handlers.pop("key_up", None)

        interaction = _Interaction(
            world_objects=list(world_objects or []),
            pointer_handlers=handlers,
            key_handler=key_handler,
            key_up_handler=key_up_handler,
            on_end=on_end,
            keeps_bones=keeps_bones,
            camera_controls=dict(self.controller.controls) if takes_camera else None,
        )

        for world_object in interaction.world_objects:
            self.interaction_drawn.add(world_object)

        self._pointer_router.set_tool(
            handlers={
                event_type: handler
                for event_type, handler in handlers.items()
                if event_type in POINTER_EVENT_TYPES
            },
            buttons=buttons,
        )

        # -- Nothing else is shared, such as the wheel
        for event_type, handler in interaction.pointer_handlers.items():
            if event_type not in POINTER_EVENT_TYPES:
                self.renderer.add_event_handler(handler, event_type)

        # -- The controller keeps every binding but the plain left drag
        if takes_camera:
            controls = dict(self.controller.controls)
            controls.pop("mouse1", None)
            self.controller.controls = controls

        self._interaction = interaction
        self.interaction_changed.emit()
        self.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def end_interaction(self) -> None:
        """
        Ends the interaction, if one is running: its handlers stop, what it
        drew is removed, the camera gets the left drag back, and its on_end
        is called. Safe to call from inside the interaction's own handlers
        or its on_end.

        """
        interaction = self._interaction
        if interaction is None:
            return

        # -- Forgotten first, so that anything on_end causes, such as a ui
        # -- button calling end_interaction again, finds nothing to end
        self._interaction = None

        self._pointer_router.set_tool(handlers={}, buttons=None)
        for event_type, handler in interaction.pointer_handlers.items():
            if event_type not in POINTER_EVENT_TYPES:
                self.renderer.remove_event_handler(handler, event_type)

        for world_object in interaction.world_objects:
            self.interaction_drawn.remove(world_object)

        if interaction.camera_controls is not None:
            self.controller.controls = interaction.camera_controls

        if interaction.on_end is not None:
            try:
                interaction.on_end()
            except Exception:
                log.exception("An interaction's on_end failed")

        self.interaction_changed.emit()
        self.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def interaction_running(self) -> bool:
        """
        Says whether an interaction is running in this viewport.

        Returns:
            True if one is running.

        """
        return self._interaction is not None

    # ------------------------------------------------------------------------------------------------------------------
    def keeps_bones(self) -> bool:
        """
        Says whether the running interaction needs the selected bones, so that
        selecting should only ever go from one bone to another.

        Returns:
            True if it does.

        """
        return self._interaction is not None and self._interaction.keeps_bones

    # ------------------------------------------------------------------------------------------------------------------
    def set_underlying_interaction(
            self,
            world_objects: list[Any] | None = None,
            handlers: dict[str, Callable] | None = None,
    ) -> None:
        """
        Sets what gets the mouse whenever no interaction wants it, which is how
        selecting works whichever tool is running. It stays until this is called
        again or the viewport is closed.

        Args:
            world_objects: pygfx objects to draw from now on, such as the outline
                of a lasso.
            handlers: "pointer_down", which returns True to take the press,
                "pointer_move" and "pointer_up", which are only called for a press
                it took, "double_click", which is given the button when such a
                press is the second of a double click, "pointer_cancel", which
                is called with nothing when such a press will not be released,
                and "key_down", which is given each key while it has the mouse,
                before the interaction.

        """
        handlers = dict(handlers or {})
        self._underlying_key_handler = handlers.pop("key_down", None)
        self._pointer_router.set_underlying(handlers=handlers)

        for world_object in self._underlying_world_objects:
            self.interaction_drawn.remove(world_object)
        self._underlying_world_objects = list(world_objects or [])
        for world_object in self._underlying_world_objects:
            self.interaction_drawn.add(world_object)

    # ------------------------------------------------------------------------------------------------------------------
    def handle_interaction_key(self, key: str) -> bool:
        """
        Gives a key press to the running interaction's key_down handler.

        Args:
            key: The key in canonical form, such as "escape" or "ctrl+z".

        Returns:
            True if the interaction used the key, False if it did not or if
            no interaction is running.

        """
        if self._pointer_router.underlying_has_mouse():
            self._deliver_pointer_events()
            has_mouse = self._pointer_router.underlying_has_mouse()
            if has_mouse and self._underlying_key_handler is not None and self._underlying_key_handler(key):
                self._pointer_router.cancel_underlying()
                return True

        interaction = self._interaction
        if interaction is None or interaction.key_handler is None:
            return False

        # -- What the pointer did before the key may have ended the interaction
        self._deliver_pointer_events()
        if self._interaction is not interaction:
            return False
        return bool(interaction.key_handler(key))

    # ------------------------------------------------------------------------------------------------------------------
    def handle_interaction_key_up(self, key: str) -> None:
        """
        Tells the running interaction that a key was let go of.

        Args:
            key: The key in the form it was pressed in, such as "shift+b".

        """
        if self._interaction is not None:
            self._deliver_pointer_events()

        interaction = self._interaction
        if interaction is not None and interaction.key_up_handler is not None:
            interaction.key_up_handler(key)

    # ------------------------------------------------------------------------------------------------------------------
    def _deliver_pointer_events(self) -> None:
        """
        Gives the handlers the pointer events which are waiting. The canvas keeps them
        until its next frame, while keys arrive at once, so a key pressed just after a
        drag would otherwise be seen before the drag ended.

        """
        events = getattr(self.canvas, "_events", None)
        if events is not None:
            events.flush()

    # -- Keeping in step with the scene
    # ------------------------------------------------------------------------------------------------------------------
    def sync(self) -> None:
        """
        Brings the drawables up to date with the scene. This happens before
        every frame, so it only needs calling to look at the result early.

        """
        # -- Add and remove items if the structure of the scene has changed
        if self._needs_item_sync:
            self._needs_item_sync = False
            self._sync_items()

        # -- Choose drawables again for anything which asked, skipping items
        # -- which have since left the scene
        while self._needs_rebind:
            item = self._needs_rebind.pop()
            if item in self._item_drawables:
                self._bind_drawables(item=item)

        # -- Finally update every drawable which something it watches changed
        # -- Drawables are in dependency order, so a drawable which another
        # -- requires is updated first, and anything it marks dirty as it
        # -- updates is still updated this frame
        for item_drawables in self._item_drawables.values():
            for drawable in list(item_drawables.drawables.values()):
                if drawable.is_dirty():
                    self._update_drawable(drawable=drawable)

        available = self.available_drawables()
        if available != self._announced_drawables:
            self._announced_drawables = available
            self.available_drawables_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _sync_items(self) -> None:
        """
        Adds item drawables for items which have joined the scene and removes those of
        items which have left it.

        """
        items = self._scene.all_items()
        wanted = dict.fromkeys(items)

        # -- Remove items which are no longer in the scene
        gone = [
            item
            for item in self._item_drawables
            if item not in wanted
        ]
        for item in gone:
            self._remove_item(item=item)

        for item in wanted:
            if item not in self._item_drawables:
                self._add_item(item=item)

            # -- An item can depend on others, such as a mesh on the deformer
            # -- stack below it, so a change of structure looks at them all
            self._needs_rebind.add(item)

    # ------------------------------------------------------------------------------------------------------------------
    def _add_item(self, item: Item) -> None:
        """
        Creates empty item drawables for the item and starts listening to it.
        Drawables are chosen later, when the item is rebound.

        Args:
            item: The item which has joined the scene.

        """
        item_drawables = ItemDrawables(item=item)
        self._item_drawables[item] = item_drawables

        def on_structure_changed(*args: Any) -> None:
            """
            Asks for the items in the scene to be gathered again.

            Args:
                *args: Whatever the signal passes, which is not used.

            """
            self._needs_item_sync = True
            self._available_drawables = None
            self.request_draw()

        def on_drawables_changed(*args: Any) -> None:
            """
            Asks for the drawables of this item to be chosen again.

            Args:
                *args: Whatever the signal passes, which is not used.

            """
            self.request_rebind(item=item)

        # -- A change of traits can change which drawables want the item, and
        # -- hiding it leaves it with none. A change of hierarchy can change
        # -- which items are in the scene.
        watches = [
            (item.traits_changed, on_drawables_changed),
            (item.trait(constants.DEFAULT_TRAIT).visibility_changed, on_drawables_changed),
        ]
        if item.has_trait("hierarchical"):
            watches.append((item.trait("hierarchical").changed, on_structure_changed))

        for signal, callback in watches:
            signal.connect(callback)
        item_drawables.watches = watches

    # ------------------------------------------------------------------------------------------------------------------
    def _remove_item(self, item: Item) -> None:
        """
        Stops listening to the item and destroys its drawables.

        Args:
            item: The item which has left the scene.

        """
        item_drawables = self._item_drawables.pop(item)
        for signal, callback in item_drawables.watches:
            signal.disconnect(callback)

        # -- Dependents go first, so what they require still exists as they go
        for drawable in reversed(list(item_drawables.drawables.values())):
            self._destroy_drawable(drawable=drawable)
        item_drawables.drawables = {}
        self._needs_rebind.discard(item)

    # ------------------------------------------------------------------------------------------------------------------
    def _bind_drawables(self, item: Item) -> None:
        """
        Chooses the drawables for the item. Drawables which are still wanted,
        and whose required drawables are kept too, are kept and connected
        again. The rest are replaced, so changing one slot leaves the others
        alone.

        Args:
            item: The item to bind.

        """
        item_drawables = self._item_drawables[item]
        wanted = resolve_drawables(item=item, viewport=self)
        current = item_drawables.drawables

        # -- A drawable is kept when the same class is still wanted and
        # -- everything it requires is kept. The wanted list is in dependency
        # -- order, so requirements are decided first.
        kept: set[str] = set()
        for drawable_class in wanted:
            existing = current.get(drawable_class.identifier)
            if existing is None or type(existing) is not drawable_class:
                continue

            requirements_kept = all(
                identifier in kept
                for identifier in drawable_class.required_drawables
            )
            if requirements_kept:
                kept.add(drawable_class.identifier)

        # -- Destroy the rest, dependents first, while what they require is
        # -- still bound for them to use in destroy()
        for identifier, drawable in reversed(list(current.items())):
            if identifier not in kept:
                self._destroy_drawable(drawable=drawable)

        # -- Fill the item drawables in dependency order, so that a drawable can find
        # -- what it requires while it builds and connects
        item_drawables.drawables = {}
        for drawable_class in wanted:
            if drawable_class.identifier in kept:
                drawable = current[drawable_class.identifier]
                item_drawables.drawables[drawable_class.identifier] = drawable

                # -- Connected again in case what it depends on has changed
                drawable.unwatch_all()
                self._connect_drawable(drawable=drawable)
                continue

            # -- A required drawable which failed to build leaves this out too
            requirements_bound = all(
                identifier in item_drawables.drawables
                for identifier in drawable_class.required_drawables
            )
            if not requirements_bound:
                continue

            drawable = self._create_drawable(drawable_class=drawable_class, item=item)
            if drawable is not None:
                item_drawables.drawables[drawable_class.identifier] = drawable

    # ------------------------------------------------------------------------------------------------------------------
    def _on_display_settings_changed(self, key: str, item: Item | None) -> None:
        """
        Chooses the drawables again when the display settings change a slot or
        an overlay, and shows or hides the grid. Other keys are for drawables to
        watch themselves.

        Args:
            key: The key which changed.
            item: The item it changed for, or None for the whole viewport.

        """
        if key == GRID_VISIBLE_SETTING:
            self._update_grid()
            return

        names = set()
        for drawable_class in drawable_factory().plugins():
            names.add(drawable_class.identifier)
            if drawable_class.slot is not None:
                names.add(drawable_class.slot)

        if key not in names:
            return

        # -- What fills the body of an item decides what else can be drawn
        if key == Drawable.slot:
            self._available_drawables = None

        if item is None:
            self._needs_rebind.update(self._item_drawables)
            self.request_draw()

        elif item in self._item_drawables:
            self.request_rebind(item=item)

    # -- Drawable lifecycle
    # ------------------------------------------------------------------------------------------------------------------
    def _create_drawable(self, drawable_class: type[Drawable], item: Item) -> Drawable | None:
        """
        Creates and builds a drawable for the item, and adds what it built to
        the scene.

        Args:
            drawable_class: The drawable class to create.
            item: The item it is for.

        Returns:
            The drawable, or None if it could not be built.

        """
        # -- A broken plugin is logged rather than stopping the viewport
        try:
            drawable = drawable_class(item, self)
            drawable.world_objects = list(drawable.build() or [])
        except Exception:
            log.exception(f"{drawable_class.__name__} could not be built for {item!r}")
            return None

        # -- Remember which drawable built each object, for drawable_for_world_object
        for world_object in drawable.world_objects:
            self._group_for(world_object=world_object).add(world_object)
            self._drawables_by_world_object_id[id(world_object)] = drawable

        self._connect_drawable(drawable=drawable)
        return drawable

    # ------------------------------------------------------------------------------------------------------------------
    def _connect_drawable(self, drawable: Drawable) -> None:
        """
        Lets the drawable set up what it listens to, and marks it for an update.

        Args:
            drawable: The drawable to connect.

        """
        try:
            drawable.connect()
        except Exception:
            log.exception(f"{type(drawable).__name__}.connect failed")

        # -- Always update after connecting, as anything could have changed
        # -- while it was not listening
        drawable.set_dirty()

    # ------------------------------------------------------------------------------------------------------------------
    def _update_drawable(self, drawable: Drawable) -> None:
        """
        Lets the drawable bring its world objects up to date, then marks it
        clean.

        Args:
            drawable: The drawable to update.

        """
        try:
            drawable.update()
        except Exception:
            log.exception(f"{type(drawable).__name__}.update failed")

        # -- Cleared afterwards, so that signals the update itself causes do
        # -- not ask for another
        drawable.set_clean()

    # ------------------------------------------------------------------------------------------------------------------
    def _destroy_drawable(self, drawable: Drawable) -> None:
        """
        Disconnects the drawable, lets it clean up, and removes what it built
        from the scene.

        Args:
            drawable: The drawable to destroy.

        """
        drawable.unwatch_all()
        try:
            drawable.destroy()
        except Exception:
            log.exception(f"{type(drawable).__name__}.destroy failed")

        for world_object in drawable.world_objects:
            world_object.parent.remove(world_object)
            self._drawables_by_world_object_id.pop(id(world_object), None)
        drawable.world_objects = []

    # -- Drawing
    # ------------------------------------------------------------------------------------------------------------------
    def _draw(self) -> None:
        """
        Draws one frame. Called by the canvas whenever a draw was requested.

        """
        if self._closed:
            return

        now = time.perf_counter()
        delta, self._last_frame = now - self._last_frame, now

        # -- Give listeners a chance to change things, then bring the drawables
        # -- up to date before rendering
        self.before_draw.emit(delta)
        self.sync()
        self._lift_from_surfaces()

        # -- The hud is drawn on top, and only what is drawn last puts the
        # -- frame on the screen
        hud_drawn = self.hud.update()
        self.renderer.render(self.gfx_scene, self.camera, flush=not hud_drawn)
        if hud_drawn:
            self.hud.render(renderer=self.renderer)

        # -- When animating, keep asking for the next frame
        if self._animating:
            self.canvas.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def _lift_from_surfaces(self) -> None:
        """
        Moves the lines and points on surfaces towards the camera. They shrink
        towards it by as much, so they stay where they are on the screen, and
        only their depth changes. An orthographic camera sees the same however
        near something is, so then they are only moved.

        """
        camera_position = np.asarray(self.camera.world.position)
        towards_camera = -self.navigation.forward() * self.navigation.distance()
        for group, lift in ((self.drawn_edges, EDGE_LIFT), (self.drawn_points, POINT_LIFT)):
            if self.navigation.is_orthographic():
                group.local.scale = 1.0
                group.local.position = towards_camera * lift
            else:
                group.local.scale = 1.0 - lift
                group.local.position = camera_position * lift

    # ------------------------------------------------------------------------------------------------------------------
    def _group_for(self, world_object: Any) -> Any:
        """
        Gives the group something a drawable built goes in, by its render layer.

        Args:
            world_object: The pygfx world object.

        Returns:
            The pygfx group.

        """
        if layers.EDGES <= world_object.render_order < layers.POINT_MARKS:
            return self.drawn_edges
        if layers.POINT_MARKS <= world_object.render_order < layers.XRAY:
            return self.drawn_points
        return self.drawn

    # ------------------------------------------------------------------------------------------------------------------
    def _on_preference_changed(self, preference_id: str) -> None:
        """
        Brings the ground grid or the camera up to date when one of their
        preferences changes.

        Args:
            preference_id: The id of the preference which changed.

        """
        if preference_id == LAG_PREFERENCE:
            self.navigation.apply_lag_preference()
            return

        if preference_id not in GRID_PREFERENCES:
            return

        self._update_grid()

    # ------------------------------------------------------------------------------------------------------------------
    def _update_grid(self) -> None:
        """
        Makes the ground grid look the way the preferences and the display settings
        say.

        """
        apply_grid_preferences(
            grid=self.ground_grid,
            is_shown=bool(self.display_settings.get(key=GRID_VISIBLE_SETTING, default=True)),
        )
        self.request_draw()

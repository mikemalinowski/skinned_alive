"""
The base class and factory for drawables, which are what the viewport uses to
draw items.

The viewport knows nothing about how anything is drawn. For each item it asks
every drawable plugin whether it can bind to that item, and each drawable
declares a slot:

    * Drawables in the same slot compete, and only one fills it. The "body"
      slot (the default) is what an item fundamentally is, so a TransformDraw
      (priority 0) draws anything with a transform until a BoneDraw or a
      MeshDraw (priority 10) says it can do better. Other slots, such as
      "mesh.surface" or "mesh.edges", are named by the drawables which use them.
    * Drawables with no slot (slot = None) are overlays. Every one which can
      bind is drawn, such as a label.

How the viewport chooses which drawable fills a slot, and whether an overlay
is drawn, is described in skinned_alive/viewport/drawables.py.

A drawable can depend on other drawables, as a trait depends on other traits:

    class BoneColoursSurface(skinned_alive.viewport.Drawable):
        identifier = "mesh.bone_colours"
        slot = "mesh.surface"
        required_drawables = ["mesh"]

        def update(self):
            self.drawable("mesh").set_vertex_colours(colours=...)

It only binds when every drawable it requires has bound to the same item in the
same viewport. Drawables are built, connected and updated after the ones they
require, and destroyed before them. When a required drawable is replaced, so is
everything which depends on it. Unknown requirements and cycles are logged, and
the drawables involved never bind.

A drawable is written like this:

    class BoneDraw(skinned_alive.viewport.Drawable):
        identifier = "bone"
        priority = 10
        required_traits = ["bone"]

        def build(self):
            self.joint = gfx.Mesh(...)
            return [self.joint]

        def connect(self):
            self.watch(self.item().trait("transform").world_changed)

        def update(self):
            self.joint.local.matrix = ...

The lifecycle, all driven by the viewport:

    1. can_bind(item, viewport) is asked of every drawable class
    2. The winners are created with (item, viewport)
    3. build() returns the pygfx objects, which the viewport adds to its scene
    4. connect() sets up what to listen to, using watch()
    5. update() is called before a frame is drawn, but only when something it
       watches has changed since the last frame. It is always called once
       after building.
    6. destroy() is called when the item leaves the scene or another drawable
       wins it. Watches are disconnected and the objects removed for you.

How something is drawn can be left to the user. ui() gives a widget for the bar
over the viewport, which changes the display settings of the viewport:

    @classmethod
    def ui(cls, viewport):
        ...

It is only asked for while something in the scene could be drawn this way.
"""
import os
import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import factories

from ... import constants
from ... import preferences
from ..libraries.base import disable_unsupported

if TYPE_CHECKING:
    from ...core.item import Item


# ----------------------------------------------------------------------------------------------------------------------
class DrawableFactory(factories.Factory):
    """
    The factory which finds and loads the drawable plugins.
    """

    instance = None

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        Looks for drawables in the plugins folder next to this file and in the
        folders listed in the plugin environment variable.

        Args:
            *args: Not used.
            **kwargs: Not used.

        """
        super().__init__(
            abstract=Drawable,
            plugin_identifier="identifier",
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
    def as_singular(cls) -> "DrawableFactory":
        """
        Returns the one shared factory, creating it the first time and
        declaring the preferences of its plugins.

        Returns:
            The shared DrawableFactory.

        """
        if cls.instance is None:
            cls.instance = cls()
            preferences.declare_from_factory(factory=cls.instance)
            disable_unsupported(factory=cls.instance)
        return cls.instance


# ----------------------------------------------------------------------------------------------------------------------
class Drawable:
    """
    The base class for drawable plugins. See the top of this module for how to
    write one and the lifecycle the viewport drives.
    """
    identifier = ""

    # -- What the user sees when choosing between the drawables in a slot, and
    # -- the path of its icon
    label = ""
    icon: str | None = None

    # -- Where this comes in the choices and in the viewport bar, lowest first
    order = 100

    # -- Of the drawables in a slot which can bind to an item, and which the
    # -- display settings do not choose between, the highest priority wins
    priority = 0

    # -- Only one drawable fills each slot of an item. The default, "body", is
    # -- what an item fundamentally is. None makes this an overlay, which is
    # -- drawn as well as everything else.
    slot: str | None = "body"

    # -- Whether this can fill its slot (or be drawn, for an overlay) without
    # -- the display settings asking for it by name
    default = True

    # -- The default can_bind is true when the item has all of these
    required_traits: list[str] = []

    # -- The identifiers of drawables which must be bound to the same item, in
    # -- the same viewport, before this one can be. Get them with drawable().
    required_drawables: list[str] = []

    # -- The identifiers of the libraries this uses. Without them it is
    # -- disabled. See skinned_alive/extensions/libraries/base.py.
    required_libraries: list[str] = []

    # -- The preferences this drawable reads, as a list of Preference. See
    # -- skinned_alive.preferences. To follow changes while drawing, watch
    # -- skinned_alive.preferences.Preferences.changed in connect().
    preferences: list = []

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, item: "Item", viewport: Any) -> None:
        """
        Called by the viewport. Only weak references to the item and viewport
        are kept, so a drawable never keeps either alive.

        Args:
            item: The item to draw.
            viewport: The viewport drawing it.

        """
        self._scene_reference = weakref.ref(item.scene())
        self._item_reference = weakref.ref(item)
        self._viewport_reference = weakref.ref(viewport)

        # -- (signal, callback) for everything watched, so it can be undone
        self._watches: list[tuple[Any, Callable]] = []

        # -- Set by the viewport from build()
        self.world_objects: list[Any] = []

        self._dirty = True

    # -- For plugins to implement
    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def can_bind(cls, item: "Item", viewport: Any) -> bool:
        """
        Says whether this drawable can draw the item. The viewport is given
        so that a drawable can depend on how it is set up, such as a display
        mode. Override this for anything more than checking traits.

        Args:
            item: The item to check.
            viewport: The viewport which would draw it.

        Returns:
            True if this drawable can draw the item.

        """
        return item.has_traits(cls.required_traits)

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def ui(cls, viewport: Any) -> Any:
        """
        Builds a widget for the viewport bar, which lets the user change how
        this drawable draws. There is a drawable for every item, so this is for
        the class and not for one of them.

        The widget sets viewport.display_settings, and the drawables follow
        that, as in connect:

            self.watch(self.viewport().display_settings.changed)

        It is asked for while anything in the scene could be drawn by this,
        even if it is hidden or switched off, as the widget may be what switches
        it back on. As with the widget of a tool, it must let go of any signal
        it follows when it is destroyed.

        Args:
            viewport: The viewport to change.

        Returns:
            The QWidget, or None if there is nothing to change.

        """
        return None

    # ------------------------------------------------------------------------------------------------------------------
    def build(self) -> list[Any]:
        """
        Creates and returns the pygfx world objects for this item. They are
        added to the viewport scene as they are, so give them world space
        matrices in update() rather than parenting them to each other.

        Returns:
            The pygfx world objects to add to the scene.

        """
        return []

    # ------------------------------------------------------------------------------------------------------------------
    def connect(self) -> None:
        """
        Sets up what this drawable listens to, using watch(). This is called
        again if the drawable is rebound, so it can follow a change in what it
        depends on, such as the bones of a skin.

        """

    # ------------------------------------------------------------------------------------------------------------------
    def update(self) -> None:
        """
        Brings the world objects up to date with the item. Called before a
        frame is drawn, only when something watched has changed.

        """

    # ------------------------------------------------------------------------------------------------------------------
    def destroy(self) -> None:
        """
        Releases anything which is not cleaned up for you. Watches and world
        objects are already handled.

        """

    # -- For plugins to use
    # ------------------------------------------------------------------------------------------------------------------
    def item(self) -> "Item":
        """
        Gives the item this drawable draws.

        Returns:
            The item, or None if it no longer exists.

        """
        return self._item_reference()

    # ------------------------------------------------------------------------------------------------------------------
    def scene(self) -> Any:
        """
        Gives the scene the drawn item belongs to.

        Returns:
            The scene, or None if it no longer exists.

        """
        return self._scene_reference()

    # ------------------------------------------------------------------------------------------------------------------
    def viewport(self) -> Any:
        """
        Gives the viewport this drawable belongs to.

        Returns:
            The viewport, or None if it no longer exists.

        """
        return self._viewport_reference()

    # ------------------------------------------------------------------------------------------------------------------
    def drawable(self, identifier: str) -> "Drawable | None":
        """
        Gives another drawable bound to the same item in the same viewport.
        Anything in required_drawables is always there, as this drawable could
        not have been bound otherwise.

        Args:
            identifier: The identifier of the drawable to get.

        Returns:
            The drawable, or None if it is not bound or the viewport has gone.

        """
        viewport = self.viewport()
        if viewport is None:
            return None

        return viewport.drawable(item=self.item(), identifier=identifier)

    # ------------------------------------------------------------------------------------------------------------------
    def display_setting(self, key: str, default: Any = None) -> Any:
        """
        Gives a display setting of the viewport, preferring one set for this
        item over one for the whole viewport.

        Args:
            key: The key to look up.
            default: What to give when it has not been set.

        Returns:
            The value, or the default.

        """
        viewport = self.viewport()
        if viewport is None:
            return default

        return viewport.display_settings.get(
            key=key,
            item=self.item(),
            default=default,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def watch(self, signal: Any, callback: Callable | None = None, rebind: bool = False) -> None:
        """
        Listens to a signal. By default this marks the drawable as needing an
        update. Give a callback to do something else first, or rebind=True when
        the change might mean a different drawable should be used, such as a
        skin being added to a mesh.

        Args:
            signal: The signal to listen to.
            callback: Called with whatever the signal passes, before the
                drawable is marked dirty or rebound.
            rebind: When True, the viewport chooses the drawables for the item
                again rather than just updating this one.

        """
        def on_signal(*args: Any, **kwargs: Any) -> None:
            """
            Runs the callback, then marks the drawable dirty or asks for a
            rebind.

            Args:
                *args: Passed on to the callback.
                **kwargs: Passed on to the callback.

            """
            if callback is not None:
                callback(*args, **kwargs)
            if rebind:
                self.request_rebind()
            else:
                self.mark_dirty()

        # -- Signals may only hold a weak reference, so we keep the closure
        signal.connect(on_signal)
        self._watches.append((signal, on_signal))

    # ------------------------------------------------------------------------------------------------------------------
    def mark_dirty(self) -> None:
        """
        Asks for update() to be called before the next frame.

        """
        if self._dirty:
            return

        self._dirty = True

        # -- The viewport may already have gone, in which case there is
        # -- nothing to draw
        viewport = self.viewport()
        if viewport is None:
            return

        viewport.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def request_rebind(self) -> None:
        """
        Asks the viewport to choose the drawables for this item again. If this
        drawable still wins it is kept, connected again and updated.

        """
        viewport = self.viewport()
        if viewport is None:
            return

        viewport.request_rebind(item=self.item())

    # ------------------------------------------------------------------------------------------------------------------
    def is_dirty(self) -> bool:
        """
        Says whether update() needs to be called before the next frame.

        Returns:
            True if something watched has changed since the last update.

        """
        return self._dirty

    # ------------------------------------------------------------------------------------------------------------------
    def set_dirty(self) -> None:
        """
        Marks the drawable as needing an update, without asking for a frame.
        The viewport uses this when it is about to draw anyway, such as after
        connecting a drawable. Plugins want mark_dirty() instead.

        """
        self._dirty = True

    # ------------------------------------------------------------------------------------------------------------------
    def set_clean(self) -> None:
        """
        Marks the drawable as up to date. The viewport calls this after
        update(), so that signals the update itself causes do not ask for
        another.

        """
        self._dirty = False

    # ------------------------------------------------------------------------------------------------------------------
    def unwatch_all(self) -> None:
        """
        Disconnects from every signal given to watch(). The viewport calls this
        before connecting a drawable again and when destroying it.

        """
        for signal, callback in self._watches:
            signal.disconnect(callback)
        self._watches = []


# ----------------------------------------------------------------------------------------------------------------------
def drawable_factory() -> DrawableFactory:
    """
    Gives the shared drawable factory.

    Returns:
        The shared DrawableFactory.

    """
    return DrawableFactory.as_singular()


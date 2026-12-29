"""
The display settings of a viewport: which drawables it should use, as opposed to
how they look, which is up to the preferences.

Each viewport has its own, as viewport.display_settings, so two viewports can
show the same item differently. It is a store of keys and values, where a
value can be set for the whole viewport or for one item, and one set for an
item wins:

    settings = viewport.display_settings
    settings.set(key="mesh.surface", value="mesh.bone_colours")
    settings.set(key="mesh.edges", value="mesh.polygon_edges", item=cube)
    settings.get(key="mesh.edges", item=cube)

These are not preferences. Preferences are shared by the whole application
and saved between sessions. Display settings belong to one viewport and can be
set for a single item. A viewport does not save them, but the viewport bar of
the application remembers those for the whole viewport.

The viewport understands two kinds of key:

    * A slot name, whose value is the identifier of the drawable to fill it
      with, or None to leave it empty.
    * The identifier of an overlay, whose value is True or False.

When one of those changes the viewport chooses the drawables again. Any other
key, such as a focused bone, is for drawables and tools to agree on, and
drawables which read one watch changed themselves.

Nothing here imports pygfx.
"""
import weakref
from typing import TYPE_CHECKING, Any

import signalling

if TYPE_CHECKING:
    from ...core.item import Item


# ----------------------------------------------------------------------------------------------------------------------
class _Unset:
    """
    The type of UNSET, so that it reads well when printed.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __repr__(self) -> str:
        """
        Names the value.

        Returns:
            "UNSET".

        """
        return "UNSET"


# -- Given by get when a key has no value, as None is a value in its own right
UNSET = _Unset()


# ----------------------------------------------------------------------------------------------------------------------
class DisplaySettings:
    """
    Which drawables a viewport should use, for the whole viewport or for
    one item. Unlike preferences they belong to one viewport. See the top of
    this module.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self) -> None:
        """
        Starts with nothing set, so every drawable's default is used.

        """
        # -- Emitted with (key, item) when a value changes. The item is None
        # -- when the change is for the whole viewport.
        self.changed = signalling.Signal()

        self._values: dict[str, Any] = {}

        # -- Values set for one item. The items are held weakly, so an item
        # -- leaving the scene takes its values with it.
        self._item_values: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

    # ------------------------------------------------------------------------------------------------------------------
    def get(self, key: str, item: "Item | None" = None, default: Any = UNSET) -> Any:
        """
        Gives the value of a key, preferring one set for the item over one set
        for the whole viewport.

        Args:
            key: The key to look up.
            item: The item to look it up for, or None for the whole viewport.
            default: What to give when it has not been set.

        Returns:
            The value, or the default if it has not been set.

        """
        if item is not None:
            item_values = self._item_values.get(item, {})
            if key in item_values:
                return item_values[key]

        return self._values.get(key, default)

    # ------------------------------------------------------------------------------------------------------------------
    def values(self) -> dict[str, Any]:
        """
        Gives everything set for the whole viewport, such as to save it.

        Returns:
            A copy, as {key: value}.

        """
        return dict(self._values)

    # ------------------------------------------------------------------------------------------------------------------
    def set(self, key: str, value: Any, item: "Item | None" = None) -> None:
        """
        Sets the value of a key, emitting changed if it is different.

        Args:
            key: The key to set.
            value: The value to give it. None is a value, so to go back to
                the default use unset.
            item: The item to set it for, or None for the whole viewport.

        """
        values = self._values if item is None else self._item_values.setdefault(item, {})
        if key in values and values[key] == value:
            return

        values[key] = value
        self.changed.emit(key, item)

    # ------------------------------------------------------------------------------------------------------------------
    def unset(self, key: str, item: "Item | None" = None) -> None:
        """
        Removes the value of a key, so that the default is used again, emitting
        changed if it had one.

        Args:
            key: The key to remove.
            item: The item to remove it for, or None for the whole viewport.

        """
        values = self._values if item is None else self._item_values.get(item, {})
        if key not in values:
            return

        del values[key]
        self.changed.emit(key, item)

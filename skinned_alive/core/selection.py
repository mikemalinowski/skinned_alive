"""
The selection of a scene. Every scene has one, from scene.selection().

It holds one selection for each selection type, and they are independent of
each other, so selecting bones does not deselect vertices. What a type is,
and which items it can select, comes from the selection type plugins, see
skinned_alive/extensions/selection/base.py.

Each selection is an ordered {item: components}, in the order things were
selected. Types which select whole items, such as "transforms", give None as
the components. Types which select components, such as "vertices", give a
sorted array of ids:

    selection = scene.selection()
    selection.select("transforms", [upper_arm, lower_arm])
    selection.select("vertices", {body: [4, 5, 9]}, modifier=SelectionModifier.ADD)

    selection.get("transforms")      # {upper_arm: None, lower_arm: None}
    selection.get("vertices")        # {body: array([4, 5, 9])}

last_item() gives what the user selected last, whichever type it was in:

    selection.last_item()            # body

select_items() is for what shows whole items, such as a tree of the scene. It
selects them in every type which can hold them, and last_items() reads them back.

Every change is undoable. Items which leave the scene, and components which
no longer exist, are left out of what is given back, so a tool never sees
them.
"""
import enum
import weakref
from typing import Any

import numpy as np
import signalling

from .history import IgnoreUndo, undo_chunk, undoable
from .item import Item
from ..extensions.selectors.base import SelectionType, selection_type_factory
from ..extensions.drawables.base import Drawable

# -- The selection type which holds any item, whatever it is
ANY_ITEM_TYPE = "items"


# ----------------------------------------------------------------------------------------------------------------------
class SelectionModifier(enum.Enum):
    """
    How select() combines what it is given with what is already selected.
    """

    # -- What is given becomes the whole selection
    REPLACE = "replace"

    # -- What is given is selected as well as what already is
    ADD = "add"

    # -- What is given is deselected
    REMOVE = "remove"

    # -- What is given is deselected if it is selected, and selected if not
    TOGGLE = "toggle"


# ----------------------------------------------------------------------------------------------------------------------
class Selection:
    """
    The selections of one scene, one for each selection type. See the top of
    this module for how to use it.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, scene: Any) -> None:
        """
        Created by the scene. Only a weak reference to the scene is kept.

        Args:
            scene: The scene whose items this selects.

        """
        self._scene_reference = weakref.ref(scene)

        # -- {type identifier: {item: components or None}}. Each dict is
        # -- replaced rather than changed in place, as the undo history holds
        # -- the ones it replaced
        self._entries: dict[str, dict[Item, Any]] = {}

        # -- The type identifiers in the order they were changed, the latest
        # -- last. Replaced rather than changed in place, as for the entries.
        self._type_order: tuple[str, ...] = ()

        # -- One instance of each selection type asked about
        self._selection_types: dict[str, SelectionType] = {}

        # -- Emitted with the type identifier whenever what that type gives
        # -- back changes
        self.changed = signalling.Signal()

        # -- An item leaving or coming back changes what a selection holding
        # -- it gives back
        scene.item_added.connect(self._on_scene_item_changed)
        scene.item_removed.connect(self._on_scene_item_changed)

    # -- Reading
    # ------------------------------------------------------------------------------------------------------------------
    def scene(self) -> Any:
        """
        Gives the scene this is the selection of.

        Returns:
            The scene, or None if it no longer exists.

        """
        return self._scene_reference()

    # ------------------------------------------------------------------------------------------------------------------
    def get(self, type_identifier: str) -> dict[Item, Any]:
        """
        Gives the selection of one type, in the order it was selected. Items
        no longer in the scene, and components which no longer exist, are left
        out.

        Args:
            type_identifier: The identifier of the selection type, such as
                "vertices".

        Returns:
            A new {item: components} dict. Components are an array of ids, or
            None for a type which selects whole items.

        """
        selection_type = self._selection_type(type_identifier=type_identifier)

        result = {}
        for item, components in self._entries.get(type_identifier, {}).items():
            if not self._in_scene(item=item):
                continue

            # -- Components may have stopped existing since they were selected,
            # -- such as when the mesh was rebuilt with fewer vertices
            if components is not None:
                components = selection_type.valid_components(item=item, components=components)
                if not len(components):
                    continue
                components = components.copy()

            result[item] = components
        return result

    # ------------------------------------------------------------------------------------------------------------------
    def get_all(self):
        """
        Gives the selected items of every selection type, type by type and in
        the order they were selected within each type.

        Returns:
            The selected items.

        """
        results = []

        for type_identifier in self._entries.keys():
            for item, components in self._entries.get(type_identifier, {}).items():
                results.append(item)
        return results

    # ------------------------------------------------------------------------------------------------------------------
    def items(self, type_identifier: str) -> list[Item]:
        """
        Gives the selected items of one type, in the order they were selected.

        Args:
            type_identifier: The identifier of the selection type.

        Returns:
            The items, the last being the one selected most recently.

        """
        return list(self.get(type_identifier=type_identifier))

    # ------------------------------------------------------------------------------------------------------------------
    def last_item(self) -> Item | None:
        """
        Gives the item the user selected last, whichever type it was selected
        as. It is the last of last_items.

        Returns:
            The item, or None if nothing is selected.

        """
        items = self.last_items()
        return items[-1] if items else None

    # ------------------------------------------------------------------------------------------------------------------
    def last_items(self, include_components: bool = True) -> list[Item]:
        """
        Gives the selected items of the type which was changed last. When that
        type has nothing selected any more, the type changed before it is used,
        and so on.

        Listen to changed to know when to ask again.

        Args:
            include_components: False to pass over types which select parts of
                an item, such as "vertices".

        Returns:
            The items, the last being the one selected most recently.

        """
        type_identifier = self.last_type(include_components=include_components)
        return self.items(type_identifier=type_identifier) if type_identifier else []

    # ------------------------------------------------------------------------------------------------------------------
    def last_type(self, include_components: bool = True) -> str | None:
        """
        Gives the type last_items reads: the one which was changed last, of those
        with something selected. Give it to get for the components as well.

        Args:
            include_components: False to pass over types which select parts of
                an item, such as "vertices".

        Returns:
            The type identifier, or None if nothing is selected.

        """
        for type_identifier in reversed(self._type_order):
            if not include_components and self._selection_type(type_identifier=type_identifier).holds_components:
                continue
            if self.items(type_identifier=type_identifier):
                return type_identifier
        return None

    # -- Changing
    # ------------------------------------------------------------------------------------------------------------------
    def select(
        self,
        type_identifier: str,
        entries: Any,
        modifier: SelectionModifier = SelectionModifier.REPLACE,
    ) -> None:
        """
        Changes the selection of one type, as one undo step. Other types are
        left alone. Items the type cannot select are left out.

        Args:
            type_identifier: The identifier of the selection type.
            entries: An item, a list of items, or an {item: component ids}
                dict. A type which selects components needs the dict, except
                when removing, where an item on its own removes all of it.
            modifier: How to combine entries with what is already selected.

        """
        if not isinstance(modifier, SelectionModifier):
            raise TypeError(f"{modifier!r} is not a SelectionModifier")

        selection_type = self._selection_type(type_identifier=type_identifier)
        given = self._normalise(
            selection_type=selection_type,
            entries=entries,
        )

        if selection_type.holds_components and modifier is not SelectionModifier.REMOVE:
            for item, components in given.items():
                if components is None:
                    raise ValueError(f"Selecting {item!r} as {type_identifier!r} needs component ids")

        # -- Nothing given to add, or to take away, is not a change. This also
        # -- keeps it from counting as the type which was changed last.
        current = self.get(type_identifier=type_identifier)
        combined = self._combine(
            current=current,
            given=given,
            modifier=modifier,
        )
        if (not given or modifier is SelectionModifier.REMOVE) and _entries_equal(first=current, second=combined):
            return

        self._set_entries(
            type_identifier=type_identifier,
            entries=combined,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def select_items(
        self,
        items: list[Item],
        modifier: SelectionModifier = SelectionModifier.REPLACE,
    ) -> None:
        """
        Makes these items the selection of every type which selects whole items,
        as one undo step. Each type takes those it can select, so a bone goes in
        "bones" and "transforms" as well as "items", and a type which can select
        none of them is left with nothing. Types which select components, such
        as "vertices", are left alone.

        Args:
            items: The items, the last being the one which last_item will give.
            modifier: How to combine them with the whole items selected last, which
                last_items gives.

        """
        items = list(
            self._combine(
                current=dict.fromkeys(self.last_items(include_components=False)),
                given=dict.fromkeys(items),
                modifier=modifier,
            ),
        )
        factory = selection_type_factory()
        identifiers = [
            identifier
            for identifier in factory.identifiers()
            if not factory.is_disabled(identifier) and not factory.request(identifier).holds_components
        ]

        # -- The type which takes any item goes last, so that it is the one
        # -- which last_items reads
        identifiers.sort(key=lambda identifier: identifier == ANY_ITEM_TYPE)

        wanted = {
            identifier: self._normalise(
                selection_type=self._selection_type(type_identifier=identifier),
                entries=items,
            )
            for identifier in identifiers
        }

        # -- Selecting the same again is only a change when something else has
        # -- been selected since
        is_latest = self._type_order[-1:] == (ANY_ITEM_TYPE,)
        if (is_latest or not items) and all(
            _entries_equal(first=self.get(type_identifier=identifier), second=entries)
            for identifier, entries in wanted.items()
        ):
            return

        with undo_chunk("Change selection"):
            for identifier, entries in wanted.items():
                self._set_entries(
                    type_identifier=identifier,
                    entries=entries,
                )

    # ------------------------------------------------------------------------------------------------------------------
    def components_from_pick(
        self,
        type_identifier: str,
        item: Item,
        pick_info: dict,
        drawable: Drawable | None,
    ) -> Any:
        """
        Gives the components a pick in the viewport landed on, without selecting
        them.

        Args:
            type_identifier: The identifier of a selection type which selects
                components, such as "vertices".
            item: The item which was picked.
            pick_info: What pygfx's get_pick_info gave for the pick.
            drawable: The drawable which built the picked world object.

        Returns:
            The component ids, or None if the pick was not on any.

        """
        selection_type = self._selection_type(type_identifier=type_identifier)
        if not selection_type.can_select(item):
            return None

        components = selection_type.components_from_pick(
            item=item,
            pick_info=pick_info,
            drawable=drawable,
        )
        return components if components is not None and len(components) else None

    # ------------------------------------------------------------------------------------------------------------------
    def select_from_pick(
        self,
        type_identifier: str,
        item: Item,
        pick_info: dict,
        drawable: Drawable | None,
        modifier: SelectionModifier = SelectionModifier.REPLACE,
    ) -> bool:
        """
        Selects what a pick in the viewport landed on, as the given type. A
        type which selects whole items selects the item. A type which selects
        components asks its plugin which components the pick means.

        Args:
            type_identifier: The identifier of the selection type.
            item: The item which was picked.
            pick_info: What pygfx's get_pick_info gave for the pick.
            drawable: The drawable which built the picked world object.
            modifier: How to combine the pick with what is already selected.

        Returns:
            True if the pick gave something to select, False if it did not, in
            which case nothing changed.

        """
        selection_type = self._selection_type(type_identifier=type_identifier)
        if not selection_type.can_select(item):
            return False

        if not selection_type.holds_components:
            entries = [item]

        else:
            components = self.components_from_pick(
                type_identifier=type_identifier,
                item=item,
                pick_info=pick_info,
                drawable=drawable,
            )
            if components is None:
                return False
            entries = {item: components}

        self.select(
            type_identifier=type_identifier,
            entries=entries,
            modifier=modifier,
        )
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def clear(self, type_identifier: str | None = None) -> None:
        """
        Deselects everything of one type, or of every type, as one undo step.

        Args:
            type_identifier: The identifier of the selection type, or None for
                every type.

        """
        if type_identifier is not None:
            self._selection_type(type_identifier=type_identifier)
            identifiers = [type_identifier]
        else:
            identifiers = list(self._entries)

        with undo_chunk("Clear selection"):
            for identifier in identifiers:
                self._set_entries(
                    type_identifier=identifier,
                    entries={},
                )

    # -- Undoable
    # ------------------------------------------------------------------------------------------------------------------
    @undoable("Change selection")
    def _set_entries(self, type_identifier: str, entries: dict[Item, Any]) -> tuple:
        """
        Replaces the selection of one type, and makes it the type changed last.
        Everything which changes the selection comes through here.

        Selecting the same things again is still a change when another type has
        been changed since, as it changes what last_item gives.

        Args:
            type_identifier: The identifier of the selection type.
            entries: The new {item: components} dict, which is kept, and whose
                arrays are made read only, as redo gives the same ones again.

        Returns:
            A pair of None for the caller and the replaced dict and type order
            as the undo data, or IgnoreUndo when nothing would change.

        """
        is_latest = bool(self._type_order) and self._type_order[-1] == type_identifier
        if is_latest or not entries:
            if _entries_equal(first=self.get(type_identifier=type_identifier), second=entries):
                return None, IgnoreUndo

        # -- The undo history keeps this dict, so nothing may change it
        for components in entries.values():
            if components is not None:
                components.flags.writeable = False

        original_entries = self._entries.get(type_identifier, {})
        original_type_order = self._type_order

        self._entries[type_identifier] = entries
        self._type_order = (
            *(
                identifier
                for identifier in original_type_order
                if identifier != type_identifier
            ),
            type_identifier,
        )
        self.changed.emit(type_identifier)
        return None, (original_entries, original_type_order)

    # ------------------------------------------------------------------------------------------------------------------
    @_set_entries.undoer
    def _undo_set_entries(self, type_identifier: str, entries: dict[Item, Any], undo_data: tuple) -> None:
        """
        Puts back the selection which _set_entries replaced.

        Args:
            type_identifier: The identifier of the selection type.
            entries: The dict which was set.
            undo_data: The dict and type order which it replaced.

        """
        self._entries[type_identifier], self._type_order = undo_data
        self.changed.emit(type_identifier)

    # -- Helpers
    # ------------------------------------------------------------------------------------------------------------------
    def _selection_type(self, type_identifier: str) -> SelectionType:
        """
        Gives the instance of a selection type, creating it the first time.

        Args:
            type_identifier: The identifier of the selection type.

        Returns:
            The SelectionType. A KeyError is raised if there is no such type.

        """
        selection_type = self._selection_types.get(type_identifier)
        if selection_type is not None:
            return selection_type

        selection_type_class = selection_type_factory().request(type_identifier)
        if not selection_type_class or selection_type_factory().is_disabled(type_identifier):
            raise KeyError(
                f"There is no {type_identifier!r} selection type. "
                f"Known types are {selection_type_factory().identifiers()}"
            )

        selection_type = selection_type_class()
        self._selection_types[type_identifier] = selection_type
        return selection_type

    # ------------------------------------------------------------------------------------------------------------------
    def _in_scene(self, item: Item) -> bool:
        """
        Says whether an item is currently in the scene.

        Args:
            item: The item to check.

        Returns:
            True if the scene holds this item.

        """
        scene = self._scene_reference()
        return scene is not None and scene.find_item(item.guid()) is item

    # ------------------------------------------------------------------------------------------------------------------
    def _on_scene_item_changed(self, item: Item) -> None:
        """
        Tells listeners that a selection changed when an item it holds leaves
        the scene or comes back, as that changes what it gives back.

        Args:
            item: The item which left or joined the scene.

        """
        for type_identifier, entries in self._entries.items():
            if item in entries:
                self.changed.emit(type_identifier)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _normalise(selection_type: SelectionType, entries: Any) -> dict[Item, Any]:
        """
        Turns whatever select() was given into an {item: components} dict,
        leaving out items the type cannot select and components which do not
        exist.

        Args:
            selection_type: The selection type being changed.
            entries: An item, a list of items, or an {item: component ids} dict.

        Returns:
            The dict. Components are a sorted array of unique ids, or None for
            a whole item.

        """
        # -- Allow a single item, or a list of items, as well as a dict
        if isinstance(entries, Item):
            entries = [entries]
        if not isinstance(entries, dict):
            entries = dict.fromkeys(entries)

        normalised = {}
        for item, components in entries.items():
            if not selection_type.can_select(item):
                continue

            # -- A type which selects whole items ignores any components given
            if not selection_type.holds_components or components is None:
                normalised[item] = None
                continue

            components = np.unique(np.asarray(components, dtype=np.int64).ravel())
            components = selection_type.valid_components(item=item, components=components)
            if len(components):
                normalised[item] = components

        return normalised

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _combine(current: dict[Item, Any], given: dict[Item, Any], modifier: SelectionModifier) -> dict[Item, Any]:
        """
        Combines what is selected with what select() was given. Items already
        selected keep their place in the order, and new ones go on the end.

        Args:
            current: What is selected now.
            given: What select() was given, already normalised.
            modifier: How to combine them.

        Returns:
            The new {item: components} dict.

        """
        if modifier is SelectionModifier.REPLACE:
            return dict(given)

        combined = dict(current)
        for item, components in given.items():

            # -- Not selected yet, so adding or toggling selects it
            if item not in combined:
                if modifier in (SelectionModifier.ADD, SelectionModifier.TOGGLE):
                    combined[item] = components
                continue

            # -- Whole items: adding changes nothing, removing or toggling
            # -- deselects. A whole item given when removing components
            # -- deselects all of them.
            if components is None or combined[item] is None:
                if modifier in (SelectionModifier.REMOVE, SelectionModifier.TOGGLE):
                    del combined[item]
                continue

            if modifier is SelectionModifier.ADD:
                remaining = np.union1d(combined[item], components)
            elif modifier is SelectionModifier.REMOVE:
                remaining = np.setdiff1d(combined[item], components)
            else:
                remaining = np.setxor1d(combined[item], components)

            # -- An item with no components left is no longer selected
            if len(remaining):
                combined[item] = remaining
            else:
                del combined[item]

        return combined


# ----------------------------------------------------------------------------------------------------------------------
def _entries_equal(first: dict[Item, Any], second: dict[Item, Any]) -> bool:
    """
    Says whether two selections hold the same items, in the same order, with
    the same components.

    Args:
        first: One {item: components} dict.
        second: The other.

    Returns:
        True if they are the same.

    """
    if list(first) != list(second):
        return False

    for item, components in first.items():
        other_components = second[item]
        if components is None or other_components is None:
            if components is not other_components:
                return False
        elif not np.array_equal(components, other_components):
            return False

    return True

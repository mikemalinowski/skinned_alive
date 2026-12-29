"""
How a viewport manages the drawables of its items: which drawables win each
item, the order they are built in, and the record it keeps of them per item.

This is the viewport's side of drawables. The drawables themselves, their base
class and their factory, are in skinned_alive/extensions/viewport/base.py.

An item which is hidden, or is never drawn, has no drawables at all. Its
default trait says so, see is_drawable.

Which drawable fills a slot:

    1. The one the viewport's DisplaySettings names for the slot, if it can bind.
    2. Nothing, if the DisplaySettings sets the slot to None.
    3. Otherwise the highest priority one with default = True which can bind.

An overlay with default = False is only drawn when the DisplaySettings sets its
identifier to True.
"""
import functools
import logging
import weakref
from collections.abc import Callable
from typing import Any

from .. import constants
from ..core.item import Item
from ..extensions.drawables.base import Drawable, drawable_factory
from ..extensions.drawables.display_settings import UNSET

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------------------------------------------------
class ItemDrawables:
    """
    The drawables bound to one item, and the callbacks the viewport has on it
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, item: Item) -> None:
        """
        Starts with no drawables and no callbacks.

        Args:
            item: The item these drawables are for. It is held weakly, as the
                viewport already keeps it.

        """
        self.item = weakref.ref(item)

        # -- By identifier, ordered so that every drawable comes after the
        # -- drawables it requires
        self.drawables: dict[str, Drawable] = {}
        self.watches: list[tuple[Any, Callable]] = []


# ----------------------------------------------------------------------------------------------------------------------
@functools.cache
def dependency_depths(drawable_classes: tuple[type[Drawable], ...]) -> dict[type[Drawable], int]:
    """
    Works out how deep in the chain of required drawables each drawable is. A
    drawable which requires nothing is at depth 0, and anything else is one
    deeper than the deepest drawable it requires.

    Drawables which require one that does not exist, or which require each
    other in a cycle, or which require one of those, are left out and logged.
    The answer is cached for each set of drawables, so each problem is only
    logged once.

    Args:
        drawable_classes: Every drawable class there is, as a tuple so that it
            can be cached.

    Returns:
        The depth of every drawable class which can ever be bound.

    """
    by_identifier = {
        drawable_class.identifier: drawable_class
        for drawable_class in drawable_classes
    }

    # -- Leave out anything which requires a drawable that does not exist
    requirements: dict[type[Drawable], set[type[Drawable]]] = {}
    for drawable_class in drawable_classes:
        missing = [
            identifier
            for identifier in drawable_class.required_drawables
            if identifier not in by_identifier
        ]
        if missing:
            log.error(f"{drawable_class.__name__} requires drawables which do not exist: {missing}")
            continue

        requirements[drawable_class] = {
            by_identifier[identifier]
            for identifier in drawable_class.required_drawables
        }

    # -- Each depth is everything whose requirements all have a depth already
    depths: dict[type[Drawable], int] = {}
    depth = 0
    while ready := [
        drawable_class
        for drawable_class, required in requirements.items()
        if required.issubset(depths)
    ]:
        for drawable_class in ready:
            depths[drawable_class] = depth
            del requirements[drawable_class]
        depth += 1

    # -- Whatever is left requires each other in a cycle, or requires one
    # -- which was left out
    if requirements:
        names = ", ".join(
            sorted(
                drawable_class.identifier
                for drawable_class in requirements
            )
        )
        log.error(f"These drawables require each other in a cycle, or require one which cannot be drawn: {names}")

    return depths


# ----------------------------------------------------------------------------------------------------------------------
def resolve_drawables(item: "Item", viewport: Any) -> list[type[Drawable]]:
    """

    There can be multiple drawables for an item providing each drawable takes
    a different slot. However, when there are multiple drawables available
    which occupy the same slot then we need to determine which drawable takes
    precedence (i.e, what the DisplaySettings asks for, otherwise the highest
    priority).

    This function runs through all the valid drawables, determining the most
    valid drawable for any given slot and ordering the drawables by their dependency
    order.

    Note: Overlays with not slot defined (i.e, slot=None) are considered overlays
    and will always be drawn when valid.

    An item which is hidden or is never drawn is given no drawables, overlays
    included.

    Args:
        item: The item to draw.
        viewport: The viewport which will draw it. Its display_settings attribute, if it
            has one, says which drawables to use.

    Returns:
        The drawable classes, ordered so that every drawable comes after the
        drawables it requires.

    """
    if not item.trait(constants.DEFAULT_TRAIT).is_drawable():
        return []

    display_settings = getattr(viewport, "display_settings", None)

    chosen: dict[str, type[Drawable]] = {}
    for (kind, name), members in _bindable_groups(item=item, viewport=viewport):

        # -- A drawable can only be used when everything it requires was chosen
        eligible = [
            member
            for member in members
            if all(
                identifier in chosen
                for identifier in member.required_drawables
            )
        ]
        if not eligible:
            continue

        if kind == "overlay":
            wanted = _is_overlay_wanted(
                drawable_class=eligible[0],
                item=item,
                display_settings=display_settings,
            )
            winner = eligible[0] if wanted else None
        else:
            winner = drawable_for_slot(
                slot=name,
                eligible=eligible,
                item=item,
                display_settings=display_settings,
            )

        if winner is not None:
            chosen[winner.identifier] = winner

    return list(chosen.values())


# ----------------------------------------------------------------------------------------------------------------------
def available_drawables(item: "Item", viewport: Any) -> list[type[Drawable]]:
    """
    Finds every drawable the item could be drawn with if the display settings
    asked for it. An item which is hidden counts, as it could be shown again.

    The "body" slot is what an item is rather than a choice, so only the one
    which fills it is given. Otherwise a bone could be drawn as a transform.

    Args:
        item: The item to look at.
        viewport: The viewport which would draw it.

    Returns:
        The drawable classes, each after the ones it requires.

    """
    if item.trait(constants.DEFAULT_TRAIT).is_never_drawn():
        return []

    available: dict[str, type[Drawable]] = {}
    for (kind, name), members in _bindable_groups(item=item, viewport=viewport):
        eligible = [
            member
            for member in members
            if available.keys() >= set(member.required_drawables)
        ]
        if (kind, name) == ("slot", Drawable.slot):
            winner = drawable_for_slot(
                slot=name,
                eligible=eligible,
                item=item,
                display_settings=getattr(viewport, "display_settings", None),
            )
            eligible = [winner] if winner is not None else []

        for member in eligible:
            available[member.identifier] = member
    return list(available.values())


# ----------------------------------------------------------------------------------------------------------------------
def _bindable_groups(item: "Item", viewport: Any) -> list[tuple[tuple[str, str], list[type[Drawable]]]]:
    """
    Finds the drawables which can bind to an item, grouped by what they compete
    for.

    Args:
        item: The item to draw.
        viewport: The viewport which will draw it.

    Returns:
        [((kind, name), drawable classes)], where the kind is "slot" or
        "overlay". Each group is after those with what it requires.

    """
    drawable_classes = tuple(drawable_factory().plugins())
    depths = dependency_depths(drawable_classes=drawable_classes)

    # -- Find every drawable which could draw the item. A broken plugin must
    # -- not stop everything else from being drawn.
    groups: dict[tuple[str, str], list[type[Drawable]]] = {}
    for drawable_class in drawable_classes:
        if drawable_class not in depths:
            continue

        try:
            if not drawable_class.can_bind(item, viewport):
                continue
        except Exception:
            log.exception(f"{drawable_class.__name__}.can_bind failed for {item!r}")
            continue

        # -- A slot is decided as a whole, and each overlay on its own
        if drawable_class.slot is None:
            key = ("overlay", drawable_class.identifier)
        else:
            key = ("slot", drawable_class.slot)
        groups.setdefault(key, []).append(drawable_class)

    # -- Decide the groups in order of depth, so that whatever a drawable
    # -- requires has been decided before it is. Ties are broken by name, so
    # -- the result is the same every run.
    return sorted(
        groups.items(),
        key=lambda pair: (_deepest_dependency_depth(members=pair[1], depths=depths), pair[0]),
    )


# ----------------------------------------------------------------------------------------------------------------------
def _deepest_dependency_depth(members: list[type[Drawable]], depths: dict[type[Drawable], int]) -> int:
    """
    Gives the depth at which a slot or overlay can be decided: that of its
    deepest member.

    Args:
        members: The drawables in the slot, or the one overlay.
        depths: The depths from dependency_depths.

    Returns:
        The deepest depth of the members.

    """
    return max(
        depths[member]
        for member in members
    )


# ----------------------------------------------------------------------------------------------------------------------
def drawable_for_slot(
        slot: str,
        eligible: list[type[Drawable]],
        item: "Item | None",
        display_settings: Any,
) -> type[Drawable] | None:
    """
    Chooses which drawable fills a slot: the one the display settings name, or
    nothing if it sets the slot to None, or else the highest priority default.

    Args:
        slot: The name of the slot.
        eligible: The drawables in the slot which could be used.
        item: The item being drawn, for display settings made for it alone, or
            None for those of the whole viewport.
        display_settings: The DisplaySettings of the viewport, or None.

    Returns:
        The drawable to use, or None to leave the slot empty.

    """
    choice = UNSET if display_settings is None else display_settings.get(key=slot, item=item)
    if choice is None:
        return None

    # -- A drawable asked for by name wins, if it can be used here. If it
    # -- cannot, such as bone colours on a mesh without a skin, the default is
    # -- used instead.
    for drawable_class in eligible:
        if drawable_class.identifier == choice:
            return drawable_class

    defaults = sorted(
        (
            drawable_class
            for drawable_class in eligible
            if drawable_class.default
        ),
        key=lambda drawable_class: (-drawable_class.priority, drawable_class.identifier),
    )
    return defaults[0] if defaults else None


# ----------------------------------------------------------------------------------------------------------------------
def _is_overlay_wanted(drawable_class: type[Drawable], item: "Item", display_settings: Any) -> bool:
    """
    Says whether an overlay should be drawn: as the display settings say, or
    else as the overlay's default says.

    Args:
        drawable_class: The overlay.
        item: The item being drawn, for display settings made for it alone.
        display_settings: The DisplaySettings of the viewport, or None.

    Returns:
        True if the overlay should be drawn.

    """
    choice = UNSET if display_settings is None else display_settings.get(key=drawable_class.identifier, item=item)
    if choice is UNSET:
        return drawable_class.default
    return bool(choice)

"""
The base class and factory for selection types.

A scene keeps one selection for each selection type, and they are independent
of each other: selecting bones changes the "transforms" selection and leaves
the "vertices" selection alone. Tools ask for the selection of the type they
work on:

    for mesh, vertex_ids in scene.selection().get("vertices").items():
        ...

Nothing outside the plugins knows what a type is. A selection type says which
items it can select, whether it selects whole items or components of them
(such as vertices), and how a pick in the viewport becomes something to
select. It is written like this:

    class VertexSelection(skinned_alive.SelectionType):
        identifier = "vertices"
        required_traits = ["mesh"]
        holds_components = True

        def valid_components(self, item, components):
            return components[components < item.trait("mesh").vertex_count()]

The selection itself, and how it is changed and undone, is in
skinned_alive/core/selection.py.
"""
import os
from typing import Any

import factories
import numpy as np
from numpy.typing import NDArray

from ... import constants
from ... import preferences
from ..drawables.base import Drawable
from ..libraries.base import disable_unsupported


# ----------------------------------------------------------------------------------------------------------------------
class SelectionTypeFactory(factories.Factory):
    """
    The factory which finds every SelectionType plugin, both in the plugins
    folder next to this file and in the folders given by the plugin
    environment variable. Use as_singular (or selection_type_factory) to get
    the shared instance.
    """
    instance = None

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args, **kwargs):
        """
        Sets up the factory to look for SelectionType plugins, identified by
        their identifier attribute. When two share an identifier, the one with
        the highest priority is used.

        Args:
            *args: Not used.
            **kwargs: Not used.

        """
        super().__init__(
            abstract=SelectionType,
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
    def as_singular(cls):
        """
        Returns the shared factory, creating it the first time this is called.
        When it is created, the preferences of every selection type it found
        are declared.

        Returns:
            The SelectionTypeFactory instance.

        """
        if cls.instance is None:
            cls.instance = cls()
            preferences.declare_from_factory(factory=cls.instance)
            disable_unsupported(factory=cls.instance)
        return cls.instance


# ----------------------------------------------------------------------------------------------------------------------
class SelectionType:
    """
    The base class for every selection type. See the top of this module for
    how to write one.

    A selection type holds no state. The scene's selection creates one of
    each type it is asked about and keeps it.
    """
    identifier = ""

    # -- To replace a built in selection type, use the same identifier and a
    # -- higher priority
    priority = 0

    # -- The default can_select is true when the item has all of these
    required_traits: list[str] = []

    # -- False selects whole items, such as transforms. True selects
    # -- components of items, such as vertices, given as integer ids.
    holds_components = False

    # -- The identifiers of the libraries this uses. Without them it is
    # -- disabled. See skinned_alive/extensions/libraries/base.py.
    required_libraries: list[str] = []

    # -- The preferences this selection type reads, as a list of Preference.
    # -- See skinned_alive.preferences.
    preferences: list = []

    # ------------------------------------------------------------------------------------------------------------------
    def can_select(self, item: Any) -> bool:
        """
        Says whether this type can select the item. Items it cannot select are
        left out when selecting. Override this for anything more than checking
        traits.

        Args:
            item: The item to check.

        Returns:
            True if the item can be selected as this type.

        """
        return item.has_traits(self.required_traits)

    # ------------------------------------------------------------------------------------------------------------------
    def valid_components(self, item: Any, components: NDArray[np.int64]) -> NDArray[np.int64]:
        """
        Removes the components which no longer exist on the item, such as
        vertex ids beyond the end of a mesh after its topology changed. This
        is asked when selecting and whenever the selection is read, so a
        selection never gives out ids which do not exist. Only used when
        holds_components is True.

        Args:
            item: The item the components belong to.
            components: The sorted, unique component ids.

        Returns:
            The ids which are still valid.

        """
        return components

    # ------------------------------------------------------------------------------------------------------------------
    def components_from_pick(self, item: Any, pick_info: dict, drawable: Drawable | None) -> list[int] | None:
        """
        Turns a pick in the viewport into the components to select, such as
        the vertex nearest to where a mesh was clicked. Only used when
        holds_components is True. A type which selects whole items selects
        the picked item and never needs this.

        Args:
            item: The item which was picked, which can_select has accepted.
            pick_info: What pygfx's get_pick_info gave for the pick.
            drawable: The drawable which built the picked world object.

        Returns:
            The component ids to select, or None if the pick gives nothing to
            select.

        """
        return None


# ----------------------------------------------------------------------------------------------------------------------
def selection_type_factory():
    """
    Returns the shared factory of selection types.

    Returns:
        The SelectionTypeFactory instance.

    """
    return SelectionTypeFactory.as_singular()

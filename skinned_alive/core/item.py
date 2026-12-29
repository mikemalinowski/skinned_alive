import weakref

import signalling

from .history import undo_chunk


# ----------------------------------------------------------------------------------------------------------------------
class Item:
    """
    The base class for all things used within a scene
    """
    item_type = "Item"

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, scene, guid: str | None = None):
        """
        Creates an item with no traits bound to it.

        """
        # -- Store a reference to the scene we belong to
        self._scene = scene
        self._guid = guid

        # -- Cycle our trait library and bind any traits which state
        # -- that they can bind to an mobject of this type.
        self._traits = []

        # -- Signals
        self.deleted = signalling.Signal()

        # -- Emitted when a trait is bound to this item, so that anything which
        # -- depends on which traits an item has (such as the viewport) can
        # -- look at it again
        self.traits_changed = signalling.Signal()

    # ------------------------------------------------------------------------------------------------------------------
    def scene(self):
        """
        Returns the scene this item belongs to.

        """
        return self._scene

    # ------------------------------------------------------------------------------------------------------------------
    def trait(self, identifier):
        """
        Returns the trait bound to this item with the given identifier.

        Args:
            identifier: The identifier of the trait.

        Returns:
            The bound trait. A KeyError is raised if there is not one.

        """
        for bound_trait in self._traits:
            if bound_trait.identifier == identifier:
                return bound_trait
        raise KeyError(identifier)

    # ------------------------------------------------------------------------------------------------------------------
    def has_trait(self, identifier):
        """
        Returns True if this item has a trait with the given identifier.

        Args:
            identifier: The identifier of the trait.

        Returns:
            True if the trait is bound, False otherwise.

        """
        try:
            self.trait(identifier=identifier)
            return True
        except KeyError:
            return False

    # ------------------------------------------------------------------------------------------------------------------
    def has_traits(self, identifiers):
        """
        Returns True if this item has every one of the given traits.

        Args:
            identifiers: The identifiers of the traits.

        Returns:
            True if every trait is bound, False otherwise.

        """
        return all(
            self.has_trait(identifier=identifier)
            for identifier in identifiers
        )

    # ------------------------------------------------------------------------------------------------------------------
    def bind(self, trait):
        """
        Binds a trait to this item, unless a trait with the same identifier is
        already bound, and emits traits_changed.

        Args:
            trait: The trait instance to bind.

        """
        bound_traits = [
            assigned_trait.identifier
            for assigned_trait in self._traits
        ]

        if trait.identifier in bound_traits:
            return

        self._traits.append(trait)

        # -- Sort the traits by priority
        self._traits = sorted(self._traits, key=lambda trait: trait.priority)
        self.traits_changed.emit(self)

    # ------------------------------------------------------------------------------------------------------------------
    def __getattr__(self, name: str):
        """
        Looks up attributes which the item does not have on its traits, so the
        methods of every bound trait can be called on the item directly.

        Anything defined on the ItemTrait base class is never looked up. Every
        trait has those, so asking the item would only reach whichever trait
        happens to have the highest priority. They must be called on a trait,
        such as item.trait("default").parameter("name").

        Args:
            name: The name of the attribute.

        Returns:
            The attribute from the highest priority trait which has it.

        """
        # -- Imported here, as core is loaded before the extensions
        from ..extensions.traits.base import ItemTrait

        if hasattr(ItemTrait, name):
            raise AttributeError(f"{name} belongs to each trait, so call it on a trait rather than the item")

        # -- Iterate traits in reverse so that the highest-priority trait
        # -- wins when multiple traits define the same attribute.
        for trait in reversed(self._traits):
            try:
                return getattr(trait, name)
            except AttributeError:
                pass
        raise AttributeError(f"{name} is not part of {type(self).__name__}")

    # ------------------------------------------------------------------------------------------------------------------
    def __repr__(self) -> str:
        """
        This will build up a string which shows the name of this object
        along with all the traits that make it up.

        Returns:
            The representation, such as <name [DefaultTrait, ...]>.

        """
        # -- Use the name if there is one, otherwise the item type. An item which
        # -- is still being made may not have its default trait yet
        string = "<"
        if hasattr(self, "name") and self.name():
            string += self.name()

        else:
            string += self.item_type

        # -- List the trait classes, dropping the last ", "
        string += " ["
        for trait in self._traits:
            string += f"{trait.__class__.__name__}, "

        return string[:-2] + "]>"

    # ------------------------------------------------------------------------------------------------------------------
    def traits(self):
        """
        Returns the traits bound to this item, lowest priority first.

        """
        return self._traits

    # ------------------------------------------------------------------------------------------------------------------
    def assigned_traits(self) -> list[str]:
        """
        This will return a list of the traits assigned to this item.

        Returns:
            The class names of the bound traits.

        """
        return [
            trait.identifier
            for trait in self._traits
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def print_methods(self) -> None:
        """
        This is a help function which will log all the functions from all the
        traits bound to this object, leaving out those which can only be
        called on a trait.

        """
        # -- Imported here, as core is loaded before the extensions
        from ..extensions.traits.base import ItemTrait

        # -- Gather the public callables of every trait, without duplicates
        seen = set()
        for trait in self._traits:
            for name in dir(trait):
                if name.startswith("_"):
                    continue
                if hasattr(ItemTrait, name):
                    continue
                if not callable(getattr(trait, name, None)):
                    continue
                seen.add(name)

        for name in sorted(seen):
            print(name)

    # ------------------------------------------------------------------------------------------------------------------
    @undo_chunk("Delete")
    def delete(self):
        """
        Takes the item out of the scene and emits deleted, recorded as one undo
        step. Everything below it in the hierarchy is deleted with it. Nothing
        happens if the item is no longer in the scene.

        """
        # -- When a parent and its child are both deleted, the child has already
        # -- gone with its parent
        if self.scene().find_item(guid=self.guid()) is not self:
            return

        # -- Ask the scene to remove us. This is undoable, so undoing the delete
        # -- puts us back in the scene
        self.scene().remove_item(self)

        # -- Whatever listens to deleted records its own undo, such as a skin
        # -- removing the bone, and this keeps it all as one step
        self.deleted.emit(self)

    # ------------------------------------------------------------------------------------------------------------------
    def guid(self) -> str:
        """
        Returns the guid assigned to the this item.

        """
        return self._guid

    # ------------------------------------------------------------------------------------------------------------------
    def set_guid(self, guid):
        """
        Warning, this should be used with caution, as items may reference through guids.

        The scene owns the guids, so it checks that no other item has this one
        and keeps its registry in step.

        """
        self.scene().set_item_guid(item=self, guid=guid)
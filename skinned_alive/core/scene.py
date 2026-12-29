import signalling

from . import guids
from .camera_view import CameraView
from .item import Item
from .history import undoable, IgnoreUndo
from .selection import Selection
from .. import constants
from ..extensions.traits.base import trait_factory


# ----------------------------------------------------------------------------------------------------------------------
class Scene:
    """
    A scene is a container of items. Every item belongs to exactly one scene,
    and the scene holds the only registry of them, keyed by guid.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self):
        """
        Creates an empty scene.

        """
        # -- We store a reference to every item we add witin the scene
        self._registry: dict[str, Item] = dict()

        # -- Emitted with the item once it has joined the scene, with all of
        # -- its traits bound, and when an undo brings a removed item back
        self.item_added = signalling.Signal()

        # -- Emitted with the item once it has left the scene
        self.item_removed = signalling.Signal()

        # -- What is selected in this scene, one selection per selection type
        self._selection = Selection(scene=self)

        # -- Where it was looked at from when it was last saved, if it ever was
        self._camera_view: CameraView | None = None

    # ------------------------------------------------------------------------------------------------------------------
    def camera_view(self) -> CameraView | None:
        """
        Gives where the scene was looked at from when it was last saved. It does not
        follow the camera of a viewport in between.

        Returns:
            The view, or None if the scene has none.

        """
        return self._camera_view

    # ------------------------------------------------------------------------------------------------------------------
    def set_camera_view(self, camera_view: CameraView | None) -> None:
        """
        Sets where the scene is to be looked at from the next time it is opened.
        This is not a change to the scene, so it can not be undone.

        Args:
            camera_view: The view, or None to see everything in the scene.

        """
        self._camera_view = camera_view

    # ------------------------------------------------------------------------------------------------------------------
    def selection(self) -> Selection:
        """
        Gives the selection of this scene, which holds one selection for each
        selection type, such as "transforms" or "vertices".

        Returns:
            The Selection.

        """
        return self._selection

    # ------------------------------------------------------------------------------------------------------------------
    @undoable("Add item")
    def add_item(self, trait_types, guid: str | None = None):
        """
        Creates a new item and binds the default trait to it, followed by the
        given traits along with any traits those require. Undoing takes the
        item back out of the scene, and redoing puts the same item back.

        Args:
            trait_types: A trait identifier, or a list of trait identifiers.
            guid: The guid to give the item, in the format of guids.make_guid.
                A new one is made if not given.

        Returns:
            The new Item for the caller, and the item as the undo data.

        """
        # -- Allow a single identifier to be given rather than a list
        if isinstance(trait_types, str):
            trait_types = [trait_types]

        # -- Resolve the guid for this item
        guid = guid or guids.make_guid()

        if not guids.is_guid(guid):
            raise ValueError(f"{guid!r} is not a valid item guid")

        if guid in self._registry:
            raise ValueError(f"An item with guid {guid} already exists")

        item = Item(
            scene=self,
            guid=guid,
        )

        # -- Store the item in the registry before binding, so that traits can
        # -- reach the scene (and the rest of its items) while they are made
        self._registry[guid] = item

        try:
            # -- Every item has the default trait, and it comes first so that the
            # -- others can use it while they are made
            for trait_type in [constants.DEFAULT_TRAIT, *trait_types]:
                self._bind(item=item, trait_identifier=trait_type)

        except Exception:
            # -- A trait refused to bind, so the item never joins the scene
            self._registry.pop(guid, None)
            raise

        self.item_added.emit(item)
        return item, item

    # ------------------------------------------------------------------------------------------------------------------
    @add_item.undoer
    def _undo_add_item(self, trait_types, guid=None, undo_data=None):
        """
        Takes the added item back out of the scene.

        Args:
            trait_types: The trait identifiers which were given to add_item.
            guid: The guid which was given to add_item.
            undo_data: The item which was added.

        """
        if self._registry.get(undo_data.guid()) is not undo_data:
            return

        del self._registry[undo_data.guid()]
        self.item_removed.emit(undo_data)

    # ------------------------------------------------------------------------------------------------------------------
    @add_item.redoer
    def _redo_add_item(self, trait_types, guid=None, undo_data=None):
        """
        Puts the same item back into the scene, rather than making a new one, so
        that anything which still refers to it stays valid.

        Args:
            trait_types: The trait identifiers which were given to add_item.
            guid: The guid which was given to add_item.
            undo_data: The item which was added.

        Returns:
            None, to keep the current undo data.

        """
        self._registry[undo_data.guid()] = undo_data
        self.item_added.emit(undo_data)
        return None

    # ------------------------------------------------------------------------------------------------------------------
    @undoable("Remove item")
    def remove_item(self, item: Item | str):
        """
        Takes an item out of the scene. Nothing happens if it is not in it.

        Args:
            item: The item, or its guid.

        """
        guid = item.guid() if isinstance(item, Item) else item

        removed = self._registry.pop(guid, None)
        if removed is None:
            return None, IgnoreUndo

        self.item_removed.emit(removed)
        return None, removed

    # ------------------------------------------------------------------------------------------------------------------
    @remove_item.undoer
    def _undo_remove_item(self, item, undo_data):
        """
        Puts the removed item back into the scene under its guid.

        Args:
            item: The item or guid which was given to remove_item.
            undo_data: The item which was removed.

        """
        self._registry[undo_data.guid()] = undo_data
        self.item_added.emit(undo_data)

    # ------------------------------------------------------------------------------------------------------------------
    def find_item(self, guid: str) -> "Item | None":
        """
        Returns the item with the given guid, or None if the scene has none.

        """
        return self._registry.get(guid)

    # ------------------------------------------------------------------------------------------------------------------
    def all_items(self) -> list[Item]:
        """
        Returns every item in the scene, in the order they were added.

        """
        return list(self._registry.values())

    # ------------------------------------------------------------------------------------------------------------------
    def all_with_trait(self, trait_type: str) -> list[Item]:
        """
        Returns every item in the scene which has the given trait, in the
        order they were added.

        Args:
            trait_type: The identifier of the trait, such as "skin".

        Returns:
            The matching items.

        """
        return [
            item
            for item in self._registry.values()
            if item.has_trait(trait_type)
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def items_with_traits(self, traits) -> list[Item]:
        """
        Returns every item in the scene which has all of the given traits.

        Args:
            traits: A trait identifier, or a list of them.

        Returns:
            The matching items, in the order they were added.

        """
        if isinstance(traits, str):
            traits = [traits]

        return [
            item
            for item in self._registry.values()
            if item.has_traits(identifiers=traits)
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def root_items(self) -> list[Item]:
        """
        Returns every item in the scene which has no parent. Items which are
        not hierarchical are roots.

        """
        return [
            item
            for item in self._registry.values()
            if not item.has_trait("hierarchical") or item.parent() is None
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def describe(self) -> None:
        """
        Prints an ascii tree of every hierarchy in the scene, one per root item.

        """
        for item in self.root_items():
            if item.has_trait("hierarchical"):
                item.describe()
            else:
                print(repr(item))

    # ------------------------------------------------------------------------------------------------------------------
    def set_item_guid(self, item: Item, guid: str) -> None:
        """
        Gives an item a new guid. Use with caution, as items may refer to one
        another by guid.

        Args:
            item: The item to change, which must be in this scene.
            guid: The new guid, which no other item in the scene may have.

        """
        if guid == item.guid():
            return

        if not guids.is_guid(guid):
            raise ValueError(f"{guid!r} is not a valid item guid")

        if self._registry.get(item.guid()) is not item:
            raise ValueError(f"{item} is not in this scene")

        if guid in self._registry:
            raise ValueError(f"An item with guid {guid} already exists")

        del self._registry[item.guid()]
        item._guid = guid
        self._registry[guid] = item

    # ------------------------------------------------------------------------------------------------------------------
    def _bind(self, item, trait_identifier):
        """
        Binds a trait to an item, binding the traits it requires first.

        Args:
            item: The item to bind the trait to.
            trait_identifier: The identifier of the trait to bind.

        """
        # -- Bind the required traits first, so they are there when this trait
        # -- is made
        trait = trait_factory().request(trait_identifier)

        if not trait:
            raise Exception(f"Trait {trait_identifier} not found in factory. {trait_factory().identifiers()}")

        # -- request also gives plugins which are disabled
        if trait_factory().is_disabled(trait_identifier):
            raise Exception(f"Trait {trait_identifier} is disabled, as a library it needs was not found")

        for required_trait_identifier in trait.required_traits:
            self._bind(item=item, trait_identifier=required_trait_identifier)

        item.bind(trait(item))

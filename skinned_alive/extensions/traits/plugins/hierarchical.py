import functools

import signalling

import skinned_alive
from skinned_alive import constants


# ----------------------------------------------------------------------------------------------------------------------
class HierarchicalTrait(skinned_alive.ItemTrait):
    """
    Gives an item a parent and children, so that items can be arranged in a tree.
    Deleting an item deletes everything below it.

    A trait which looks after the hierarchy of its own item can lock it, so that
    the user can not change it from any panel or menu. Locks are only for what the
    user does: set_parent and the like always work. They are not saved, as the
    traits which want them ask again whenever the item is made.
    """

    identifier = 'hierarchical'

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args, **kwargs):
        """
        Creates the trait with no parent and no children.

        Args:
            *args: Passed on to ItemTrait.
            **kwargs: Passed on to ItemTrait.

        """
        super(HierarchicalTrait, self).__init__(*args, **kwargs)

        self._parent = None
        self._children = []

        self._parent_locked = False
        self._children_locked = False

        # -- Emitted when this item is given a different parent. It is not
        # -- emitted when children are added or removed, changed covers those.
        self.parent_changed = signalling.WeakSignal()

        # -- Emitted with the child when an item is added anywhere below this
        # -- one, not only directly below it. Adding a branch emits once, for
        # -- the item at the top of the branch.
        self.child_added = signalling.WeakSignal()

        self.item().deleted.connect(self._on_deleted)

    # ------------------------------------------------------------------------------------------------------------------
    def parent(self):
        """
        Returns the parent of this item.

        Returns:
            The parent item, or None if this item has no parent.

        """
        return self._parent

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set parent")
    def set_parent(self, parent, retain_worldspace_transform=True):
        """
        Moves this item under a different parent, keeping the children lists of
        the old and new parents in step.

        Args:
            parent: The new parent item, or None to give this item no parent.
            retain_worldspace_transform: If True, an item with a transform stays
                where it is in the world, by changing its base layer. If False
                its layers are left alone, so it moves along with the change of
                parent. See TransformTrait.retain_world_matrix.

        """
        if parent is self._parent:
            return

        # -- Read this while the item is still under its previous parent
        transform = None
        if retain_worldspace_transform and self.item().has_trait("transform"):
            transform = self.item().trait("transform")
            previous_parent_matrix = transform.parent_world_matrix()

        previous_parent = self._parent
        self._set_parent_reference(parent=parent)

        # -- Do this before the children lists change, so that whatever listens
        # -- to child_added finds the item where it will stay
        if transform is not None:
            transform.retain_world_matrix(previous_parent_matrix=previous_parent_matrix)

        # -- Keep the children lists of both parents in step with this
        if previous_parent is not None:
            previous_parent.remove_child(child=self.item())

        if parent is not None:
            parent.add_child(child=self.item())

    # ------------------------------------------------------------------------------------------------------------------
    def children(self, recursive=False):
        """
        Returns the children of this item.

        Args:
            recursive: If True, every item below this one is returned rather than
                only the immediate children.

        Returns:
            A list of child items. When not recursive this is the list held by
            the trait, so it must not be changed.

        """
        # -- If we dont need to deal with recursion then we can just
        # -- return the immediate children
        if not recursive:
            return self._children

        results = self._children[:]

        for child in self._children:
            results.extend(child.children(recursive=True))

        return results

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Add child")
    def add_child(self, child, retain_worldspace_transform=False):
        """
        Adds an item as the last child of this one, and makes this item its
        parent. Adding an item which is already a child only makes sure its
        parent is set.

        Args:
            child: The item to add.
            retain_worldspace_transform: As for set_parent, but False unless
                asked for. This is what builds a hierarchy, where the transform
                of the child is usually already relative to this item.

        """
        is_new = child not in self._children
        if is_new:
            self._insert_child(
                index=len(self._children),
                child=child,
            )

        # -- Make sure the child knows who its parent is
        if callable(getattr(child, "set_parent", None)) and child.parent() is not self.item():
            child.set_parent(
                parent=self.item(),
                retain_worldspace_transform=retain_worldspace_transform,
            )

        # -- Emit this last, when the parent and child both know each other.
        # -- Anything the listeners change is part of the same undo step.
        if is_new:
            self._emit_child_added(child=child)

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Remove child")
    def remove_child(self, child, retain_worldspace_transform=False):
        """
        Removes an item from the children of this one, and clears its parent if
        it is still this item. Items which are not children are ignored.

        Args:
            child: The item to remove.
            retain_worldspace_transform: As for add_child.

        """
        if child not in self._children:
            return

        self._remove_child_at(index=self._children.index(child))

        # -- Make sure the child no longer thinks this is its parent
        if callable(getattr(child, "parent", None)) and child.parent() is self.item():
            child.set_parent(
                parent=None,
                retain_worldspace_transform=retain_worldspace_transform,
            )

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Move child")
    def set_child_index(self, child, index):
        """
        Moves a child to another place among the children.

        Args:
            child: The item to move. It must be a child of this one.
            index: The index it should have. An IndexError is raised if there is
                no such place.

        Returns:
            None for the caller, and the index the child was at as the undo
            data.

        """
        if not 0 <= index < len(self._children):
            raise IndexError(f"There is no place {index} among {len(self._children)} children")

        original_index = self._children.index(child)
        if index == original_index:
            return None, skinned_alive.IgnoreUndo

        self._children.insert(index, self._children.pop(original_index))
        self.changed.emit()
        return None, original_index

    # ------------------------------------------------------------------------------------------------------------------
    @set_child_index.undoer
    def _undo_set_child_index(self, child, index, undo_data):
        """
        Puts the child which set_child_index moved back where it was.

        Args:
            child: The child which was moved.
            index: The index it was moved to.
            undo_data: The index it was at.

        """
        self._children.insert(undo_data, self._children.pop(index))
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set visibility below")
    def set_visibility_below(self, visible: bool) -> None:
        """
        Shows or hides every item below this one, but not this one. Each item
        has its own visibility, so any of them can be changed again afterwards.

        Args:
            visible: True to show them, False to hide them.

        """
        for child in self.children(recursive=True):
            child.trait(constants.DEFAULT_TRAIT).set_visibility(visible=visible)

    # ------------------------------------------------------------------------------------------------------------------
    def can_have_parent(self, parent) -> bool:
        """
        Says whether the user can put this item under another. It cannot go
        under itself or anything below it, nor under an item which has no
        hierarchy. Nor can it if its parent is locked, or the children of the
        other are.

        Args:
            parent: The item which would be the parent, or None for no parent.

        Returns:
            True if it can.

        """
        if self._parent_locked:
            return False
        if parent is None:
            return True
        if not parent.has_trait(self.identifier) or parent.trait(self.identifier).are_children_locked():
            return False

        # -- Guard against cycles so a bad parent/child setup cannot loop forever
        visited = set()
        while parent is not None and id(parent) not in visited:
            if parent is self.item():
                return False
            visited.add(id(parent))
            parent = parent.trait(self.identifier).parent()
        return True

    # -- Locks
    # ------------------------------------------------------------------------------------------------------------------
    def lock_parent(self) -> None:
        """
        Stops the user from giving this item another parent, or none.

        """
        self._parent_locked = True

    # ------------------------------------------------------------------------------------------------------------------
    def is_parent_locked(self) -> bool:
        """
        Says whether the user is stopped from changing the parent.

        Returns:
            True if lock_parent has been called.

        """
        return self._parent_locked

    # ------------------------------------------------------------------------------------------------------------------
    def lock_children(self) -> None:
        """
        Stops the user from putting anything below this item.

        """
        self._children_locked = True

    # ------------------------------------------------------------------------------------------------------------------
    def are_children_locked(self) -> bool:
        """
        Says whether the user is stopped from putting anything below this item.

        Returns:
            True if lock_children has been called.

        """
        return self._children_locked

    # -- Menu
    # ------------------------------------------------------------------------------------------------------------------
    def select_children(self) -> None:
        """
        Selects the immediate children of the item in place of what is selected.

        """
        self.item().scene().selection().select_items(items=list(self._children))

    # ------------------------------------------------------------------------------------------------------------------
    def contextual_functions(self) -> list[dict]:
        """
        Offers what can be done with the children, if there are any, and to take
        the item away from its parent, if it has one which is not locked.

        Returns:
            A list of dictionaries, see ItemTrait.contextual_functions.

        """
        functions = []
        if self._children:
            functions += [
                {
                    "label": "Select children",
                    "callable": self.select_children,
                },
                {
                    "label": "Hide all below",
                    "callable": functools.partial(self.set_visibility_below, visible=False),
                },
                {
                    "label": "Show all below",
                    "callable": functools.partial(self.set_visibility_below, visible=True),
                },
            ]

        if self._parent is not None and not self._parent_locked:
            functions.append(
                {
                    "label": "Unparent",
                    "callable": functools.partial(self.set_parent, parent=None),
                },
            )
        return functions

    # ------------------------------------------------------------------------------------------------------------------
    def _on_deleted(self, item) -> None:
        """
        Deletes everything below this item and takes it away from its parent.
        This is part of the undo step of the delete.

        Args:
            item: The item which was deleted, which is the one this is bound to.

        """
        # -- The deepest go first, so none of them has any children left by the
        # -- time it is deleted. A long chain would otherwise be deleted from
        # -- inside one another, and Python only allows so many nested calls.
        for child in reversed(self.children(recursive=True)):
            child.delete()

        # -- Where a deleted item is does not matter
        self.set_parent(
            parent=None,
            retain_worldspace_transform=False,
        )

    # -- The changes themselves, which the methods above are built from. Each
    # -- one undoes itself, and child_added is never emitted from them, so that
    # -- undoing or redoing does not make listeners change anything.
    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Set parent")
    def _set_parent_reference(self, parent):
        """
        Sets the parent of this item without touching the children of either
        parent.

        Args:
            parent: The new parent item, or None.

        Returns:
            A pair of None for the caller and the previous parent as the undo data.

        """
        previous_parent = self._parent
        self._parent = parent

        # -- Emit this before anything else, so that whatever depends on the
        # -- parent is up to date by the time the other signals are sent
        self.parent_changed.emit()
        self.changed.emit()
        return None, previous_parent

    # ------------------------------------------------------------------------------------------------------------------
    @_set_parent_reference.undoer
    def _undo_set_parent_reference(self, parent, undo_data):
        """
        Puts back the parent which _set_parent_reference replaced.

        Args:
            parent: The parent which was set.
            undo_data: The previous parent.

        """
        self._parent = undo_data
        self.parent_changed.emit()
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Add child")
    def _insert_child(self, index, child):
        """
        Inserts an item into the children list without setting its parent.

        Args:
            index: Where in the children list to insert it.
            child: The item to insert.

        Returns:
            A pair of None for the caller and None as the undo data.

        """
        self._children.insert(index, child)
        self.changed.emit()
        return None, None

    # ------------------------------------------------------------------------------------------------------------------
    @_insert_child.undoer
    def _undo_insert_child(self, index, child, undo_data):
        """
        Takes back out the child which _insert_child added.

        Args:
            index: Where the child was inserted.
            child: The item which was inserted.
            undo_data: Unused.

        """
        del self._children[index]
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Remove child")
    def _remove_child_at(self, index):
        """
        Removes an item from the children list without clearing its parent.

        Args:
            index: The position of the child in the children list.

        Returns:
            A pair of None for the caller and the removed child as the undo data.

        """
        child = self._children.pop(index)
        self.changed.emit()
        return None, child

    # ------------------------------------------------------------------------------------------------------------------
    @_remove_child_at.undoer
    def _undo_remove_child_at(self, index, undo_data):
        """
        Puts back the child which _remove_child_at removed.

        Args:
            index: Where the child was in the children list.
            undo_data: The removed child.

        """
        self._children.insert(index, undo_data)
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _emit_child_added(self, child):
        """
        Emits child_added on this item and on every item above it.

        Args:
            child: The item which was added.

        """
        item = self.item()
        visited = set()

        # -- Guard against cycles so a bad parent/child setup cannot loop forever
        while item is not None and id(item) not in visited:
            visited.add(id(item))
            item.trait("hierarchical").child_added.emit(child)
            item = item.parent()

    # ------------------------------------------------------------------------------------------------------------------
    def describe(self):
        """
        Prints an ascii tree of the hierarchy, starting from the item
        this trait is bound to, e.g.

            <root [HierarchicalTrait]>
            ├── <child_a [HierarchicalTrait]>
            │   └── <grandchild [HierarchicalTrait]>
            └── <child_b [HierarchicalTrait]>

        """
        lines = [repr(self.item())]
        self._describe_children(
            item=self.item(),
            prefix="",
            lines=lines,
            visited={id(self.item())},
        )
        print("\n".join(lines))

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _describe_children(item, prefix, lines, visited):
        """
        Adds a line for each child of the item to lines, then does the same for
        their children, drawing the branches of the tree in front of each one.

        Args:
            item: The item whose children are described.
            prefix: The text drawn in front of each line at this depth.
            lines: The list of lines to add to.
            visited: The ids of the items already described on this branch.

        """
        # -- Children which are not hierarchical have no children of their own
        children = getattr(item, "children", None)
        if not callable(children):
            return

        children = children()
        for index, child in enumerate(children):
            is_last = index == len(children) - 1
            connector = "└── " if is_last else "├── "

            # -- Guard against cycles so a bad parent/child setup cannot
            # -- recurse forever.
            if id(child) in visited:
                lines.append(f"{prefix}{connector}{child!r} (cycle)")
                continue

            lines.append(f"{prefix}{connector}{child!r}")
            HierarchicalTrait._describe_children(
                item=child,
                prefix=prefix + ("    " if is_last else "│   "),
                lines=lines,
                visited=visited | {id(child)},
            )

    # ------------------------------------------------------------------------------------------------------------------
    def serialise(self) -> dict:
        """
        This function is expected to serialise everything about this trait into a json
        serialisable dictionary.

        Returns:
            A dictionary which can be saved as JSON.

        """
        return {
            "children": [
                child.guid()
                for child in self._children
            ],
            "parent": self._parent.guid() if self._parent else None,
        }

    # ------------------------------------------------------------------------------------------------------------------
    def deserialise(self, data: dict) -> list[str]:
        """
        Links this item to its children and to its parent. Both directions are
        used, so that an item saved without its parent is put back under that
        parent when it is loaded into a scene which still has it. The children
        are put in the order they were saved in, whichever item happened to be
        deserialised first. A child or parent which cannot be found is left out.

        Args:
            data: A dictionary given by serialise.

        Returns:
            A warning for each child or parent which could not be found.

        """
        scene = self.item().scene()
        warnings = []

        # -- Link the children, moving each one to where it was saved, as some
        # -- may already have linked themselves to us through their own parent
        position = 0
        for child_guid in data.get("children", []):
            child = scene.find_item(guid=child_guid)

            if child is None:
                warnings.append(f"{self.item()}: the child {child_guid} could not be found, so it was left out")
                continue

            # -- Transforms are saved relative to their parent, so they are
            # -- already right for it
            child.set_parent(
                parent=self.item(),
                retain_worldspace_transform=False,
            )

            current = self._children.index(child)
            if current != position:
                self._remove_child_at(index=current)
                self._insert_child(
                    index=position,
                    child=child,
                )
            position += 1

        # -- Link to the parent, which may be an item that was already in the
        # -- scene rather than one from the file
        parent_guid = data.get("parent")
        if parent_guid is None:
            return warnings

        parent = scene.find_item(guid=parent_guid)
        if parent is None:
            warnings.append(f"{self.item()}: the parent {parent_guid} could not be found, so it has no parent")
            return warnings

        self.set_parent(
            parent=parent,
            retain_worldspace_transform=False,
        )
        return warnings

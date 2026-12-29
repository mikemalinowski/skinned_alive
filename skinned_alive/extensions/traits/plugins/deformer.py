from typing import Any

import skinned_alive
from skinned_alive import constants, resources
from skinned_alive.lib import MeshData


# ----------------------------------------------------------------------------------------------------------------------
class DeformerTrait(skinned_alive.ItemTrait):
    """
    The base of every deformer. A deformer changes the positions and normals of
    the data of a mesh when evaluated.

    A deformer belongs to the deformer stack it is a child of, and works on the
    mesh of that stack. Only the stack adds, removes and orders deformers, so the
    user can not move or delete one from anywhere else, nor put anything below it.
    As a child it is deleted along with its stack or mesh.
    """

    identifier = 'deformer'
    icon = resources.icon("deformer")

    required_traits = [
        "hierarchical",
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        Creates the deformer, which has no mesh until it is in a stack.

        Args:
            *args: Passed on to ItemTrait.
            **kwargs: Passed on to ItemTrait.

        """
        super(DeformerTrait, self).__init__(*args, **kwargs)
        self.item().trait(constants.DEFAULT_TRAIT).set_never_draw()

        hierarchical = self.item().trait("hierarchical")
        hierarchical.lock_parent()
        hierarchical.lock_children()
        hierarchical.parent_changed.connect(self._on_parent_changed)

    # ------------------------------------------------------------------------------------------------------------------
    def mesh(self) -> skinned_alive.Item | None:
        """
        Returns the mesh this deformer works on, which is the one its stack is
        below.

        Returns:
            The mesh item, or None if it is not in the stack of a mesh.

        """
        stack = self._stack_item()
        mesh = stack.trait("hierarchical").parent() if stack is not None else None
        return mesh if mesh is not None and mesh.has_trait("mesh") else None

    # ------------------------------------------------------------------------------------------------------------------
    def _stack_item(self) -> skinned_alive.Item | None:
        """
        Finds the deformer stack this is in.

        Returns:
            The item of the stack, or None if it is not in one.

        """
        parent = self.item().trait("hierarchical").parent()
        return parent if parent is not None and parent.has_trait("deformer_stack") else None

    # ------------------------------------------------------------------------------------------------------------------
    def _on_parent_changed(self) -> None:
        """
        Follows the deformer into or out of a stack, which changes its mesh.

        """
        # -- One which is in no stack can not be removed from it, so it has to be
        # -- possible to delete it
        self.item().trait(constants.DEFAULT_TRAIT).set_deletion_lock(
            reason="A deformer can only be removed from its deformer stack." if self._stack_item() else None,
        )
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def evaluate(self, mesh_data: MeshData) -> None:
        """
        Deforms the mesh data in place. Only the positions and corner normals
        can be changed, and there must be the same number of them afterwards.
        The base deformer leaves the data as it is.

        Args:
            mesh_data: The data to deform.

        """

    # ------------------------------------------------------------------------------------------------------------------
    def dependent_signals(self) -> list:
        """
        Returns the signals which mean the result of this deformer has changed,
        such as a bone moving for a skin. The deformer stack listens to these
        to know when it must evaluate again, so a new kind of deformer only has
        to list what it reads here and nothing else needs to know about it.

        A trait which is bound alongside this one and does the deforming (such
        as the skin) gives its own version, which should include these.

        Returns:
            A list of signals.

        """
        # -- Changing the mesh changes the result
        return [
            self.changed,
        ]

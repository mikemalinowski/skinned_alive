from typing import Any

import signalling

import skinned_alive
from skinned_alive import constants, resources
from skinned_alive.extensions.traits.base import trait_factory
from . import ui


# ----------------------------------------------------------------------------------------------------------------------
class DeformerStackTrait(skinned_alive.ItemTrait):
    """
    Runs its deformers in order to produce the deformed data of the mesh it is
    parented under. The deformers are its children, and their order is that of the
    children.

    This is the only thing which adds, removes and orders deformers. The user can
    not put anything below it from anywhere else, nor move it off its mesh.

    The stack knows when its result is out of date. It listens to the rest
    shape of the mesh and to the dependent signals of every deformer, and when
    one of them fires it emits invalidated. Nothing is evaluated then: that
    happens when the deformed data of the mesh is next read, so moving many
    bones before a frame is drawn only evaluates once.

    A deformer is only ever in one stack, so removing it deletes it.
    """

    identifier = 'deformer_stack'
    icon = resources.icon("stack")

    required_traits = [
        "hierarchical",
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        Creates the stack with no deformers.

        Args:
            *args: Passed on to ItemTrait.
            **kwargs: Passed on to ItemTrait.

        """
        super(DeformerStackTrait, self).__init__(*args, **kwargs)
        self.item().trait(constants.DEFAULT_TRAIT).set_never_draw()

        hierarchical = self.item().trait("hierarchical")
        hierarchical.lock_parent()
        hierarchical.lock_children()

        # -- Emitted when the result goes out of date. It is emitted once, and
        # -- not again until the stack has been evaluated.
        self.invalidated = signalling.WeakSignal()

        # -- Whether the result is out of date, and the signals which are
        # -- connected to _invalidate. Those are refreshed when evaluating.
        self._evaluation_dirty = True
        self._evaluation_signals: list = []

        # -- Changing the deformers, or which mesh we are under, changes both
        # -- the result and what we need to listen to
        self.changed.connect(self._invalidate)
        hierarchical.changed.connect(self._on_hierarchy_changed)
        hierarchical.parent_changed.connect(self._on_parent_changed)

    # ------------------------------------------------------------------------------------------------------------------
    def deformers(self) -> list[skinned_alive.Item]:
        """
        Returns the deformers in the order they are evaluated.

        Returns:
            A list of deformer items.

        """
        return [
            child
            for child in self.item().trait("hierarchical").children()
            if child.has_trait("deformer")
        ]

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def deformer_types() -> list[str]:
        """
        Returns the types which can be given to create_deformer, which are the
        traits which require the deformer trait.

        Returns:
            A sorted list of trait identifiers.

        """
        factory = trait_factory()
        return sorted(
            identifier
            for identifier in factory.identifiers()
            if "deformer" in factory.request(identifier).required_traits and not factory.is_disabled(identifier)
        )

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Add deformer")
    def create_deformer(self, deformer_type: str) -> skinned_alive.Item:
        """
        Makes a new deformer at the end of the stack.

        Args:
            deformer_type: The type of the deformer, one of deformer_types.

        Returns:
            The deformer item.

        """
        deformer = self.item().scene().add_item(deformer_type)
        self.add_deformer(deformer=deformer)
        return deformer

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Add deformer")
    def add_deformer(self, deformer: skinned_alive.Item) -> None:
        """
        Adds a deformer to the end of the stack, taking it out of any other. One
        which is already in this stack stays where it is.

        Args:
            deformer: The deformer item to add. A ValueError is raised if it is
                something else.

        """
        if not deformer.has_trait("deformer"):
            raise ValueError(f"{deformer} is not a deformer")
        deformer.trait("hierarchical").set_parent(parent=self.item())

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Remove deformer")
    def remove_deformer(self, deformer: skinned_alive.Item) -> None:
        """
        Removes a deformer from the stack, which deletes it.

        Args:
            deformer: The deformer item to remove. A ValueError is raised if it
                is not in the stack.

        """
        if deformer not in self.deformers():
            raise ValueError(f"{deformer} is not in the stack")
        deformer.delete()

    # ------------------------------------------------------------------------------------------------------------------
    def set_deformer_index(self, deformer: skinned_alive.Item, idx: int) -> None:
        """
        Moves a deformer to another place in the stack, which changes when it
        is evaluated.

        Args:
            deformer: The deformer item to move. It must be in the stack.
            idx: The index it should have, where 0 is evaluated first. An
                IndexError is raised if there is no such place.

        """
        deformers = self.deformers()
        if not 0 <= idx < len(deformers):
            raise IndexError(f"There is no place {idx} in a stack of {len(deformers)} deformers")

        # -- A script can put other things below the stack, so its place among
        # -- the children may not be its place among the deformers
        hierarchical = self.item().trait("hierarchical")
        hierarchical.set_child_index(
            child=deformer,
            index=hierarchical.children().index(deformers[idx]),
        )

    # -- Ui
    # ------------------------------------------------------------------------------------------------------------------
    def ui(self) -> ui.DeformerStackWidget:
        """
        Gives the deformers in the stack as a widget.

        Returns:
            A new DeformerStackWidget for this stack.

        """
        return ui.DeformerStackWidget(stack=self)

    # ------------------------------------------------------------------------------------------------------------------
    def mesh(self) -> skinned_alive.Item:
        """
        Returns the mesh this stack deforms, which is its parent.

        Returns:
            The parent mesh item.

        """
        parent = self.item().parent()
        if parent is None or not parent.has_trait("mesh"):
            raise Exception("DeformerStackTrait: no mesh")
        return parent

    # ------------------------------------------------------------------------------------------------------------------
    def is_dirty(self) -> bool:
        """
        Says whether something the stack depends on has changed since it was
        last evaluated.

        Returns:
            True if the result is out of date.

        """
        return self._evaluation_dirty

    # ------------------------------------------------------------------------------------------------------------------
    def ensure_evaluated(self) -> None:
        """
        Evaluates the stack if its result is out of date, and does nothing
        otherwise. The mesh calls this before its deformed data is read.

        """
        if not self._evaluation_dirty:
            return

        self.evaluate()

    # ------------------------------------------------------------------------------------------------------------------
    def evaluate(self) -> None:
        """
        Runs every deformer in order on a copy of the mesh's rest shape, and
        sets the result as the mesh's deformed data. This always runs, use
        ensure_evaluated to only run when something has changed.

        """
        # -- The parent of a deformer stack must always
        # -- be a mesh. As it is always the parent which the
        # -- deformer stack modifies
        mesh = self.mesh()

        # -- Marked clean before running, so that anything which changes
        # -- while the deformers run marks it dirty again
        self._evaluation_dirty = False

        # -- What we depend on can only have changed through a signal we were
        # -- already listening to, so this is the one place it is refreshed
        self._listen_to(signals=self._dependent_signals(mesh=mesh))

        # -- Always start from a copy of the rest shape and store the result
        # -- separately, so evaluating again does not deform twice
        mesh_data = mesh.get_mesh_data()

        for deformer in self.deformers():
            deformer.evaluate(mesh_data)

        mesh.set_deformed_data(mesh_data=mesh_data)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_hierarchy_changed(self) -> None:
        """
        Passes on that the deformers may have changed, as they are the children.

        """
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_parent_changed(self) -> None:
        """
        Tells the deformers that they have another mesh, as theirs is that of the
        stack.

        """
        for deformer in self.deformers():
            deformer.trait("deformer").changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _dependent_signals(self, mesh: skinned_alive.Item) -> list:
        """
        Gathers every signal which means the result of the stack has changed.
        Setting the deformed data does not emit any of these, so the stack
        never hears its own result.

        Args:
            mesh: The mesh the stack deforms.

        Returns:
            A list of signals.

        """
        signals = [
            mesh.trait("mesh").shape_changed,
        ]

        # -- Asked of the item, so the trait which does the deforming (such as
        # -- a skin) answers, in the same way as evaluate
        for deformer in self.deformers():
            signals.extend(deformer.dependent_signals())

        return signals

    # ------------------------------------------------------------------------------------------------------------------
    def _listen_to(self, signals: list) -> None:
        """
        Connects _invalidate to the given signals, and disconnects it from any
        it was connected to before. Nothing is done if the signals are the
        same as last time, which is the usual case when evaluating every frame.

        Args:
            signals: The signals to listen to.

        """
        unchanged = len(signals) == len(self._evaluation_signals) and all(
            [
                new is old
                for new, old in zip(signals, self._evaluation_signals)
            ]
        )
        if unchanged:
            return

        for signal in self._evaluation_signals:
            signal.disconnect(self._invalidate)

        for signal in signals:
            signal.connect(self._invalidate)

        self._evaluation_signals = signals

    # ------------------------------------------------------------------------------------------------------------------
    def _invalidate(self, *args: Any, **kwargs: Any) -> None:
        """
        Marks the result as out of date and emits invalidated, unless it is
        already out of date.

        Args:
            *args: Whatever the signal passes, which is not used.
            **kwargs: Whatever the signal passes, which is not used.

        """
        if self._evaluation_dirty:
            return

        self._evaluation_dirty = True
        self.invalidated.emit()

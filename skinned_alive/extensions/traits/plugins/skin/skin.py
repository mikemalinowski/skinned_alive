import weakref
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import signalling
from numpy.typing import ArrayLike, NDArray

import skinned_alive
from skinned_alive import preferences, resources
from skinned_alive.lib import Matrix4, MeshData
from skinned_alive.extensions.traits.plugins.skin.four_rules import (
    SUM_TOLERANCE,
    limited_weights,
    weights_following_four_rules,
)
from skinned_alive.extensions.traits.plugins.skin.layer_factory import (
    SkinLayer,
    normalised_weights,
    skin_layer_factory,
)
from . import ui

# -- A weight this close to what was asked for was not held back. Rounding, and
# -- having to add up to one, move a weight by less.
HELD_BACK_TOLERANCE = 1e-4


# ----------------------------------------------------------------------------------------------------------------------
class WeightsSnapshot(NamedTuple):
    """
    The weights a layer had, given by SkinTrait.weights_snapshot.
    """
    layer: SkinLayer
    weights: NDArray[np.float32]


# ----------------------------------------------------------------------------------------------------------------------
class SkinTrait(skinned_alive.ItemTrait):
    """
    Linear blend skinning. Positions go in and come out in mesh space.

        skin_matrix = inverse(mesh_world) * bone_world * bind_matrix
        bind_matrix = inverse(bone_world_at_bind) * mesh_world_at_bind

    The weights are held in layers. The first is always the base layer, and each
    one above it is combined with the result of the layers below. What a layer
    does to those below depends on its type, which is a plugin. Every layer uses
    the same bones. Each layer but the base also has a mask, which is how much of it
    shows on each vertex. Changing the mask leaves the weights of the layer alone.

    Methods which read or change weights take an optional layer_name. When it is
    not given they use the active layer, which is the base layer until another is
    chosen.

    Every method which changes weights follows the Skin Trait's Four Rules:

        1. Locks: a locked weight never changes. A weight is locked if its
           vertex, its bone, or that single vertex-and-bone cell is locked.
        2. Redistribution: when a weight is set, the other unlocked weights of
           the vertex absorb the difference, in proportion to what they had.
           Where locks leave too little room, what is set is scaled down to fit.
        3. Influence limit: a vertex over the skin.influences.max preference
           loses its smallest unlocked weights, which are shared among the rest.
           When only locked weights are left to drop, the vertex stays over the
           limit and is given by vertices_over_influence_limit.
        4. Normalisation: the weights of a vertex add up to one. This follows
           from rules 2 and 3.

    A vertex with no weights at all on a layer is left at zero until it is given
    some. The total of a layer such as a transparent one means something, so there
    the weights of a vertex may add up to less than one.

    Three things are not edits, and so are not held to the locks or the limit. Undo
    and restore_weights put back weights the skin already had, loading a file gives
    the weights it was saved with, and deleting a bone gives its weight to locked
    weights when a vertex has no others.

    Binding only looks at the base layer of each transform. Other transform
    layers move the bones away from the bind pose, so they deform the mesh. The tools
    which move bones on the base layer move the bind pose, by calling
    rebind_moved_bones, so those moves do not deform it.
    """
    identifier = 'skin'
    icon = resources.icon("skin")

    # -- The name of the first layer, which every skin has
    base_layer = "base"

    # -- How many weights the Four Rules are worked out for at a time
    weights_worked_out_at_once = 2_000_000

    required_traits = [
        "deformer",
    ]
    preferences = [
        skinned_alive.preferences.Preference(
            preference_id="skin.influences.max",
            label="Maximum Influences per Vertex",
            default_value=4,
            ui_type="int",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        Creates the skin with no bones and an empty base layer.

        Args:
            *args: Passed on to ItemTrait.
            **kwargs: Passed on to ItemTrait.

        """
        super(SkinTrait, self).__init__(*args, **kwargs)

        # -- Parallel lists, indexed by bone index. Removing a bone shifts the
        # -- indices of the bones after it, and the weights are kept in step.
        self._bones: list[weakref.ref[skinned_alive.Item]] = []
        self._bind_matrices: list[Matrix4] = []

        # -- The lowest layer comes first, which is always the base layer. The
        # -- weights of every layer are the same shape.
        no_weights = np.zeros((0, 0), dtype=np.float32)
        self._layers: list[SkinLayer] = [
            self._create_layer(
                layer_name=self.base_layer,
                layer_type="override",
                weights=no_weights,
            ),
        ]
        self._active_layer: str = self.base_layer

        # -- Every layer combined, or None when that is out of date. Read it
        # -- through _resolve_weights().
        self._resolved_weights: NDArray[np.float32] | None = None

        # -- The vertices which are out of date in that, when only a few are, such as
        # -- while painting
        self._stale_vertices: list[NDArray[np.int64]] = []

        # -- What evaluate last blended, as (skin matrices, the matrix of each vertex),
        # -- or None when every vertex must be blended again
        self._blended_matrices: tuple | None = None

        # -- The bones whose deleted signal is connected. A bone stays connected
        # -- once it has been added, so that an undo which brings it back does
        # -- not have to connect it again. _on_bone_deleted ignores bones which
        # -- are no longer part of the skin.
        self._watched_bones: weakref.WeakSet = weakref.WeakSet()

        # -- The locked bones, by item rather than index, as a bone can be
        # -- locked before the skin uses it
        self._locked_bones: weakref.WeakSet = weakref.WeakSet()

        # -- The ids of the locked vertices, sorted. Replaced rather than
        # -- changed, so the undo keeps the old array without copying it
        self._locked_vertices: NDArray[np.int64] = np.zeros(0, dtype=np.int64)

        # -- The vertices of the locked cells of each bone, sorted. A cell is a
        # -- single vertex and bone. These are by item and replaced rather than
        # -- changed, for the same reasons as above
        self._locked_cells: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

        # -- Emitted when a lock changes. This is not changed, as that means the
        # -- mesh has to be deformed again.
        self.locks_changed = signalling.WeakSignal()

    # -- Evaluation
    # ------------------------------------------------------------------------------------------------------------------
    def dependent_signals(self) -> list:
        """
        Returns the signals which mean the result of this skin has changed: the
        skin itself (bones, weights and layers), the deformer it is bound with
        (which stack it is in), every bone moving, and the mesh moving, as
        the skin works in mesh space.

        Returns:
            A list of signals.

        """
        signals = self.item().trait("deformer").dependent_signals()
        signals.append(self.changed)

        # -- The skin matrices are relative to the mesh, so moving the mesh
        # -- changes the result even when no bone has moved
        mesh = self.item().trait("deformer").mesh()
        if mesh is not None:
            signals.append(mesh.trait("transform").world_changed)

        signals.extend(
            [
                bone.trait("transform").world_changed
                for bone in self.bones()
                if bone is not None
            ]
        )
        return signals

    # -- Ui
    # ------------------------------------------------------------------------------------------------------------------
    def ui(self) -> ui.SkinLayersWidget:
        """
        Gives the layers of the skin as a widget.

        Returns:
            A new SkinLayersWidget for this skin.

        """
        return ui.SkinLayersWidget(skin=self)

    # ------------------------------------------------------------------------------------------------------------------
    def contextual_functions(self) -> list[dict]:
        """
        Offers to remove the bones which the skin does not use.

        Returns:
            A list of dictionaries, see ItemTrait.contextual_functions.

        """
        return [
            {
                "label": "Prune unused bones",
                "callable": self.prune_unused_bones,
            },
        ]

    # -- Bones
    # ------------------------------------------------------------------------------------------------------------------
    def bones(self) -> list[skinned_alive.Item | None]:
        """
        Returns the bones by index. A bone which was garbage collected
        without being deleted is given as None.

        Returns:
            A list with one bone (or None) per bone index.

        """
        return [
            bone()
            for bone in self._bones
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def bind_matrices(self) -> list[Matrix4]:
        """
        Returns the bind matrix of each bone, by bone index. Each one is
        inverse(bone_world_at_bind) * mesh_world_at_bind.

        Returns:
            A list with one Matrix4 per bone index.

        """
        return list(self._bind_matrices)

    # ------------------------------------------------------------------------------------------------------------------
    def bone_index(self, bone: skinned_alive.Item) -> int:
        """
        Returns the index of a bone in this skin.

        Args:
            bone: The bone to look for.

        Returns:
            The index of the bone, raising ValueError if it does not influence this skin.

        """
        for index, candidate in enumerate(self.bones()):
            if candidate is not None and candidate is bone:
                return index
        raise ValueError(f"{bone!r} does not influence this skin")

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Add bone")
    def add_bone(
        self,
        bone: skinned_alive.Item,
        bind_matrix: Matrix4 | Sequence[Sequence[float]] | Sequence[float] | None = None,
    ) -> int:
        """
        Adds a bone, bound at its current base pose unless a bind matrix is
        given (an importer would give one).

        Args:
            bone: The bone to add. A bone which is already in the skin is left as it is.
            bind_matrix: The bind matrix of the bone, or None to bind it at its current base pose.

        Returns:
            The index of the bone.

        """
        # -- A bone which is already part of the skin keeps its bind matrix and weights
        if self._uses_bone(bone=bone):
            return self.bone_index(bone=bone)

        if bind_matrix is None:
            bind_matrix = self._compute_bind_matrix(bone=bone)
        else:
            bind_matrix = Matrix4(bind_matrix)

        # -- The new bone has no influence until it is given weights
        weights = [
            np.hstack([layer.weights, np.zeros((len(layer.weights), 1), dtype=np.float32)])
            for layer in self._layers
        ]
        self._set_skeleton(
            bones=self._bone_entries() + [bone],
            bind_matrices=self._bind_matrices + [bind_matrix],
            weights=weights,
        )
        return len(self._bones) - 1

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Add bones")
    def add_bones(self, bones: Iterable[skinned_alive.Item]) -> list[skinned_alive.Item]:
        """
        Adds several bones, each bound at its current base pose and with no weight.
        This is much lighter than adding them one by one, as the weights are only
        copied once.

        Args:
            bones: The bones to add. Those which are already in the skin are left as
                they are.

        Returns:
            The bones which were added, in the order given.

        """
        used = set(self.bones())
        added = [
            bone
            for bone in dict.fromkeys(bones)
            if bone not in used
        ]
        if not added:
            return []

        self._set_skeleton(
            bones=self._bone_entries() + added,
            bind_matrices=self._bind_matrices + [
                self._compute_bind_matrix(bone=bone)
                for bone in added
            ],
            weights=[
                np.hstack([layer.weights, np.zeros((len(layer.weights), len(added)), dtype=np.float32)])
                for layer in self._layers
            ],
        )
        return added

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Remove bone")
    def remove_bone(self, bone: skinned_alive.Item) -> None:
        """
        Removes a bone and its weights from every layer. Its weight goes to the
        other bones of each vertex, and only to locked ones when there are no
        others. This happens automatically when a bone is deleted.

        Args:
            bone: The bone to remove.

        """
        self._remove_bone_at(index=self.bone_index(bone=bone))

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Prune unused bones")
    def prune_unused_bones(self) -> list[skinned_alive.Item]:
        """
        Removes every bone which has no weight on any layer. This does not
        change the mesh, and edit_weights adds a bone back when it is needed.

        Returns:
            The bones which were removed.

        """
        used = np.zeros(len(self._bones), dtype=bool)
        for layer in self._layers:
            used |= (layer.weights > 0.0).any(axis=0)

        if used.all():
            return []

        removed = [
            bone
            for bone, is_used in zip(self.bones(), used)
            if bone is not None and not is_used
        ]
        self._set_skeleton(
            bones=[
                bone
                for bone, is_used in zip(self._bone_entries(), used)
                if is_used
            ],
            bind_matrices=[
                bind_matrix
                for bind_matrix, is_used in zip(self._bind_matrices, used)
                if is_used
            ],
            weights=[
                layer.weights[:, used]
                for layer in self._layers
            ],
        )
        return removed

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Rebind skin")
    def rebind(self) -> None:
        """
        Makes the current base pose of the mesh and bones the bind pose

        """
        # -- A bone which was garbage collected keeps the bind matrix it had
        bind_matrices = [
            self._compute_bind_matrix(bone=bone) if bone is not None else existing
            for bone, existing in zip(self.bones(), self._bind_matrices)
        ]
        layer_weights = [
            layer.weights
            for layer in self._layers
        ]
        self._set_skeleton(
            bones=self._bone_entries(),
            bind_matrices=bind_matrices,
            weights=layer_weights,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Rebind skin")
    def rebind_moved_bones(
        self,
        previous_matrices: Mapping[skinned_alive.Item, Matrix4],
        previous_bind_matrices: Sequence[Matrix4] | None = None,
    ) -> None:
        """
        Changes the bind matrices of the bones which have moved at rest, so that the
        mesh keeps its shape. Unlike rebind, every other bone keeps the one it has,
        which may not be from its base pose, such as after an import.

        When the mesh has moved along with bones, such as when all of them are below
        what was moved, it keeps its shape where it is now.

        Args:
            previous_matrices: {item: its base_world_matrix before it moved}, for the
                bones and the mesh. Bones the skin does not use are ignored, and the
                mesh has not moved when it is left out.
            previous_bind_matrices: The bind matrices from before the move, when they
                have been changed since, such as part way through a drag. None for
                those it has.

        """
        bind_matrices = list(self._bind_matrices if previous_bind_matrices is None else previous_bind_matrices)
        current = {
            bone: bone.base_world_matrix()
            for bone in self.bones()
            if bone is not None
        }
        previous = {
            bone: previous_matrices.get(bone, matrix)
            for bone, matrix in current.items()
        }

        # -- What the mesh itself has moved by, if any of the bones have
        mesh = self.item().mesh()
        mesh_change = None
        if previous != current and mesh in previous_matrices:
            if mesh.base_world_matrix() != previous_matrices[mesh]:
                mesh_change = mesh.base_world_matrix() @ previous_matrices[mesh].inverse()

        for index, bone in enumerate(self.bones()):
            if bone is None or (mesh_change is None and previous[bone] == current[bone]):
                continue
            wanted = previous[bone] if mesh_change is None else mesh_change @ previous[bone]
            bind_matrices[index] = current[bone].inverse() @ wanted @ bind_matrices[index]

        if bind_matrices != self._bind_matrices:
            self._set_bind_matrices(bind_matrices=bind_matrices)

    # -- Layers
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def layer_types() -> list[str]:
        """
        Returns the types which can be given to add_layer

        Returns:
            A sorted list of layer type identifiers.

        """
        return sorted(skin_layer_factory().identifiers())

    # ------------------------------------------------------------------------------------------------------------------
    def layers(self) -> list[str]:
        """
        Returns the name of every layer, lowest first. The first is always the
        base layer.

        Returns:
            A list of layer names.

        """
        return [
            layer.name
            for layer in self._layers
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def has_layer(self, layer_name: str) -> bool:
        """
        Returns whether this skin has a layer with the given name.

        Args:
            layer_name: The name of the layer to look for.

        Returns:
            True if the layer exists, False otherwise.

        """
        return layer_name in self.layers()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Add skin layer")
    def add_layer(self, layer_name: str, layer_type: str) -> None:
        """
        Adds a layer on top of the others, with a type from layer_types. It has
        no effect until it is given weights.

        Args:
            layer_name: The name of the new layer, which must not already exist.
            layer_type: The type of the layer, one of layer_types.

        """
        if self.has_layer(layer_name=layer_name):
            raise ValueError(f"There is already a skin layer called {layer_name!r}")

        # -- The new layer has no weights, but the same shape as the others
        no_weights = np.zeros_like(self._layers[0].weights)
        new_layer = self._create_layer(
            layer_name=layer_name,
            layer_type=layer_type,
            weights=no_weights,
        )
        self._set_layer_list(layers=self._layers + [new_layer])

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Remove skin layer")
    def remove_layer(self, layer_name: str) -> None:
        """
        Removes a layer along with its weights. The base layer cannot be removed.

        Args:
            layer_name: The name of the layer to remove.

        """
        self._validate_not_base(layer_name=layer_name)
        removed = self._layer(layer_name=layer_name)

        # -- A removed layer cannot stay active, so fall back to the base layer
        if self._active_layer == layer_name:
            self._set_active_layer_name(layer_name=self.base_layer)

        remaining = [
            layer
            for layer in self._layers
            if layer is not removed
        ]
        self._set_layer_list(layers=remaining)

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Rename skin layer")
    def rename_layer(self, layer_name: str, new_name: str) -> None:
        """
        Renames a layer. If it is the active layer it stays active. Its alpha
        parameter is found by the new name, and stays connected to its driver.

        Args:
            layer_name: The name of the layer, which cannot be the base layer.
            new_name: The new name, which no other layer may have.

        Returns:
            A pair of None for the caller and the layer with its previous name
            as the undo data, or IgnoreUndo when the name is unchanged.

        """
        self._validate_not_base(layer_name=layer_name)
        layer = self._layer(layer_name=layer_name)

        if new_name == layer_name:
            return None, skinned_alive.IgnoreUndo

        if not new_name:
            raise ValueError("A skin layer must have a name")

        if self.has_layer(layer_name=new_name):
            raise ValueError(f"There is already a skin layer called {new_name!r}")

        self._apply_layer_name(layer=layer, name=new_name)
        return None, (layer, layer_name)

    # ------------------------------------------------------------------------------------------------------------------
    @rename_layer.undoer
    def _undo_rename_layer(self, layer_name: str, new_name: str, undo_data: tuple) -> None:
        """
        Gives a layer back the name it had before rename_layer.

        Args:
            layer_name: The name it had.
            new_name: The name it was given.
            undo_data: The layer and its previous name.

        """
        layer, previous_name = undo_data
        self._apply_layer_name(layer=layer, name=previous_name)

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set skin layer order")
    def set_layer_order(self, layer_names: Sequence[str]) -> None:
        """
        Places the given layers directly above the base layer, lowest first. Any
        layers which are not given stay in their current order above those.

        Args:
            layer_names: The names of the layers to place, lowest first.

        """
        for layer_name in layer_names:
            self._validate_not_base(layer_name=layer_name)

        # -- Look up every given layer, which also checks that they exist
        ordered = [
            self._layer(layer_name=layer_name)
            for layer_name in layer_names
        ]
        if len(set(layer_names)) != len(ordered):
            raise ValueError(f"A layer was given more than once in {layer_names}")

        # -- The base layer stays first, then the given layers, then the rest
        others = [
            layer
            for layer in self._layers[1:]
            if layer not in ordered
        ]
        self._set_layer_list(layers=[self._layers[0]] + ordered + others)

    # ------------------------------------------------------------------------------------------------------------------
    def get_layer_type(self, layer_name: str) -> str:
        """
        Returns the type of a layer.

        Args:
            layer_name: The name of the layer.

        Returns:
            The type identifier of the layer, one of layer_types.

        """
        return self._layer(layer_name=layer_name).identifier

    # ------------------------------------------------------------------------------------------------------------------
    def layer_sums_to_one(self, layer_name: str) -> bool:
        """
        Says whether the weights of each vertex must add up to one on a layer.
        On a transparent one the total means something, so they need not.

        Args:
            layer_name: The name of the layer.

        Returns:
            True if they must.

        """
        return self._layer(layer_name=layer_name).sums_to_one

    # ------------------------------------------------------------------------------------------------------------------
    def get_layer_alpha(self, layer_name: str) -> float:
        """
        Returns how much of a layer is used, from 0.0 to 1.0.

        Args:
            layer_name: The name of the layer.

        Returns:
            The alpha of the layer.

        """
        return self._layer(layer_name=layer_name).alpha

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set skin layer alpha")
    def set_layer_alpha(self, layer_name: str, alpha: float) -> None:
        """
        Sets how much of a layer is used, from 0.0 to 1.0. The base layer is
        always fully used.

        Args:
            layer_name: The name of the layer, which cannot be the base layer.
            alpha: How much of the layer to use, from 0.0 to 1.0.

        """
        self._validate_not_base(layer_name=layer_name)
        alpha = float(alpha)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"An alpha must be from 0.0 to 1.0, got {alpha}")

        self._layer(layer_name=layer_name).parameters["alpha"].set(alpha)

    # ------------------------------------------------------------------------------------------------------------------
    def active_layer(self) -> str:
        """
        Returns the name of the active layer, which is the base layer until
        another is chosen.

        Returns:
            The name of the active layer.

        """
        return self._active_layer

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set active skin layer")
    def set_active_layer(self, layer_name: str | None) -> None:
        """
        Sets the layer to use when a method is not given a layer name. Use None
        to go back to the base layer.

        Args:
            layer_name: The name of the layer to make active, or None for the
                base layer.

        """
        # -- Look the layer up first, so that a bad name raises and changes nothing
        layer_name = layer_name or self.base_layer
        self._layer(layer_name=layer_name)

        self._set_active_layer_name(layer_name=layer_name)

    # -- Masks
    # ------------------------------------------------------------------------------------------------------------------
    def has_painted_mask(self, layer_name: str | None = None) -> bool:
        """
        Says whether the mask of a layer hides any of it.

        Args:
            layer_name: The name of the layer, or None for the active layer.

        Returns:
            True if any vertex is below 1.0. The base layer has no mask.

        """
        return bool((self._layer(layer_name=layer_name).mask_values() < 1.0).any())

    # ------------------------------------------------------------------------------------------------------------------
    def layer_mask(self, layer_name: str | None = None) -> NDArray[np.float32]:
        """
        Gives the mask of a layer, which is how much of the layer shows on each
        vertex. It multiplies the opacity and the alpha of the layer.

        Args:
            layer_name: The name of the layer, or None for the active layer.

        Returns:
            A new array with a value for each vertex, from 0.0 to 1.0. The base
            layer has no mask, and so is 1.0 everywhere.

        """
        return self._layer(layer_name=layer_name).mask_values()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Edit layer mask")
    def edit_layer_mask(
        self,
        vertices: ArrayLike,
        values: ArrayLike,
        layer_name: str | None = None,
    ) -> NDArray[np.int64]:
        """
        Changes the mask of a layer on some vertices. The weights of the layer are
        left alone. A locked vertex keeps its mask, but as a mask is not about one
        bone, the locks of bones and of single weights are not used.

        Args:
            vertices: The vertex ids, each given once.
            values: How much of the layer shows, from 0.0 to 1.0, either for all of
                them or one per vertex.
            layer_name: The name of the layer, or None for the active layer. It
                cannot be the base layer.

        Returns:
            The vertices which were held back by a lock.

        """
        layer = self._layer(layer_name=layer_name)
        if layer is self._layers[0]:
            raise ValueError("The base layer has no mask, as there is nothing below it to show")

        vertices = self._to_vertex_ids(vertices=vertices)
        values = np.broadcast_to(self._to_weights(weights=values), vertices.shape)
        if (values > 1.0).any():
            raise ValueError("A mask must be from 0.0 to 1.0")

        is_locked = np.isin(vertices, self._locked_vertices)
        if len(vertices) and not is_locked.all():
            self._ensure_vertex(vertex_id=int(vertices.max()))
            mask = layer.mask_values()
            mask[vertices[~is_locked]] = values[~is_locked]
            self._set_layer_mask(
                layer=layer,
                mask=mask,
            )
        return vertices[is_locked]

    # ------------------------------------------------------------------------------------------------------------------
    def reset_layer_mask(self, layer_name: str | None = None) -> NDArray[np.int64]:
        """
        Shows all of a layer again, apart from on locked vertices.

        Args:
            layer_name: The name of the layer, or None for the active layer. It
                cannot be the base layer.

        Returns:
            The vertices which were held back by a lock.

        """
        mask = self.layer_mask(layer_name=layer_name)
        return self.edit_layer_mask(
            vertices=np.arange(len(mask)),
            values=1.0,
            layer_name=layer_name,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def invert_layer_mask(self, layer_name: str | None = None) -> NDArray[np.int64]:
        """
        Shows a layer where it was hidden and hides it where it was shown, apart
        from on locked vertices.

        Args:
            layer_name: The name of the layer, or None for the active layer. It
                cannot be the base layer.

        Returns:
            The vertices which were held back by a lock.

        """
        mask = self.layer_mask(layer_name=layer_name)
        return self.edit_layer_mask(
            vertices=np.arange(len(mask)),
            values=1.0 - mask,
            layer_name=layer_name,
        )

    # -- Weights
    # ------------------------------------------------------------------------------------------------------------------
    def resolved_weights_array(self) -> NDArray[np.float32]:
        """
        Returns a copy of the weights which move the mesh: every layer combined
        and normalised. It has one row per vertex and one column per bone.

        Returns:
            A float32 array of the resolved weights.

        """
        return self._resolve_weights().copy()

    # ------------------------------------------------------------------------------------------------------------------
    def weights(self, layer_name: str | None = None) -> list[list[float]]:
        """
        Returns weights[vertex_id][bone_index] of one layer as a full table

        Args:
            layer_name: The name of the layer, or None for the active layer.

        Returns:
            A nested list with one row per vertex and one weight per bone.

        """
        return self._layer(layer_name=layer_name).weights.tolist()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set weights")
    def set_weights(self, weights: Sequence[Sequence[float]], layer_name: str | None = None) -> None:
        """
        Replaces all weights of one layer from weights[vertex_id][bone_index]

        Args:
            weights: One row per vertex, each with one weight per bone.
            layer_name: The name of the layer, or None for the active layer.

        """
        self.set_weights_array(
            weights=np.array(list(weights), dtype=np.float32),
            layer_name=layer_name,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def weights_array(self, layer_name: str | None = None) -> NDArray[np.float32]:
        """
        Returns a copy of the weights of one layer as a float32 array, with one
        row per vertex and one column per bone

        Args:
            layer_name: The name of the layer, or None for the active layer.

        Returns:
            A copy of the weights of the layer.

        """
        return self._layer(layer_name=layer_name).weights.copy()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set weights")
    def set_weights_array(
        self,
        weights: NDArray[np.float32],
        layer_name: str | None = None,
        can_exceed_influence_limit: bool = False,
    ) -> None:
        """
        Replaces the weights of one layer from an array with one row per vertex
        and one column per bone, following the Four Rules. The array is copied.

        Weights which add up to more than one keep their proportions. A vertex
        given only zeros, or not given at all, keeps the weights it has.

        Args:
            weights: The new weights of the layer.
            layer_name: The name of the layer, or None for the active layer.
            can_exceed_influence_limit: True to keep every bone of a vertex which is
                over the influence limit, such as for weights read from a file.

        """
        layer = self._layer(layer_name=layer_name)

        # -- An empty array is given the right number of columns, so that it
        # -- passes the shape check below
        weights = self._to_weights(weights=weights)
        if len(weights) == 0:
            weights = weights.reshape(0, len(self._bones))

        if weights.ndim != 2 or weights.shape[1] != len(self._bones):
            raise ValueError(f"Expected {len(self._bones)} weights per vertex, got an array of shape {weights.shape}")

        self._match_vertex_counts(vertex_count=len(weights))
        self._set_weights_following_four_rules(
            layer=layer,
            vertices=np.arange(len(weights)),
            columns=np.arange(len(self._bones)),
            values=self._scaled_down_to_one(weights=weights),
            influence_limit=max(1, len(self._bones)) if can_exceed_influence_limit else None,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def weights_snapshot(self, layer_name: str | None = None) -> WeightsSnapshot:
        """
        Notes the weights of a layer as they are, for restore_weights. A tool
        which previews its edit takes one before it starts.

        Args:
            layer_name: The name of the layer, or None for the active layer.

        Returns:
            The snapshot.

        """
        layer = self._layer(layer_name=layer_name)
        return WeightsSnapshot(
            layer=layer,
            weights=layer.weights.copy(),
        )

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Restore weights")
    def restore_weights(self, snapshot: WeightsSnapshot, vertices: ArrayLike | None = None) -> None:
        """
        Puts back the weights a layer had, exactly. This is not an edit, as the
        skin already had these weights, so nothing is redistributed.

        Args:
            snapshot: What weights_snapshot gave. The bones must be the same as
                they were then.
            vertices: The vertices to put back, or None for all of them.

        """
        layer = snapshot.layer
        if layer not in self._layers or snapshot.weights.shape[1] != len(self._bones):
            raise ValueError("The layers or the bones of the skin have changed since the snapshot")

        if vertices is None:
            self._set_layer_weights(
                layer=layer,
                weights=snapshot.weights.copy(),
            )
            self._match_vertex_counts()
            return

        # -- The skin may have grown since, and those vertices had no weights
        vertices = self._to_vertex_ids(vertices=vertices)
        vertices = vertices[vertices < len(layer.weights)]
        values = np.zeros((len(vertices), len(self._bones)), dtype=np.float32)
        had_weights = vertices < len(snapshot.weights)
        values[had_weights] = snapshot.weights[vertices[had_weights]]
        self._set_weight_values(
            layer=layer,
            index=(vertices,),
            values=values,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def weights_for(
        self,
        vertices: ArrayLike,
        bones: Sequence[skinned_alive.Item],
        layer_name: str | None = None,
        resolved: bool = False,
    ) -> NDArray[np.float32]:
        """
        Returns the weights of some bones on some vertices. A bone this skin
        does not use, or a vertex it has no weights for yet, gives zeros. The
        caller never needs to know which bones the skin has.

        Args:
            vertices: The vertex ids.
            bones: The bones, in the order their weights are wanted.
            layer_name: The name of the layer, or None for the active layer.
            resolved: True for the weights which move the mesh, which is every
                layer combined. The layer_name is not used.

        Returns:
            A float32 array with one row per vertex and one column per bone.

        """
        stored = self._resolve_weights() if resolved else self._layer(layer_name=layer_name).weights
        vertices = self._to_vertex_ids(vertices=vertices)
        result = np.zeros((len(vertices), len(bones)), dtype=np.float32)

        # -- Look every bone up at once, as there may be hundreds
        has_weights = np.flatnonzero(vertices < len(stored))
        indices = {
            bone: index
            for index, bone in enumerate(self.bones())
            if bone is not None
        }
        used = [
            column
            for column, bone in enumerate(bones)
            if bone in indices
        ]
        rows = stored[vertices[has_weights]]
        result[np.ix_(has_weights, used)] = rows[
            :,
            [
                indices[bones[column]]
                for column in used
            ],
        ]
        return result

    # ------------------------------------------------------------------------------------------------------------------
    def measure_bone_movement(self, vertices: ArrayLike) -> NDArray[np.float32]:
        """
        Measures how far each bone moves some vertices. Each bone is moved by one unit
        along each axis, and the vertices are deformed again. Its children stay where
        they are, and so does the scene, as only its matrix here is moved.

        Args:
            vertices: The vertex ids.

        Returns:
            A float32 array with one row per vertex and one column per bone. Each is the
            furthest the vertex went along any axis, which is 1.0 when it went as far as
            the bone. A vertex with no weights gives zeros.

        """
        vertices = self._to_vertex_ids(vertices=vertices)
        weights = self._resolve_weights()
        rest = self.item().mesh().get_mesh_data().positions
        movement = np.zeros((len(vertices), len(self._bones)), dtype=np.float32)

        # -- Only those which something moves, as places in what was asked for
        places = np.flatnonzero(vertices < min(len(weights), len(rest)))
        places = places[weights[vertices[places]].any(axis=1)]
        weights, rest = weights[vertices[places]], rest[vertices[places]]
        matrices = self.skin_matrices_array()
        blended = (weights @ matrices.reshape(-1, 16)).reshape(-1, 4, 4)
        positions = self._moved_positions(positions=rest, matrices=blended)

        for index, bone in enumerate(self.bones()):
            rows = np.flatnonzero(weights[:, index])
            if bone is None or not len(rows):
                continue
            for axis in range(3):
                moved = blended[rows]
                moved[:, axis, 3] += weights[rows, index]
                offsets = self._moved_positions(positions=rest[rows], matrices=moved) - positions[rows]
                movement[places[rows], index] = np.maximum(
                    movement[places[rows], index],
                    np.linalg.norm(offsets, axis=1),
                )
        return movement

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Edit weights")
    def edit_weights(
        self,
        vertices: ArrayLike,
        bones: Sequence[skinned_alive.Item],
        weights: ArrayLike,
        layer_name: str | None = None,
        is_set: ArrayLike | None = None,
    ) -> NDArray[np.int64]:
        """
        Changes weights the way a tool should. The given bones are set to the
        given weights on the given vertices, following the Four Rules. A bone this
        skin does not use is added when it is given weight.

        Args:
            vertices: The vertex ids, each given once.
            bones: The bones being set.
            weights: Their weights, one row per vertex and one column per bone.
            layer_name: The name of the layer, or None for the active layer.
            is_set: Which of those weights to set, the same shape as weights, or
                None for all of them. The others are free to absorb the difference.

        Returns:
            The vertices which were held back, as something kept them from having
            just what was asked for: a lock, the influence limit, or having to
            add up to one.

        """
        # -- Check everything first, so that a mistake raises and changes nothing
        layer = self._layer(layer_name=layer_name)
        vertices = self._to_vertex_ids(vertices=vertices)
        weights = self._to_weights(weights=weights)
        if weights.shape != (len(vertices), len(bones)):
            raise ValueError(f"Expected weights of shape {(len(vertices), len(bones))}, got {weights.shape}")

        is_set = np.ones(weights.shape, dtype=bool) if is_set is None else np.asarray(is_set, dtype=bool)
        if is_set.shape != weights.shape:
            raise ValueError(f"Expected is_set to be of shape {weights.shape}, got {is_set.shape}")

        self._apply_edit(
            layer=layer,
            vertices=vertices,
            bones=bones,
            weights=weights,
            is_set=is_set,
        )

        result = self.weights_for(
            vertices=vertices,
            bones=bones,
            layer_name=layer.name,
        )
        is_wrong = is_set & (np.abs(result - weights) > HELD_BACK_TOLERANCE)
        return vertices[is_wrong.any(axis=1)]

    # ------------------------------------------------------------------------------------------------------------------
    def _apply_edit(
        self,
        layer: SkinLayer,
        vertices: NDArray[np.int64],
        bones: Sequence[skinned_alive.Item],
        weights: NDArray[np.float32],
        is_set: NDArray[np.bool_],
    ) -> None:
        """
        Does the work of edit_weights, once what it was given has been checked.

        Args:
            layer: The layer to change.
            vertices: The vertex ids.
            bones: The bones being set.
            weights: Their weights, one row per vertex and one column per bone.
            is_set: Which of those weights to set.

        """
        # -- Leave out the vertices where nothing can be set
        can_set = is_set & ~self.locked_weights_for(vertices=vertices, bones=bones)
        changes = can_set.any(axis=1)
        vertices, weights, can_set = vertices[changes], weights[changes], can_set[changes]
        if not len(vertices):
            return

        # -- A bone this skin does not use only needs adding when it is given
        # -- weight, which a locked one never is
        wanted = [
            self._uses_bone(bone=bone) or bool(weights[can_set[:, column], column].any())
            for column, bone in enumerate(bones)
        ]
        bones = [
            bone
            for bone, is_wanted in zip(bones, wanted)
            if is_wanted
        ]
        if not bones:
            return

        columns = [
            self.add_bone(bone=bone)
            for bone in bones
        ]
        self._ensure_vertex(vertex_id=int(vertices.max()))

        self._set_weights_following_four_rules(
            layer=layer,
            vertices=vertices,
            columns=columns,
            values=weights[:, wanted],
            is_set=can_set[:, wanted],
        )

    # ------------------------------------------------------------------------------------------------------------------
    def get_vertex_weights(self, vertex_id: int, layer_name: str | None = None) -> list[float]:
        """
        Returns the weights of one vertex, as one weight per bone

        Args:
            vertex_id: The index of the vertex.
            layer_name: The name of the layer, or None for the active layer.

        Returns:
            A list with one weight per bone.

        """
        return self._layer(layer_name=layer_name).weights[vertex_id].tolist()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set vertex weights")
    def set_vertex_weights(self, vertex_id: int, weights: Sequence[float], layer_name: str | None = None) -> None:
        """
        Replaces the weights of one vertex, given one weight per bone, following
        the Four Rules. Weights which add up to more than one keep their
        proportions.

        Args:
            vertex_id: The index of the vertex.
            weights: One weight per bone.
            layer_name: The name of the layer, or None for the active layer.

        """
        layer = self._layer(layer_name=layer_name)
        weights = self._to_weights(weights=list(weights))
        if weights.shape != (len(self._bones),):
            raise ValueError(f"Expected {len(self._bones)} weights, got {len(weights)}")

        self._ensure_vertex(vertex_id=vertex_id)
        self._set_weights_following_four_rules(
            layer=layer,
            vertices=np.array([vertex_id]),
            columns=np.arange(len(self._bones)),
            values=self._scaled_down_to_one(weights=weights[np.newaxis, :]),
        )

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set bone weights")
    def set_bone_weights(
        self,
        bone: skinned_alive.Item,
        weights: Sequence[float],
        layer_name: str | None = None,
    ) -> None:
        """
        Replaces the weights of one bone, given one weight per vertex, following
        the Four Rules

        Args:
            bone: The bone whose weights are replaced.
            weights: One weight per vertex, at least as many as the layer has vertices.
            layer_name: The name of the layer, or None for the active layer.

        """
        layer = self._layer(layer_name=layer_name)
        column = self.bone_index(bone=bone)
        weights = self._to_weights(weights=list(weights))
        if len(weights) < len(layer.weights):
            raise ValueError(f"Expected at least {len(layer.weights)} weights, got {len(weights)}")

        # -- More weights than vertices grows every layer to fit them
        if len(weights):
            self._ensure_vertex(vertex_id=len(weights) - 1)

        self._set_weights_following_four_rules(
            layer=layer,
            vertices=np.arange(len(weights)),
            columns=[column],
            values=weights[:, np.newaxis],
        )

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set weight")
    def set_weight(
        self,
        vertex_id: int,
        bone: skinned_alive.Item,
        weight: float,
        layer_name: str | None = None,
    ) -> None:
        """
        Sets a single weight, following the Four Rules. The other unlocked
        weights of the vertex absorb the difference.

        Args:
            vertex_id: The index of the vertex.
            bone: The bone the weight is for.
            weight: The new weight.
            layer_name: The name of the layer, or None for the active layer.

        """
        layer = self._layer(layer_name=layer_name)
        column = self.bone_index(bone=bone)
        weight = self._to_weights(weights=weight)
        self._ensure_vertex(vertex_id=vertex_id)
        self._set_weights_following_four_rules(
            layer=layer,
            vertices=np.array([vertex_id]),
            columns=[column],
            values=weight.reshape(1, 1),
        )

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Normalise weights")
    def normalise(self, layer_name: str | None = None) -> None:
        """
        Applies the Four Rules to one layer without setting anything, so each
        vertex adds up to one and is within the influence limit. Vertices with no
        weights are left alone, as are locked weights.

        Edits already do this to the vertices they change. This is for a layer
        which was loaded from an older file, or when the limit has been lowered.
        A transparent layer is made opaque wherever it has weights.

        Args:
            layer_name: The name of the layer, or None for the active layer.

        """
        layer = self._layer(layer_name=layer_name)
        vertices = np.arange(len(layer.weights))
        self._set_weights_following_four_rules(
            layer=layer,
            vertices=vertices,
            columns=[],
            values=np.zeros((len(vertices), 0), dtype=np.float32),
            sums_to_one=True,
        )

    # -- Influence limit
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def influence_limit() -> int:
        """
        Returns how many bones may have weight on a vertex of a layer, from the
        skin.influences.max preference. Lowering it changes no weights until they
        are next edited.

        Returns:
            The limit, which is at least one.

        """
        return max(1, int(preferences.get_preference(preference_id="skin.influences.max")))

    # ------------------------------------------------------------------------------------------------------------------
    def vertices_over_influence_limit(
        self,
        layer_name: str | None = None,
        resolved: bool = False,
    ) -> NDArray[np.int64]:
        """
        Returns the vertices which have more bones than the influence limit. An
        edit only leaves a vertex over it when its locked weights are in the way.

        Args:
            layer_name: The name of the layer, or None for the active layer.
            resolved: True for the weights which move the mesh. Each layer keeps to
                the limit by itself, so combined they may still go over it. The
                layer_name is not used.

        Returns:
            A sorted array of vertex ids.

        """
        weights = self._resolve_weights() if resolved else self._layer(layer_name=layer_name).weights
        return np.flatnonzero(np.count_nonzero(weights, axis=1) > self.influence_limit())

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Limit influences")
    def apply_influence_limit(
        self,
        vertices: ArrayLike | None = None,
        layer_name: str | None = None,
    ) -> NDArray[np.int64]:
        """
        Takes the smallest weights off the vertices of a layer which have more bones
        than the influence limit, and shares them between the bones which are left.
        What each vertex adds up to stays the same, and the others do not change.
        Locked weights are kept, so a vertex may still be over the limit.

        Args:
            vertices: The vertex ids, or None for all of them.
            layer_name: The name of the layer, or None for the active layer.

        Returns:
            A sorted array of the vertices which changed.

        """
        layer = self._layer(layer_name=layer_name)
        over = self.vertices_over_influence_limit(layer_name=layer.name)
        if vertices is not None:
            over = np.intersect1d(over, self._to_vertex_ids(vertices=vertices))

        before = layer.weights[over]
        after = limited_weights(
            weights=before,
            locked=self.locked_weights_for(vertices=over, bones=self.bones()),
            influence_limit=self.influence_limit(),
        )
        is_changed = (after != before).any(axis=1)
        if is_changed.any():
            self._set_weight_values(
                layer=layer,
                index=(over[is_changed],),
                values=after[is_changed],
            )
        return over[is_changed]

    # -- Locks
    # ------------------------------------------------------------------------------------------------------------------
    def locked_bones(self) -> list[skinned_alive.Item]:
        """
        Returns the locked bones, in no particular order. They need not be bones
        this skin uses.

        Returns:
            A list of bones.

        """
        return list(self._locked_bones)

    # ------------------------------------------------------------------------------------------------------------------
    def is_bone_locked(self, bone: skinned_alive.Item) -> bool:
        """
        Returns whether edits leave the weights of a bone alone.

        Args:
            bone: The bone, which need not be one this skin uses.

        Returns:
            True if the bone is locked, False otherwise.

        """
        return bone in self._locked_bones

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Lock bone")
    def set_bone_locked(self, bone: skinned_alive.Item, locked: bool) -> None:
        """
        Locks or unlocks a bone on this skin, for every layer. A deleted bone
        loses its lock.

        Args:
            bone: The bone, which need not be one this skin uses. A locked one
                it does not use is not added by an edit.
            locked: True to lock it, False to unlock it.

        Returns:
            A pair of None for the caller and whether it was locked before as
            the undo data, or IgnoreUndo when that is unchanged.

        """
        was_locked = self.is_bone_locked(bone=bone)
        if was_locked == bool(locked):
            return None, skinned_alive.IgnoreUndo

        self._apply_bone_lock(bone=bone, locked=locked)
        return None, was_locked

    # ------------------------------------------------------------------------------------------------------------------
    @set_bone_locked.undoer
    def _undo_set_bone_locked(self, bone: skinned_alive.Item, locked: bool, undo_data: bool) -> None:
        """
        Puts back the lock which set_bone_locked changed.

        Args:
            bone: The bone.
            locked: What was set.
            undo_data: Whether it was locked before.

        """
        self._apply_bone_lock(bone=bone, locked=undo_data)

    # ------------------------------------------------------------------------------------------------------------------
    def locked_vertices(self) -> NDArray[np.int64]:
        """
        Returns the ids of the locked vertices.

        Returns:
            A sorted array of vertex ids.

        """
        return self._locked_vertices.copy()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Lock vertices")
    def set_vertices_locked(self, vertices: ArrayLike, locked: bool) -> None:
        """
        Locks or unlocks vertices on this skin, for every layer. Other vertices
        stay as they are.

        Deleting a bone is the one thing which still changes the weights of a
        locked vertex, as those of the bone have to go somewhere.

        Args:
            vertices: The vertex ids.
            locked: True to lock them, False to unlock them.

        Returns:
            A pair of None for the caller and the vertices locked before as the
            undo data, or IgnoreUndo when that is unchanged.

        """
        vertices = self._to_vertex_ids(vertices=vertices)
        original_vertices = self._locked_vertices

        combine = np.union1d if locked else np.setdiff1d
        locked_vertices = combine(original_vertices, vertices)
        if len(locked_vertices) == len(original_vertices):
            return None, skinned_alive.IgnoreUndo

        self._locked_vertices = locked_vertices
        self.locks_changed.emit()
        return None, original_vertices

    # ------------------------------------------------------------------------------------------------------------------
    @set_vertices_locked.undoer
    def _undo_set_vertices_locked(self, vertices: ArrayLike, locked: bool, undo_data: NDArray[np.int64]) -> None:
        """
        Puts back the vertex locks which set_vertices_locked changed.

        Args:
            vertices: The vertices which were given.
            locked: What was set.
            undo_data: The vertices locked before.

        """
        self._locked_vertices = undo_data
        self.locks_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def locked_cells(self, bone: skinned_alive.Item) -> NDArray[np.int64]:
        """
        Returns the vertices whose single weight for a bone is locked. This does
        not include those locked as a whole vertex or a whole bone.

        Args:
            bone: The bone, which need not be one this skin uses.

        Returns:
            A sorted array of vertex ids.

        """
        return self._locked_cells.get(bone, np.zeros(0, dtype=np.int64)).copy()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Lock weights")
    def set_cells_locked(self, vertices: ArrayLike, bone: skinned_alive.Item, locked: bool) -> None:
        """
        Locks or unlocks the single weights of a bone on some vertices, for every
        layer. A deleted bone loses these locks.

        Args:
            vertices: The vertex ids.
            bone: The bone, which need not be one this skin uses.
            locked: True to lock them, False to unlock them.

        Returns:
            A pair of None for the caller and the vertices locked before as the
            undo data, or IgnoreUndo when that is unchanged.

        """
        vertices = self._to_vertex_ids(vertices=vertices)
        original_vertices = self.locked_cells(bone=bone)

        combine = np.union1d if locked else np.setdiff1d
        locked_vertices = combine(original_vertices, vertices)
        if len(locked_vertices) == len(original_vertices):
            return None, skinned_alive.IgnoreUndo

        self._apply_cell_locks(bone=bone, vertices=locked_vertices)
        return None, original_vertices

    # ------------------------------------------------------------------------------------------------------------------
    @set_cells_locked.undoer
    def _undo_set_cells_locked(
        self,
        vertices: ArrayLike,
        bone: skinned_alive.Item,
        locked: bool,
        undo_data: NDArray[np.int64],
    ) -> None:
        """
        Puts back the locks which set_cells_locked changed.

        Args:
            vertices: The vertices which were given.
            bone: The bone.
            locked: What was set.
            undo_data: The vertices locked before.

        """
        self._apply_cell_locks(bone=bone, vertices=undo_data)

    # ------------------------------------------------------------------------------------------------------------------
    def locked_weights_for(
        self,
        vertices: ArrayLike,
        bones: Sequence[skinned_alive.Item | None],
    ) -> NDArray[np.bool_]:
        """
        Returns which weights of some bones on some vertices are locked, whether
        by the vertex, by the bone or by themselves.

        Args:
            vertices: The vertex ids.
            bones: The bones, which need not be ones this skin uses. One given as
                None, as it was collected, has no locks of its own.

        Returns:
            An array of bools with one row per vertex and one column per bone.

        """
        vertices = self._to_vertex_ids(vertices=vertices)
        locked = np.zeros((len(vertices), len(bones)), dtype=bool)
        for column, bone in enumerate(bones):
            if bone is None:
                continue
            if self.is_bone_locked(bone=bone):
                locked[:, column] = True
            elif bone in self._locked_cells:
                locked[:, column] = np.isin(vertices, self._locked_cells[bone])

        locked[np.isin(vertices, self._locked_vertices)] = True
        return locked

    # -- Evaluation
    # ------------------------------------------------------------------------------------------------------------------
    def evaluate(self, mesh_data: MeshData) -> None:
        """
        Moves the positions and turns the corner normals of the mesh data, in
        place. Vertices with no weights are left as they are.

        Args:
            mesh_data: The mesh data to deform.

        """
        if not self._bones:
            return

        blended = self._blend_matrices(vertex_count=len(mesh_data.positions)).reshape(-1, 4, 4)

        # -- The bottom right of every skin matrix is one, so once blended it
        # -- holds the total weight
        weighted_vertices = np.flatnonzero(blended[:, 3, 3] > 0.0)

        self._move_positions(
            mesh_data=mesh_data,
            blended=blended,
            weighted_vertices=weighted_vertices,
        )
        self._turn_normals(
            mesh_data=mesh_data,
            blended=blended,
            weighted_vertices=weighted_vertices,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def skin_matrices_array(self) -> NDArray[np.float64]:
        """
        Returns the skin matrix of each bone, as an array of shape
        (bones, 4, 4). A bone which was garbage collected is given as all
        zeros, so that it adds nothing when the matrices are blended.

        Returns:
            A float64 array of skin matrices, one per bone index.

        """
        mesh = self._mesh_transform()
        mesh_inverse = mesh.world_matrix().inverse().raw()

        matrices = np.zeros((len(self._bones), 4, 4))
        for index, bone in enumerate(self.bones()):
            if bone is None:
                continue

            matrices[index] = mesh_inverse @ bone.world_matrix().raw() @ self._bind_matrices[index].raw()
        return matrices

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _on_bone_deleted(self, bone: skinned_alive.Item) -> None:
        """
        Unlocks a bone and removes it from the skin when it is deleted.

        Args:
            bone: The bone which was deleted.

        """
        self.set_bone_locked(bone=bone, locked=False)
        self.set_cells_locked(
            vertices=self.locked_cells(bone=bone),
            bone=bone,
            locked=False,
        )

        # -- The bone stays connected after it is removed, in case an undo
        # -- brings it back, so it may no longer be part of this skin
        if not self._uses_bone(bone=bone):
            return

        self._remove_bone_at(index=self.bone_index(bone=bone))

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Remove bone")
    def _remove_bone_at(self, index: int) -> None:
        """
        Removes the bone at an index along with its weights from every layer,
        then shares those weights among the other bones of each vertex.

        Args:
            index: The index of the bone to remove.

        """
        bones = self._bone_entries()
        bind_matrices = list(self._bind_matrices)
        del bones[index]
        del bind_matrices[index]

        # -- Drop the weights of the bone and close the gap it leaves
        weights = [
            np.delete(layer.weights, index, axis=1)
            for layer in self._layers
        ]
        self._set_skeleton(
            bones=bones,
            bind_matrices=bind_matrices,
            weights=weights,
        )

        # -- On the other layers the total weight of a vertex means something
        for layer in self._layers:
            if layer.sums_to_one:
                self._share_removed_weights(layer=layer)

    # ------------------------------------------------------------------------------------------------------------------
    def _share_removed_weights(self, layer: SkinLayer) -> None:
        """
        Makes the vertices of a layer add up to one again after a bone was taken
        away. The unlocked weights absorb what it had. A vertex with only locked
        ones left has them scaled, as the weight has to go somewhere.

        Args:
            layer: The layer.

        """
        vertices = self._vertices_not_adding_up_to_one(layer=layer)
        shared = self._weights_following_four_rules(
            layer=layer,
            vertices=vertices,
            columns=[],
            values=np.zeros((len(vertices), 0), dtype=np.float32),
        )
        only_locked = np.abs(shared.sum(axis=1) - 1.0) > SUM_TOLERANCE
        shared[only_locked] = normalised_weights(weights=shared[only_locked])

        self._set_weight_values(
            layer=layer,
            index=(vertices,),
            values=shared,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _vertices_not_adding_up_to_one(layer: SkinLayer) -> NDArray[np.int64]:
        """
        Returns the vertices which have weights on a layer that do not add up to
        one.

        Args:
            layer: The layer.

        Returns:
            A sorted array of vertex ids.

        """
        totals = layer.weights.sum(axis=1)
        return np.flatnonzero((totals > 0.0) & (np.abs(totals - 1.0) > SUM_TOLERANCE))

    # ------------------------------------------------------------------------------------------------------------------
    def _uses_bone(self, bone: skinned_alive.Item) -> bool:
        """
        Returns whether a bone is one of the bones of this skin.

        Args:
            bone: The bone to look for.

        Returns:
            True if it is, False otherwise.

        """
        return any(
            candidate is bone
            for candidate in self.bones()
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _watch_bone(self, bone: skinned_alive.Item) -> None:
        """
        Listens for a bone being deleted, unless it is already watched.

        Args:
            bone: The bone to watch.

        """
        if bone not in self._watched_bones:
            bone.deleted.connect(self._on_bone_deleted)
            self._watched_bones.add(bone)

    # ------------------------------------------------------------------------------------------------------------------
    def _apply_bone_lock(self, bone: skinned_alive.Item, locked: bool) -> None:
        """
        Stores whether a bone is locked.

        Args:
            bone: The bone.
            locked: Whether it is locked.

        """
        # -- A locked bone may not be one this skin uses, so it might not be
        # -- watched yet
        if locked:
            self._locked_bones.add(bone)
            self._watch_bone(bone=bone)
        else:
            self._locked_bones.discard(bone)

        self.locks_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _apply_cell_locks(self, bone: skinned_alive.Item, vertices: NDArray[np.int64]) -> None:
        """
        Stores which single weights of a bone are locked.

        Args:
            bone: The bone.
            vertices: The vertices they are on, sorted.

        """
        if len(vertices):
            self._locked_cells[bone] = vertices
            self._watch_bone(bone=bone)
        else:
            self._locked_cells.pop(bone, None)

        self.locks_changed.emit()

    # -- The Four Rules
    # ------------------------------------------------------------------------------------------------------------------
    def _set_weights_following_four_rules(
        self,
        layer: SkinLayer,
        vertices: NDArray[np.int64],
        columns: Sequence[int],
        values: NDArray[np.float32],
        is_set: NDArray[np.bool_] | None = None,
        sums_to_one: bool | None = None,
        influence_limit: int | None = None,
    ) -> None:
        """
        Changes weights. Every method which edits them ends up here, which is what
        makes sure that the rules are always followed.

        Args:
            layer: The layer to change.
            vertices: The vertices to change, which the layer must already have.
            columns: The bone index of each column of values.
            values: The new weights, with one row per vertex.
            is_set: Which of the values to set, or None for all of them.
            sums_to_one: Whether each vertex must add up to one, or None for what
                the layer needs.
            influence_limit: How many bones may have weight on a vertex, or None
                for what the preference says.

        """
        self._set_weight_values(
            layer=layer,
            index=(vertices,),
            values=self._weights_following_four_rules(
                layer=layer,
                vertices=vertices,
                columns=columns,
                values=values,
                is_set=is_set,
                sums_to_one=sums_to_one,
                influence_limit=influence_limit,
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _weights_following_four_rules(
        self,
        layer: SkinLayer,
        vertices: NDArray[np.int64],
        columns: Sequence[int],
        values: NDArray[np.float32],
        is_set: NDArray[np.bool_] | None = None,
        sums_to_one: bool | None = None,
        influence_limit: int | None = None,
    ) -> NDArray[np.float32]:
        """
        Works out what some vertices become when some of their weights are set,
        without changing them.

        Args:
            layer: The layer they are on.
            vertices: The vertices, which the layer must already have.
            columns: The bone index of each column of values.
            values: The new weights, with one row per vertex.
            is_set: Which of the values to set, or None for all of them.
            sums_to_one: Whether each vertex must add up to one, or None for what
                the layer needs.
            influence_limit: How many bones may have weight on a vertex, or None
                for what the preference says.

        Returns:
            The weights, with one row per vertex and one column per bone.

        """
        bones = self.bones()
        if influence_limit is None:
            influence_limit = self.influence_limit()
        result = np.empty((len(vertices), len(bones)), dtype=np.float32)

        # -- Some vertices at a time, as the sums need several times the memory
        # -- of the weights themselves
        step = max(1, self.weights_worked_out_at_once // max(1, len(bones)))
        for start in range(0, len(vertices), step):
            rows = slice(start, start + step)

            # -- Widen what is being set to every bone of the skin
            all_values = np.zeros_like(result[rows])
            all_values[:, columns] = values[rows]
            all_is_set = np.zeros(all_values.shape, dtype=bool)
            all_is_set[:, columns] = True if is_set is None else is_set[rows]

            result[rows] = weights_following_four_rules(
                current=layer.weights[vertices[rows]],
                values=all_values,
                is_set=all_is_set,
                locked=self.locked_weights_for(vertices=vertices[rows], bones=bones),
                influence_limit=influence_limit,
                sums_to_one=layer.sums_to_one if sums_to_one is None else sums_to_one,
            )
        return result

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _scaled_down_to_one(weights: NDArray[np.float32]) -> NDArray[np.float32]:
        """
        Returns the weights with any vertex which adds up to more than one scaled
        down to it, so that its bones keep their proportions.

        Args:
            weights: The weights, with one row per vertex and one column per bone.

        Returns:
            A new array of weights, the same shape as the one given.

        """
        totals = weights.sum(axis=1, keepdims=True)
        return weights / np.where(totals > 1.0 + SUM_TOLERANCE, totals, 1.0).astype(np.float32)

    # -- The changes themselves, which the methods above are built from.
    #
    # -- Whole arrays are replaced rather than changed, so the undo keeps the
    # -- old one without copying it. Changing some of the weights changes the
    # -- array in place, and the undo keeps only the values it replaced. Both
    # -- are safe together because steps are always undone in order, so an
    # -- array is back as it was by the time an older step needs it.
    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Change skin bones")
    def _set_skeleton(self, bones: list, bind_matrices: list, weights: list[NDArray[np.float32]]) -> None:
        """
        Sets the bones, their bind matrices and the weights of every layer, in
        layer order. Each bone is an item, or the weakref of a bone which has
        already been collected. The arguments hold the bones, so they stay
        alive while the step is in the history.

        Args:
            bones: The bones, as items or weakrefs.
            bind_matrices: One bind matrix per bone.
            weights: The new weights of each layer, in layer order.

        Returns:
            A pair of None for the caller and the previous bones, bind matrices
            and layer weights as the undo data.

        """
        original = (
            self._bone_entries(),
            self._bind_matrices,
            [
                (layer, layer.weights)
                for layer in self._layers
            ],
        )
        self._apply_skeleton(
            bones=bones,
            bind_matrices=bind_matrices,
            layer_weights=list(zip(self._layers, weights)),
        )
        return None, original

    # ------------------------------------------------------------------------------------------------------------------
    @_set_skeleton.undoer
    def _undo_set_skeleton(self, bones: list, bind_matrices: list, weights: list, undo_data: tuple) -> None:
        """
        Puts back the bones, bind matrices and weights which _set_skeleton replaced.

        Args:
            bones: The bones which were set.
            bind_matrices: The bind matrices which were set.
            weights: The weights which were set.
            undo_data: The previous bones, bind matrices and layer weights.

        """
        self._apply_skeleton(*undo_data)

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Change bind matrices")
    def _set_bind_matrices(self, bind_matrices: list[Matrix4]) -> None:
        """
        Sets the bind matrices, leaving the bones and the weights as they are.

        Args:
            bind_matrices: One bind matrix per bone.

        Returns:
            A pair of None for the caller and the previous bind matrices as the undo
            data.

        """
        original = self._bind_matrices
        self._apply_bind_matrices(bind_matrices=bind_matrices)
        return None, original

    # ------------------------------------------------------------------------------------------------------------------
    @_set_bind_matrices.undoer
    def _undo_set_bind_matrices(self, bind_matrices: list[Matrix4], undo_data: list[Matrix4]) -> None:
        """
        Puts back the bind matrices which _set_bind_matrices replaced.

        Args:
            bind_matrices: The bind matrices which were set.
            undo_data: The previous ones.

        """
        self._apply_bind_matrices(bind_matrices=undo_data)

    # ------------------------------------------------------------------------------------------------------------------
    def _apply_bind_matrices(self, bind_matrices: list[Matrix4]) -> None:
        """
        Stores the bind matrices and has the mesh worked out again.

        Args:
            bind_matrices: One bind matrix per bone.

        """
        self._bind_matrices = list(bind_matrices)
        self._blended_matrices = None
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _apply_skeleton(self, bones: list, bind_matrices: list, layer_weights: list) -> None:
        """
        Stores the bones, bind matrices and layer weights, connecting the
        deleted signal of any bone which is not already watched.

        Args:
            bones: The bones, as items or weakrefs.
            bind_matrices: One bind matrix per bone.
            layer_weights: Pairs of (layer, weights) to set.

        """
        # -- Hold every bone weakly, watching any new one for being deleted
        references = []
        for bone in bones:
            if isinstance(bone, weakref.ref):
                references.append(bone)
                continue

            references.append(weakref.ref(bone))
            self._watch_bone(bone=bone)

        self._bones = references
        self._bind_matrices = list(bind_matrices)
        for layer, weights in layer_weights:
            layer.weights = weights
        self._weights_changed()

    # ------------------------------------------------------------------------------------------------------------------
    def _bone_entries(self) -> list:
        """
        Returns each bone as its item, or its weakref when it has been
        collected, so that they can be given back to _set_skeleton

        Returns:
            A list with one item or weakref per bone index.

        """
        return [
            reference() or reference
            for reference in self._bones
        ]

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Change skin layers")
    def _set_layer_list(self, layers: list[SkinLayer]) -> None:
        """
        Replaces the list of layers.

        Args:
            layers: The new layers, lowest first.

        Returns:
            A pair of None for the caller and the previous list as the undo data.

        """
        original_layers = self._layers
        self._layers = list(layers)
        self._register_layer_parameters()
        self._weights_changed()
        return None, original_layers

    # ------------------------------------------------------------------------------------------------------------------
    @_set_layer_list.undoer
    def _undo_set_layer_list(self, layers: list[SkinLayer], undo_data: list[SkinLayer]) -> None:
        """
        Puts back the list of layers which _set_layer_list replaced.

        Args:
            layers: The layers which were set.
            undo_data: The previous layers.

        """
        self._layers = undo_data
        self._register_layer_parameters()
        self._weights_changed()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Set active skin layer")
    def _set_active_layer_name(self, layer_name: str) -> None:
        """
        Replaces the name of the active layer.

        Args:
            layer_name: The name of the layer to make active.

        Returns:
            A pair of None for the caller and the previous name as the undo data,
            or IgnoreUndo when the name is unchanged.

        """
        original_name = self._active_layer
        if original_name == layer_name:
            return None, skinned_alive.IgnoreUndo

        # -- This does not change any weights, so the resolved ones are correct
        self._active_layer = layer_name
        self.changed.emit()
        return None, original_name

    # ------------------------------------------------------------------------------------------------------------------
    @_set_active_layer_name.undoer
    def _undo_set_active_layer_name(self, layer_name: str, undo_data: str) -> None:
        """
        Puts back the active layer name which _set_active_layer_name replaced.

        Args:
            layer_name: The name which was set.
            undo_data: The previous name.

        """
        self._active_layer = undo_data
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _apply_layer_name(self, layer: SkinLayer, name: str) -> None:
        """
        Stores the name of a layer, along with everything which goes by it.

        Args:
            layer: The layer.
            name: Its new name.

        """
        if self._active_layer == layer.name:
            self._active_layer = name

        # -- The weights are the same, so the resolved ones are correct
        layer.name = name
        self._register_layer_parameters()
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Set weights")
    def _set_layer_weights(self, layer: SkinLayer, weights: NDArray[np.float32]) -> None:
        """
        Replaces the whole weights array of a layer.

        Args:
            layer: The layer to change.
            weights: The new weights array, which the layer keeps.

        Returns:
            A pair of None for the caller and the previous array as the undo data.

        """
        original_weights = layer.weights
        layer.weights = weights
        self._weights_changed()
        return None, original_weights

    # ------------------------------------------------------------------------------------------------------------------
    @_set_layer_weights.undoer
    def _undo_set_layer_weights(
        self,
        layer: SkinLayer,
        weights: NDArray[np.float32],
        undo_data: NDArray[np.float32],
    ) -> None:
        """
        Puts back the weights array which _set_layer_weights replaced.

        Args:
            layer: The layer which was changed.
            weights: The weights which were set.
            undo_data: The previous weights array.

        """
        layer.weights = undo_data
        self._weights_changed()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Set weights")
    def _set_weight_values(self, layer: SkinLayer, index: tuple, values: NDArray[np.float32]) -> None:
        """
        Sets layer.weights[index] = values, changing the array in place

        Args:
            layer: The layer to change.
            index: The numpy index of the weights to set.
            values: The new values.

        Returns:
            A pair of None for the caller and a copy of the replaced values as
            the undo data, or IgnoreUndo when the values are unchanged.

        """
        original_values = layer.weights[index].copy()
        if np.array_equal(original_values, values):
            return None, skinned_alive.IgnoreUndo

        layer.weights[index] = values
        self._weights_changed(vertices=self._vertices_of_index(index=index))
        return None, original_values

    # ------------------------------------------------------------------------------------------------------------------
    @_set_weight_values.undoer
    def _undo_set_weight_values(
        self,
        layer: SkinLayer,
        index: tuple,
        values: NDArray[np.float32],
        undo_data: NDArray[np.float32],
    ) -> None:
        """
        Puts back the values which _set_weight_values replaced.

        Args:
            layer: The layer which was changed.
            index: The numpy index of the weights which were set.
            values: The values which were set.
            undo_data: The replaced values.

        """
        layer.weights[index] = undo_data
        self._weights_changed(vertices=self._vertices_of_index(index=index))

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _vertices_of_index(index: tuple) -> NDArray[np.int64] | None:
        """
        Gives the vertices which a numpy index of some weights is for.

        Args:
            index: The index.

        Returns:
            The vertex ids, or None when it is not a list of them.

        """
        vertices = np.asarray(index[0]) if isinstance(index[0], (int, np.integer, np.ndarray)) else None
        if vertices is None or vertices.dtype == bool:
            return None
        return vertices.reshape(-1).astype(np.int64)

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Set layer mask")
    def _set_layer_mask(self, layer: SkinLayer, mask: NDArray[np.float32]) -> None:
        """
        Replaces the mask of a layer.

        Args:
            layer: The layer to change.
            mask: The new mask, which the layer keeps.

        Returns:
            A pair of None for the caller and the previous mask as the undo data,
            or IgnoreUndo when nothing would change.

        """
        changed = np.flatnonzero(layer.mask_values() != mask)
        if not len(changed):
            return None, skinned_alive.IgnoreUndo

        original_mask = layer.mask
        # -- One which hides nothing is the same as never having been painted
        layer.mask = mask if (mask < 1.0).any() else None
        self._weights_changed(vertices=changed)
        return None, original_mask

    # ------------------------------------------------------------------------------------------------------------------
    @_set_layer_mask.undoer
    def _undo_set_layer_mask(
        self,
        layer: SkinLayer,
        mask: NDArray[np.float32],
        undo_data: NDArray[np.float32] | None,
    ) -> None:
        """
        Puts back the mask which _set_layer_mask replaced.

        Args:
            layer: The layer which was changed.
            mask: The mask which was set.
            undo_data: The previous mask, or None if there was none.

        """
        layer.mask = undo_data
        self._weights_changed()

    # ------------------------------------------------------------------------------------------------------------------
    def _create_layer(self, layer_name: str, layer_type: str, weights: NDArray[np.float32]) -> SkinLayer:
        """
        Creates a layer of the given type, which tells this skin when its
        alpha changes.

        Args:
            layer_name: The name of the layer.
            layer_type: The type of the layer, one of layer_types.
            weights: The weights of the layer.

        Returns:
            The new layer, raising ValueError if there is no such layer type.

        """
        layer_class = skin_layer_factory().request(layer_type)
        if layer_class is None or skin_layer_factory().is_disabled(layer_type):
            raise ValueError(
                f"There is no skin layer type called {layer_type!r}, "
                f"use one of {SkinTrait.layer_types()}",
            )
        layer = layer_class(layer_name, weights)
        layer.parameters["alpha"].changed.connect(self._on_layer_alpha_changed)
        return layer

    # ------------------------------------------------------------------------------------------------------------------
    def _on_layer_alpha_changed(self, *args: Any) -> None:
        """
        Marks the resolved weights out of date when the alpha of a layer
        changes, whether it was set or the parameter driving it changed.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self._weights_changed()

    # ------------------------------------------------------------------------------------------------------------------
    def _register_layer_parameters(self) -> None:
        """
        Makes the alpha parameter of every layer but the base layer available
        on this trait as layer.<name>.alpha, taking away those of removed
        layers. The base layer is always fully used, so it has none.

        """
        for label in self.parameter_labels():
            if label.startswith("layer."):
                self.remove_parameter(label)

        for layer in self._layers[1:]:
            self.register_parameter(f"layer.{layer.name}.alpha", layer.parameters["alpha"])

    # ------------------------------------------------------------------------------------------------------------------
    def _layer(self, layer_name: str | None) -> SkinLayer:
        """
        Returns the named layer, or the active layer if no name is given.

        Args:
            layer_name: The name of the layer, or None.

        Returns:
            The layer, raising KeyError if there is no layer with that name.

        """
        if layer_name is None:
            layer_name = self._active_layer

        for layer in self._layers:
            if layer.name == layer_name:
                return layer
        raise KeyError(f"There is no skin layer called {layer_name!r}")

    # ------------------------------------------------------------------------------------------------------------------
    def _validate_not_base(self, layer_name: str) -> None:
        """
        Raises ValueError if the given name is the base layer, which cannot be
        removed, renamed, moved or given an alpha.

        Args:
            layer_name: The name of the layer to check.

        """
        if layer_name == self.base_layer:
            raise ValueError("The base layer cannot be removed, renamed, moved or given an alpha")

    # ------------------------------------------------------------------------------------------------------------------
    def _weights_changed(self, vertices: NDArray[np.int64] | None = None) -> None:
        """
        Marks the resolved weights out of date and emits changed.

        Args:
            vertices: The vertices which changed, or None for all of them.

        """
        # -- Everything which affects the resolved weights calls this afterwards
        if vertices is None:
            self._resolved_weights = None
            self._stale_vertices = []
            self._blended_matrices = None
        elif self._resolved_weights is not None:
            self._stale_vertices.append(vertices)
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _resolve_weights(self) -> NDArray[np.float32]:
        """
        Returns every layer combined and normalised. This is not a copy, so do
        not change it.

        Returns:
            The resolved weights, with one row per vertex and one column per bone.

        """
        # -- Only combine the layers again when something has changed
        if self._resolved_weights is None:
            self._resolved_weights = self._combine_layers(vertices=slice(None))
            self._stale_vertices = []
            return self._resolved_weights

        if self._stale_vertices:
            vertices = np.unique(np.concatenate(self._stale_vertices))
            self._stale_vertices = []
            self._resolved_weights[vertices] = self._combine_layers(vertices=vertices)
            if self._blended_matrices is not None:
                matrices, blended = self._blended_matrices
                vertices = vertices[vertices < len(blended)]
                blended[vertices] = self._resolved_weights[vertices] @ matrices
        return self._resolved_weights

    # ------------------------------------------------------------------------------------------------------------------
    def _combine_layers(self, vertices: NDArray[np.int64] | slice) -> NDArray[np.float32]:
        """
        Combines every layer for some of the vertices.

        Args:
            vertices: The vertex ids, or a slice of them.

        Returns:
            Their weights, with one row per vertex and one column per bone.

        """
        # -- Start from the base layer and combine each layer above it in turn,
        # -- skipping those which are not used at all
        base, *others = self._layers
        weights = normalised_weights(weights=base.weights[vertices])
        for layer in others:
            if layer.alpha > 0.0:
                weights = layer.combine(weights, vertices=vertices)

        # -- A vertex may only have weights on a layer which is partly see
        # -- through, so make sure that it still adds up to one
        return normalised_weights(weights=weights) if others else weights

    # ------------------------------------------------------------------------------------------------------------------
    def _blend_matrices(self, vertex_count: int) -> NDArray[np.float64]:
        """
        Blends the bones into one matrix per vertex, by treating each matrix as a row
        of 16 values. Only the vertices whose weights changed are blended again for as
        long as the bones stay where they are.

        Args:
            vertex_count: How many vertices the mesh has. Those which have never been
                given weights have no row.

        Returns:
            The matrices, shape (V, 16). Do not change them.

        """
        matrices = self.skin_matrices_array().reshape(-1, 16)
        weights = self._resolve_weights()[:vertex_count]
        if self._blended_matrices is not None:
            used, blended = self._blended_matrices
            if len(blended) == len(weights) and np.array_equal(used, matrices):
                return blended

        blended = weights @ matrices
        self._blended_matrices = (matrices, blended)
        return blended

    # ------------------------------------------------------------------------------------------------------------------
    def _mesh_transform(self) -> skinned_alive.ItemTrait:
        """
        Returns the transform trait of the mesh this skin deforms.

        Returns:
            The TransformTrait of the mesh, raising RuntimeError if there is no mesh.

        """
        mesh = self.item().mesh()
        if mesh is None:
            raise RuntimeError("The skin has no mesh, add it to the deformer stack of one first")
        return mesh.trait("transform")

    # ------------------------------------------------------------------------------------------------------------------
    def _compute_bind_matrix(self, bone: skinned_alive.Item) -> Matrix4:
        """
        Returns the bind matrix of a bone at the current base pose of the bone
        and the mesh.

        Args:
            bone: The bone to bind.

        Returns:
            inverse(bone_base_world) * mesh_base_world.

        """
        mesh = self._mesh_transform()
        return bone.base_world_matrix().inverse() @ mesh.base_world_matrix()

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _move_positions(
        mesh_data: MeshData,
        blended: NDArray[np.float64],
        weighted_vertices: NDArray[np.intp],
    ) -> None:
        """
        Moves each vertex by its own matrix: rotate and scale, then translate

        Args:
            mesh_data: The mesh data whose positions are moved in place.
            blended: One blended skin matrix per vertex.
            weighted_vertices: The indices of the vertices which have weights.

        """
        mesh_data.positions[weighted_vertices] = SkinTrait._moved_positions(
            positions=mesh_data.positions[weighted_vertices],
            matrices=blended[weighted_vertices],
        )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _moved_positions(positions: NDArray, matrices: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Works out where positions go, each with its own matrix.

        Args:
            positions: The positions.
            matrices: One blended skin matrix for each, none with a total weight of zero.

        Returns:
            A new array of positions.

        """
        moved = np.einsum("vij,vj->vi", matrices[:, :3, :3], positions)
        moved += matrices[:, :3, 3]

        # -- Dividing by the total weight stops weights which are not normalised
        # -- from pulling the vertex towards the origin
        return moved / matrices[:, 3, 3, np.newaxis]

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _turn_normals(
        mesh_data: MeshData,
        blended: NDArray[np.float64],
        weighted_vertices: NDArray[np.intp],
    ) -> None:
        """
        Turns each corner normal by the matrix of its vertex

        Args:
            mesh_data: The mesh data whose corner normals are turned in place.
            blended: One blended skin matrix per vertex.
            weighted_vertices: The indices of the vertices which have weights.

        """
        if np.isnan(mesh_data.corner_normals).all():
            return

        # -- An uneven scale would tilt a normal off the surface if it was
        # -- turned by the blended matrix. The cross products of the axes give
        # -- a matrix which keeps it at a right angle.
        x, y, z = (
            blended[:, :3, axis]
            for axis in range(3)
        )
        normal_matrices = np.stack([np.cross(y, z), np.cross(z, x), np.cross(x, y)], axis=-1)

        # -- Find the corners whose vertex has weights, and the vertex of each
        is_weighted = np.zeros(len(mesh_data.positions), dtype=bool)
        is_weighted[weighted_vertices] = True
        corners = np.flatnonzero(is_weighted[mesh_data.face_vertex_indices])
        corner_vertices = mesh_data.face_vertex_indices[corners]

        turned = np.einsum("cij,cj->ci", normal_matrices[corner_vertices], mesh_data.corner_normals[corners])
        lengths = np.linalg.norm(turned, axis=1)

        # -- This is also False for normals which are not set, as those are NaN
        usable = lengths > 0.0
        mesh_data.corner_normals[corners[usable]] = turned[usable] / lengths[usable, np.newaxis]

    # ------------------------------------------------------------------------------------------------------------------
    def _ensure_vertex(self, vertex_id: int) -> None:
        """
        Grows every layer so that it holds the given vertex.

        Args:
            vertex_id: The index of the vertex which must exist.

        """
        if vertex_id < 0:
            raise IndexError(f"Vertex {vertex_id} is out of range")

        if vertex_id < len(self._layers[0].weights):
            return

        # -- Growing copies every weight, so make room for the whole mesh at once
        mesh = self.item().mesh()
        self._match_vertex_counts(vertex_count=max(vertex_id + 1, mesh.vertex_count() if mesh is not None else 0))

    # ------------------------------------------------------------------------------------------------------------------
    def _match_vertex_counts(self, vertex_count: int = 0) -> None:
        """
        Gives every layer the same number of vertices, which is at least the
        given number. New vertices have no weights.

        Args:
            vertex_count: The least number of vertices every layer should have.

        """
        vertex_count = max(
            vertex_count,
            *(
                len(layer.weights)
                for layer in self._layers
            ),
        )

        # -- Pad any layer which is short with rows of no weights
        for layer in self._layers:
            missing = vertex_count - len(layer.weights)
            if not missing:
                continue

            no_weights = np.zeros((missing, len(self._bones)), dtype=np.float32)
            self._set_layer_weights(
                layer=layer,
                weights=np.vstack([layer.weights, no_weights]),
            )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _to_weights(weights: ArrayLike) -> NDArray[np.float32]:
        """
        Returns a checked float32 copy of a single weight, a list or a table

        Args:
            weights: A single weight, a list of weights or a table of weights.

        Returns:
            A float32 array copy, raising ValueError if any weight is negative or not a number.

        """
        weights = np.array(weights, dtype=np.float32)
        if not np.all(weights >= 0.0):
            raise ValueError("Weights must be numbers which are not negative")
        return weights

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _to_vertex_ids(vertices: ArrayLike) -> NDArray[np.int64]:
        """
        Returns vertex ids as a flat array.

        Args:
            vertices: The vertex ids.

        Returns:
            An int64 array, raising IndexError if any id is negative.

        """
        vertices = np.asarray(vertices, dtype=np.int64).reshape(-1)
        if (vertices < 0).any():
            raise IndexError(f"Vertex {vertices.min()} is out of range")
        return vertices

    # -- Saving
    # ------------------------------------------------------------------------------------------------------------------
    def serialise(self) -> dict:
        """
        Returns the bones by guid, their bind matrices, every layer with its
        type, alpha, mask and weights, the active layer and the locks. The stack it
        is in is saved by the hierarchical trait.

        Returns:
            A dictionary which can be saved as JSON.

        """
        # -- A bone which was collected cannot be referred to, so it is left
        # -- out along with its column of weights
        bones = self.bones()
        kept = [
            index
            for index, bone in enumerate(bones)
            if bone is not None
        ]

        return {
            "bones": [
                bones[index].guid()
                for index in kept
            ],
            "bind_matrices": [
                self._bind_matrices[index].tolist()
                for index in kept
            ],
            "layers": [
                {
                    "name": layer.name,
                    "type": layer.identifier,
                    "alpha": layer.alpha,
                    "mask": layer.mask_values().tolist() if self.has_painted_mask(layer_name=layer.name) else None,
                    "weights": layer.weights[:, kept].tolist(),
                }
                for layer in self._layers
            ],
            "active_layer": self._active_layer,
            "locked_bones": sorted(
                bone.guid()
                for bone in self._locked_bones
            ),
            "locked_vertices": self._locked_vertices.tolist(),
            "locked_cells": {
                bone.guid(): self._locked_cells[bone].tolist()
                for bone in sorted(self._locked_cells, key=lambda bone: bone.guid())
            },
        }

    # ------------------------------------------------------------------------------------------------------------------
    def deserialise(self, data: dict) -> list[str]:
        """
        Rebuilds the bones, bind matrices, layers and locks. Bones are found by guid,
        so they must already be in the scene. The weights have a column for
        each bone, so the skin cannot be rebuilt without all of them, and a
        bone which cannot be found raises.

        The weights are those which were saved. Files from before the Four Rules
        may have vertices which do not add up to one, and these are normalised
        unless they have locks. That does not change how the mesh deforms.

        Args:
            data: A dictionary given by serialise.

        Returns:
            A message for each locked bone which is not in the scene, as only
            its lock is left out.

        """
        scene = self.item().scene()
        bones = [
            scene.find_item(guid)
            for guid in data["bones"]
        ]

        missing = [
            guid
            for guid, bone in zip(data["bones"], bones)
            if bone is None
        ]
        if missing:
            raise ValueError(f"{self.item()}: the skin cannot be loaded without its bones {', '.join(missing)}")

        layers = []
        for entry in data["layers"]:
            weights = np.array(entry["weights"], dtype=np.float32).reshape(len(entry["weights"]), len(bones))
            layer = self._create_layer(
                layer_name=entry["name"],
                layer_type=entry["type"],
                weights=weights,
            )

            # -- Files from before layers had masks do not have these
            if entry.get("mask") is not None:
                layer.mask = np.clip(np.array(entry["mask"], dtype=np.float32), 0.0, 1.0)
            layers.append(layer)
        self._layers = layers
        self._register_layer_parameters()

        # -- Set once the layers are in place. A driven alpha is left to its driver.
        for layer, entry in zip(layers, data["layers"]):
            alpha = layer.parameters["alpha"]
            if not alpha.is_driven():
                alpha.set(float(entry["alpha"]))

        self._active_layer = data["active_layer"]

        # -- Holds the bones weakly, connects their deleted signals and marks the
        # -- resolved weights out of date
        self._apply_skeleton(
            bones=bones,
            bind_matrices=[
                Matrix4(matrix)
                for matrix in data["bind_matrices"]
            ],
            layer_weights=[],
        )

        self._locked_vertices = np.unique(self._to_vertex_ids(vertices=data["locked_vertices"]))

        messages = []
        for guid in data["locked_bones"]:
            bone = scene.find_item(guid)
            if bone is None:
                messages.append(f"{self.item()}: the lock of the bone {guid} was left out, as it is not in the scene")
                continue
            self._apply_bone_lock(bone=bone, locked=True)

        # -- Files from before single weights could be locked do not have these
        for guid, vertices in data.get("locked_cells", {}).items():
            bone = scene.find_item(guid)
            if bone is None:
                messages.append(f"{self.item()}: the locked weights of the bone {guid} were left out, "
                                f"as it is not in the scene")
                continue
            self._apply_cell_locks(
                bone=bone,
                vertices=np.unique(self._to_vertex_ids(vertices=vertices)),
            )

        for layer in self._layers:
            if layer.sums_to_one:
                vertices = self._vertices_not_adding_up_to_one(layer=layer)
                vertices = vertices[~self.locked_weights_for(vertices=vertices, bones=self.bones()).any(axis=1)]
                layer.weights[vertices] = normalised_weights(weights=layer.weights[vertices])
        self._weights_changed()

        return messages

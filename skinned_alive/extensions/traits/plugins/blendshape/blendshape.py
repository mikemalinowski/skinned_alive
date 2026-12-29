import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

import skinned_alive
from skinned_alive import resources
from skinned_alive.lib import MeshData
from skinned_alive.lib.types.mesh import face_normals
from skinned_alive.lib.vector import normalised
from . import ui
from .target import BlendshapeTarget


# ----------------------------------------------------------------------------------------------------------------------
class BlendshapeTrait(skinned_alive.ItemTrait):
    """
    Moves the vertices of a mesh towards other shapes of it, such as a smile.
    Each shape is a target, with an amount which says how much of it is used:

        position = position before + the sum of (offset * amount) of each target

    A target holds offsets rather than positions, so the targets can be used
    together, and on top of whatever the deformers before this one have done. The
    offsets are in the space of the mesh, so a blendshape should be evaluated
    before a skin. After one it would move a posed mesh in the directions of the
    rest pose.

    An amount is a parameter, called target.<name>.amount, so something else can
    drive it. It is usually from 0 to 1 but is not limited to that.
    """
    identifier = "blendshape"
    icon = resources.icon("blendshape")

    required_traits = [
        "deformer",
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        Creates the blendshape with no targets.

        Args:
            *args: Passed on to ItemTrait.
            **kwargs: Passed on to ItemTrait.

        """
        super().__init__(*args, **kwargs)

        # -- Replaced rather than changed, so that undo can keep the old list
        self._targets: list[BlendshapeTarget] = []

    # -- Evaluation
    # ------------------------------------------------------------------------------------------------------------------
    def dependent_signals(self) -> list:
        """
        Returns the signals which mean the result has changed: those of the
        deformer, and changed, which is also emitted when an amount changes.

        Returns:
            A list of signals.

        """
        return self.item().trait("deformer").dependent_signals() + [
            self.changed,
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def evaluate(self, mesh_data: MeshData) -> None:
        """
        Moves the vertices by the amount of each target which is used, and turns
        their normals with the surface. A target may have vertices the mesh no
        longer has, which are left out.

        Args:
            mesh_data: The data to deform.

        """
        used = [
            (target, amount)
            for target, amount in (
                (target, target.amount.get())
                for target in self._targets
            )
            if amount != 0.0 and len(target.vertices)
        ]
        if not used:
            return

        positions_before = mesh_data.positions.copy()
        for target, amount in used:
            exists = target.vertices < len(positions_before)
            mesh_data.positions[target.vertices[exists]] += target.offsets_at(amount=amount)[exists]
        self._turn_normals(
            mesh_data=mesh_data,
            positions_before=positions_before,
        )

    # -- Ui
    # ------------------------------------------------------------------------------------------------------------------
    def ui(self) -> ui.BlendshapeTargetsWidget:
        """
        Gives the targets and their amounts as a widget.

        Returns:
            A new BlendshapeTargetsWidget for this blendshape.

        """
        return ui.BlendshapeTargetsWidget(blendshape=self)

    # ------------------------------------------------------------------------------------------------------------------
    def skins_evaluated_before(self) -> list[skinned_alive.Item]:
        """
        Finds the skins which come before this in its deformer stack, and so pose
        the mesh before the targets move it.

        Returns:
            The skin items, which there should usually be none of.

        """
        stack = self.item().trait("hierarchical").parent()
        if stack is None or not stack.has_trait("deformer_stack"):
            return []
        deformers = stack.trait("deformer_stack").deformers()
        return [
            deformer
            for deformer in deformers[:deformers.index(self.item())]
            if deformer.has_trait("skin")
        ]

    # -- Targets
    # ------------------------------------------------------------------------------------------------------------------
    def targets(self) -> list[str]:
        """
        Returns the name of every target.

        Returns:
            The names, in order. The order does not change the result.

        """
        return [
            target.name
            for target in self._targets
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def has_target(self, target_name: str) -> bool:
        """
        Returns whether there is a target with the given name.

        Args:
            target_name: The name to look for.

        Returns:
            True if there is.

        """
        return target_name in self.targets()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Add blendshape target")
    def add_target(
        self,
        target_name: str,
        offsets: ArrayLike,
        full_amounts: Sequence[float] = (1.0,),
        vertices: ArrayLike | None = None,
        amount: float = 0.0,
    ) -> None:
        """
        Adds a target after the others.

        Args:
            target_name: The name of the target, which no other may have.
            offsets: How far each vertex moves, in the space of the mesh, as
                (vertices, 3). A target with in-betweens has (shapes, vertices, 3).
            full_amounts: The amount at which each shape is reached.
            vertices: The id of each vertex in offsets, or None when they are for
                every vertex in order.
            amount: How much of the target to use.

        """
        self._validate_new_name(target_name=target_name)
        target = self._create_target(
            name=target_name,
            offsets=offsets,
            full_amounts=full_amounts,
            vertices=vertices,
            amount=amount,
        )
        self._set_target_list(targets=self._targets + [target])

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Add blendshape target")
    def add_target_from_mesh(self, mesh: skinned_alive.Item, target_name: str | None = None) -> str:
        """
        Adds a target with the shape another mesh has now. Where that mesh is in
        the scene makes no difference. The target keeps the shape, so the mesh can
        be changed or deleted afterwards.

        Args:
            mesh: The mesh, with the same number of vertices as the one this
                deforms. A ValueError is raised if it has not.
            target_name: The name of the target, or None for the name of the mesh.

        Returns:
            The name of the target.

        """
        deformed_mesh = self.item().trait("deformer").mesh()
        if deformed_mesh is None:
            raise ValueError("The blendshape has no mesh to compare the shape with")
        rest_positions = deformed_mesh.get_mesh_data().positions
        shape_positions = mesh.get_deformed_data().positions
        if len(rest_positions) != len(shape_positions):
            raise ValueError(
                f"{mesh.name()} has {len(shape_positions)} vertices, "
                f"and {deformed_mesh.name()} has {len(rest_positions)}",
            )

        target_name = target_name or mesh.name() or "target"
        self.add_target(
            target_name=target_name,
            offsets=shape_positions - rest_positions,
        )
        return target_name

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Remove blendshape target")
    def remove_target(self, target_name: str) -> None:
        """
        Removes a target along with its shape.

        Args:
            target_name: The name of the target.

        """
        removed = self._target(target_name=target_name)
        remaining = [
            target
            for target in self._targets
            if target is not removed
        ]
        self._set_target_list(targets=remaining)

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Rename blendshape target")
    def rename_target(self, target_name: str, new_name: str) -> None:
        """
        Renames a target. Its amount is found by the new name, and stays connected
        to its driver.

        Args:
            target_name: The name of the target.
            new_name: The new name, which no other target may have.

        Returns:
            A pair of None for the caller and the target with its previous name
            as the undo data, or IgnoreUndo when the name is unchanged.

        """
        target = self._target(target_name=target_name)
        if new_name == target_name:
            return None, skinned_alive.IgnoreUndo

        self._validate_new_name(target_name=new_name)
        self._apply_target_name(target=target, name=new_name)
        return None, (target, target_name)

    # ------------------------------------------------------------------------------------------------------------------
    @rename_target.undoer
    def _undo_rename_target(self, target_name: str, new_name: str, undo_data: tuple) -> None:
        """
        Gives a target back the name it had before rename_target.

        Args:
            target_name: The name it had.
            new_name: The name it was given.
            undo_data: The target and its previous name.

        """
        target, previous_name = undo_data
        self._apply_target_name(target=target, name=previous_name)

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set blendshape target order")
    def set_target_order(self, target_names: Sequence[str]) -> None:
        """
        Changes the order the targets are listed in, which does not change the
        result.

        Args:
            target_names: The name of every target, in their new order.

        """
        if sorted(target_names) != sorted(self.targets()):
            raise ValueError(f"The order needs every target once, got {list(target_names)}")
        ordered = [
            self._target(target_name=target_name)
            for target_name in target_names
        ]
        if ordered != self._targets:
            self._set_target_list(targets=ordered)

    # -- Amounts
    # ------------------------------------------------------------------------------------------------------------------
    def get_target_amount(self, target_name: str) -> float:
        """
        Returns how much of a target is used.

        Args:
            target_name: The name of the target.

        Returns:
            The amount, which comes from the driver if there is one.

        """
        return self._target(target_name=target_name).amount.get()

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Set blendshape target amount")
    def set_target_amount(self, target_name: str, amount: float) -> None:
        """
        Sets how much of a target is used. A RuntimeError is raised if something
        drives the amount.

        Args:
            target_name: The name of the target.
            amount: The amount, where 0 is none of it and 1 is all of it.

        """
        amount = float(amount)
        if not math.isfinite(amount):
            raise ValueError(f"An amount must be a number, got {amount}")
        self._target(target_name=target_name).amount.set(amount)

    # ------------------------------------------------------------------------------------------------------------------
    def amount_parameter(self, target_name: str) -> Any:
        """
        Returns the parameter which holds the amount of a target, for driving it.
        It stays the same when the target is renamed.

        Args:
            target_name: The name of the target.

        Returns:
            The float parameter.

        """
        return self._target(target_name=target_name).amount

    # -- Shapes
    # ------------------------------------------------------------------------------------------------------------------
    def get_target_full_amounts(self, target_name: str) -> list[float]:
        """
        Returns the amount at which each shape of a target is reached. One with no
        in-betweens usually has only 1.

        Args:
            target_name: The name of the target.

        Returns:
            The amounts, lowest first.

        """
        return list(self._target(target_name=target_name).full_amounts)

    # ------------------------------------------------------------------------------------------------------------------
    def target_offsets_array(self, target_name: str, vertex_count: int) -> NDArray[np.float64]:
        """
        Returns how far each shape of a target moves every vertex.

        Args:
            target_name: The name of the target.
            vertex_count: How many vertices to give, which is usually how many the
                mesh has.

        Returns:
            A new (shapes, vertices, 3) array, with the shapes in the order of
            get_target_full_amounts.

        """
        target = self._target(target_name=target_name)
        offsets = np.zeros((len(target.full_amounts), vertex_count, 3), dtype=np.float64)
        exists = target.vertices < vertex_count
        offsets[:, target.vertices[exists]] = target.offsets[:, exists]
        return offsets

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Change blendshape targets")
    def _set_target_list(self, targets: list[BlendshapeTarget]) -> None:
        """
        Replaces the list of targets.

        Args:
            targets: The new targets.

        Returns:
            A pair of None for the caller and the previous list as the undo data.

        """
        original_targets = self._targets
        self._apply_target_list(targets=targets)
        return None, original_targets

    # ------------------------------------------------------------------------------------------------------------------
    @_set_target_list.undoer
    def _undo_set_target_list(self, targets: list[BlendshapeTarget], undo_data: list[BlendshapeTarget]) -> None:
        """
        Puts back the list of targets which _set_target_list replaced.

        Args:
            targets: The targets which were set.
            undo_data: The previous targets.

        """
        self._apply_target_list(targets=undo_data)

    # ------------------------------------------------------------------------------------------------------------------
    def _apply_target_list(self, targets: list[BlendshapeTarget]) -> None:
        """
        Stores the list of targets, along with their parameters.

        Args:
            targets: The targets.

        """
        self._targets = list(targets)
        self._register_amounts()
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _apply_target_name(self, target: BlendshapeTarget, name: str) -> None:
        """
        Stores the name of a target, along with what goes by it.

        Args:
            target: The target.
            name: Its new name.

        """
        target.name = name
        self._register_amounts()
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _register_amounts(self) -> None:
        """
        Makes the amount of every target available on this trait as
        target.<name>.amount, taking away those of removed targets.

        """
        for label in self.parameter_labels():
            if label.startswith("target."):
                self.remove_parameter(label)

        for target in self._targets:
            self.register_parameter(f"target.{target.name}.amount", target.amount)

    # ------------------------------------------------------------------------------------------------------------------
    def _create_target(self, **kwargs: Any) -> BlendshapeTarget:
        """
        Creates a target which tells this blendshape when its amount changes.

        Args:
            **kwargs: Passed on to BlendshapeTarget.

        Returns:
            The target, which is not in the list yet.

        """
        target = BlendshapeTarget(**kwargs)
        target.amount.changed.connect(self._on_amount_changed)
        return target

    # ------------------------------------------------------------------------------------------------------------------
    def _on_amount_changed(self, *args: Any) -> None:
        """
        Says that the result has changed, whether the amount was set or its driver
        changed.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _target(self, target_name: str) -> BlendshapeTarget:
        """
        Finds a target.

        Args:
            target_name: The name of the target.

        Returns:
            The target, raising KeyError if there is none with that name.

        """
        for target in self._targets:
            if target.name == target_name:
                return target
        raise KeyError(f"There is no blendshape target called {target_name!r}")

    # ------------------------------------------------------------------------------------------------------------------
    def _validate_new_name(self, target_name: str) -> None:
        """
        Raises ValueError if a target can not be given a name.

        Args:
            target_name: The name.

        """
        if not target_name:
            raise ValueError("A blendshape target must have a name")
        if self.has_target(target_name=target_name):
            raise ValueError(f"There is already a blendshape target called {target_name!r}")

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _turn_normals(mesh_data: MeshData, positions_before: NDArray[np.float64]) -> None:
        """
        Turns each corner normal as the surface round its vertex has turned.
        Working them out again would lose the hard edges, and any normals which
        were made by hand.

        Args:
            mesh_data: The mesh data, which has the new positions. Its corner
                normals are turned in place.
            positions_before: The positions the corner normals are for.

        """
        # -- Those which have not been set are NaN, and stay so
        corners = np.flatnonzero(np.isfinite(mesh_data.corner_normals).all(axis=1))
        if not len(corners):
            return

        before, after = (
            _vertex_normals(mesh_data=mesh_data, positions=positions)
            for positions in (positions_before, mesh_data.positions)
        )

        # -- Only where the surface has turned, and where it has a direction
        turned = (before != after).any(axis=1) & before.any(axis=1) & after.any(axis=1)
        corner_vertices = mesh_data.face_vertex_indices[corners]
        corners = corners[turned[corner_vertices]]
        corner_vertices = mesh_data.face_vertex_indices[corners]

        # -- The rotation which takes one direction straight to the other. A surface
        # -- which was turned right over has no such rotation, so its normals are
        # -- turned round.
        normals = mesh_data.corner_normals[corners]
        axes = np.cross(before, after)[corner_vertices]
        cosines = np.einsum("vi,vi->v", before, after)[corner_vertices, np.newaxis]
        is_over = cosines[:, 0] < -1.0 + 1e-9
        along_axis = np.einsum("ci,ci->c", axes, normals)[:, np.newaxis]
        rotated = (
            normals * cosines
            + np.cross(axes, normals)
            + axes * along_axis / np.where(is_over[:, np.newaxis], 1.0, 1.0 + cosines)
        )
        rotated[is_over] = -normals[is_over]
        mesh_data.corner_normals[corners] = rotated

    # -- Saving
    # ------------------------------------------------------------------------------------------------------------------
    def serialise(self) -> dict:
        """
        Returns every target with its shapes and its amount. An amount which is
        driven is saved as it is seen, as what drives it is not saved here.

        Returns:
            A dictionary which can be saved as JSON.

        """
        return {
            "targets": [
                {
                    "name": target.name,
                    "amount": target.amount.get(),
                    "full_amounts": list(target.full_amounts),
                    "vertices": target.vertices.tolist(),
                    "offsets": target.offsets.tolist(),
                }
                for target in self._targets
            ],
        }

    # ------------------------------------------------------------------------------------------------------------------
    def deserialise(self, data: dict) -> list[str]:
        """
        Rebuilds the targets.

        Args:
            data: A dictionary given by serialise.

        Returns:
            An empty list, as nothing can be missing.

        """
        targets = [
            self._create_target(
                name=entry["name"],
                offsets=np.array(entry["offsets"], dtype=np.float64).reshape(
                    len(entry["full_amounts"]),
                    len(entry["vertices"]),
                    3,
                ),
                full_amounts=entry["full_amounts"],
                vertices=entry["vertices"],
                amount=float(entry["amount"]),
            )
            for entry in data["targets"]
        ]
        self._apply_target_list(targets=targets)
        return []


# ----------------------------------------------------------------------------------------------------------------------
def _vertex_normals(mesh_data: MeshData, positions: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Works out which way the surface faces at every vertex.

    Args:
        mesh_data: The mesh data whose faces to use.
        positions: The positions to use.

    Returns:
        A (vertices, 3) array of unit normals, which are zero where there are no
        faces.

    """
    corner_faces = np.repeat(np.arange(len(mesh_data.face_vertex_counts)), mesh_data.face_vertex_counts)
    corner_normals = face_normals(mesh_data=mesh_data, positions=positions)[corner_faces]
    totals = np.stack(
        [
            np.bincount(
                mesh_data.face_vertex_indices,
                weights=corner_normals[:, axis],
                minlength=len(positions),
            )
            for axis in range(3)
        ],
        axis=1,
    )
    return normalised(vectors=totals)

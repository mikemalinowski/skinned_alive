"""
What the transform tools move, rotate and scale, for each selection type they
work on. The tools know nothing about items or vertices: they ask a targets
class to capture the selection, then hand it world space deltas to apply.

    targets = TARGETS_BY_SELECTION_TYPE["objects"]()
    capture = targets.capture(selection=scene.selection())

    with skinned_alive.undo_suspended():
        targets.apply(capture=capture, world_delta=delta)   # a preview
        targets.restore(capture=capture)                    # and back again

A delta is always applied to what was captured, never to where things are now,
so applying a growing delta while dragging never drifts.

To let the tools work on another selection type, give it an entry in
TARGETS_BY_SELECTION_TYPE.
"""
import dataclasses
from collections.abc import Callable
from typing import Any

import numpy as np

import skinned_alive

# -- Every whole item which can be moved: bones, transforms and meshes with no
# -- skin. They are of whichever selection type changed last, as whole items are
# -- selected both on their own and as bones.
OBJECTS = "objects"


# ----------------------------------------------------------------------------------------------------------------------
def skinned_meshes(selection: Any) -> list:
    """
    Gives the selected meshes which a skin places, so that moving them would do
    nothing the user can see.

    Args:
        selection: The selection of the scene.

    Returns:
        The items.

    """
    return [
        item
        for item in skinned_alive.library("transforms").selected_items(selection=selection)
        if _is_skinned(item=item)
    ]


# ----------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class Reference:
    """
    The matrices of one element which the pivot can take its axes from: the
    first or last element selected.
    """

    # -- The element's own world matrix, for the Local space
    world_matrix: np.ndarray

    # -- The world matrix of what the element is relative to, for the Parent
    # -- space: the parent item of an item, or the mesh of a vertex
    parent_matrix: np.ndarray

    # -- For the Layer space, the world matrix of the transform layer below the active
    # -- one of an item, then the active layer relative to that, and the same as its
    # -- alpha fades it. A vertex has no layers, so for one they are relative to its mesh.
    layer_below_matrix: np.ndarray
    layer_matrix: np.ndarray
    faded_layer_matrix: np.ndarray

    # -- The order an item is rotated in, or None for a vertex, which has no rotation
    # -- or scale
    rotation_order: str | None = None

    # -- The angles on the active layer of an item, in degrees
    stored_rotation: np.ndarray | None = None


# ----------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class Capture:
    """
    The selection as it was when captured. The pivot is worked out from it, and
    every delta is applied to it.
    """

    # -- The world position of every element, in the order they were selected
    positions: np.ndarray

    # -- The first and last elements selected
    first: Reference
    last: Reference

    # -- Whatever the targets class needs to apply a delta and to put things
    # -- back. Only the targets class which made the capture reads it.
    data: Any

    # -- The last item selected which is not below another selected one, or None for
    # -- vertices
    last_uncarried: Reference | None = None


# ----------------------------------------------------------------------------------------------------------------------
class ItemTargets:
    """
    Transforms whole items with a transform trait, such as bones, by changing
    the active layer of each. An item whose parent, or anything further up, is
    also selected is carried by it, so it is not moved a second time. It still
    counts towards the pivot.

    When the children are kept, what is directly below a moved item and is not
    selected is put back where it was, by changing its own active layer. Then only an
    item directly below a selected one is carried.

    When each item has a pivot of its own, a carried item is changed as well, on top of
    what its parent does to it. So turning a chain of bones curls it.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def capture(
        self,
        selection: Any,
        keep_children: bool = False,
        include_carried: bool = False,
    ) -> Capture | None:
        """
        Captures the selected items as they are now, other than meshes with a skin.

        Args:
            selection: The selection of the scene.
            keep_children: Whether what is directly below them stays where it is in
                the world.
            include_carried: Whether an item carried by another is changed too, for
                apply_to_each.

        Returns:
            The Capture, or None if nothing with a transform is selected.

        """
        transforms = skinned_alive.library("transforms")
        items = [
            item
            for item in transforms.selected_items(selection=selection)
            if not _is_skinned(item=item)
        ]
        if not items:
            return None

        selected = set(items)

        # -- {item: (layer name, position, euler rotation, scale)} for the items
        # -- which are moved, so they can be put back exactly as they were
        start_values = {}
        world_matrices = {}
        for item in items:
            world_matrices[item] = item.trait("transform").world_matrix().raw().copy()

            # -- An item which is not selected stays when the children are kept, so
            # -- it carries nothing
            if keep_children:
                is_carried = item.parent() in selected
            else:
                is_carried = _has_selected_ancestor(item=item, selected=selected)
            if include_carried or not is_carried:
                start_values[item] = _layer_values(item=item)

        # -- The same, for the children which are put back
        kept_values = {}
        if keep_children:
            for item in items:
                for child in item.children():
                    if child not in selected and child.has_trait("transform"):
                        kept_values[child] = _layer_values(item=child)
                        world_matrices[child] = child.trait("transform").world_matrix().raw().copy()

        # -- There always is one, as not everything can be below something else
        last_uncarried = next(
            item
            for item in reversed(items)
            if not _has_selected_ancestor(item=item, selected=selected)
        )

        positions = np.array(
            [
                world_matrices[item][:3, 3]
                for item in items
            ],
            dtype=np.float64,
        )

        return Capture(
            positions=positions,
            first=self._reference(item=items[0], world_matrix=world_matrices[items[0]]),
            last=self._reference(item=items[-1], world_matrix=world_matrices[items[-1]]),
            last_uncarried=self._reference(item=last_uncarried, world_matrix=world_matrices[last_uncarried]),
            data={
                "selected": items,
                "start_values": start_values,
                "kept_values": kept_values,
                "world_matrices": world_matrices,
            },
        )

    # ------------------------------------------------------------------------------------------------------------------
    def problems(self, capture: Capture) -> list[str]:
        """
        Takes out what can not be moved, such as when its transform layer is muted,
        and the children which can not be put back.

        Args:
            capture: What capture() gave.

        Returns:
            What to tell the user.

        """
        transforms = skinned_alive.library("transforms")
        start_values = capture.data["start_values"]
        movable = transforms.movable(items=start_values)
        capture.data["start_values"] = {
            item: start_values[item]
            for item in movable.items
        }

        # -- Nothing has to be put back below what does not move
        moving = set(movable.items)
        for item in transforms.parents_first(items=capture.data["selected"]):
            if item.parent() in moving:
                moving.add(item)
        kept_values = {
            child: values
            for child, values in capture.data["kept_values"].items()
            if child.parent() in moving
        }

        # -- A mesh with a skin can be put back, as that is not moving it
        keepable = transforms.movable(items=kept_values, with_skinned=True)
        capture.data["kept_values"] = {
            child: kept_values[child]
            for child in keepable.items
        }
        problems = list(movable.problems)
        stuck = [
            child
            for child in kept_values
            if child not in capture.data["kept_values"]
        ]
        if stuck:
            names = transforms.names_text(items=stuck)
            problems.append(f"{names} can not be kept in place, as the active transform layer is muted or driven")
        elif keepable.warnings:
            problems.append("Children are only kept in part, as the active transform layer is not at full strength")
        return problems

    # ------------------------------------------------------------------------------------------------------------------
    def has_anything_to_move(self, capture: Capture) -> bool:
        """
        Says whether a drag would do anything.

        Args:
            capture: What capture() gave.

        Returns:
            True if there is something which can be moved.

        """
        return bool(capture.data["start_values"])

    # ------------------------------------------------------------------------------------------------------------------
    def apply(self, capture: Capture, world_delta: np.ndarray) -> None:
        """
        Moves each captured item by a world space delta, from where it was
        when captured, and puts back the children which are kept. Bones moved on the
        base layer move the bind pose, so no mesh changes its shape.

        Args:
            capture: What capture() gave.
            world_delta: The 4x4 world space change, applied as
                world_delta @ start world matrix.

        """
        self._place(
            capture=capture,
            matrix_of=lambda item: world_delta @ capture.data["world_matrices"][item],
        )

    # ------------------------------------------------------------------------------------------------------------------
    def references(self, capture: Capture) -> dict:
        """
        Gives the matrices of each item which is changed, to work out a pivot for each.
        Call it before the first change.

        Args:
            capture: What capture() gave.

        Returns:
            {item: Reference}.

        """
        if "references" not in capture.data:
            capture.data["references"] = {
                item: self._reference(item=item, world_matrix=capture.data["world_matrices"][item])
                for item in capture.data["start_values"]
            }
        return capture.data["references"]

    # ------------------------------------------------------------------------------------------------------------------
    def apply_to_each(self, capture: Capture, world_deltas: dict) -> None:
        """
        As apply, with a change of its own for each item. What is below another item
        which moves goes along with it as well.

        Args:
            capture: What capture() gave, with include_carried.
            world_deltas: {item: the 4x4 world space change}, for each of references(),
                from how things were at the start.

        """
        transforms = skinned_alive.library("transforms")
        references = self.references(capture=capture)

        def matrix_of(item: Any) -> np.ndarray:
            """
            Gives where an item goes, once its parent is in place.

            """
            start_parent = references[item].parent_matrix
            carried = transforms.parent_world_matrix(item=item) @ np.linalg.inv(start_parent)
            return carried @ world_deltas[item] @ capture.data["world_matrices"][item]

        self._place(capture=capture, matrix_of=matrix_of)

    # ------------------------------------------------------------------------------------------------------------------
    def _place(self, capture: Capture, matrix_of: Callable[[Any], np.ndarray]) -> None:
        """
        Puts each captured item in its new place, and the kept children back.

        Args:
            capture: What capture() gave.
            matrix_of: Given an item whose parent is already in place, gives its new
                world matrix.

        """
        transforms = skinned_alive.library("transforms")
        world_matrices = capture.data["world_matrices"]

        # -- Read once, before the first move, as a capture is also made to place the
        # -- gizmo in every frame
        if "shapes" not in capture.data:
            capture.data["shapes"] = transforms.rest_shapes(scene=next(iter(world_matrices)).scene())

        # -- Each is set relative to its parent, so that has to be in its place first
        start_values = capture.data["start_values"]
        for item in transforms.parents_first(items=[*start_values, *capture.data["kept_values"]]):
            transforms.set_world_matrix(
                item=item,
                matrix=matrix_of(item) if item in start_values else world_matrices[item],
            )
        capture.data["shapes"].keep()

    # ------------------------------------------------------------------------------------------------------------------
    def restore(self, capture: Capture) -> None:
        """
        Puts every captured item back exactly as it was, value by value, so
        nothing is lost to turning a matrix back into an euler rotation.

        Args:
            capture: What capture() gave.

        """
        for item, values in [*capture.data["start_values"].items(), *capture.data["kept_values"].items()]:
            layer_name, position, rotation, scale = values
            transform = item.trait("transform")
            transform.set_position(position=position, layer_name=layer_name)
            transform.set_euler_rotation(euler_rotation=rotation, layer_name=layer_name)
            transform.set_scale(scale=scale, layer_name=layer_name)
        if "shapes" in capture.data:
            capture.data["shapes"].keep()

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _reference(item: Any, world_matrix: np.ndarray) -> Reference:
        """
        Builds the reference for an item.

        Args:
            item: The item.
            world_matrix: Its world matrix.

        Returns:
            The Reference.

        """
        transform = item.trait("transform")
        layer_name = transform.active_layer() or transform.base_layer
        transforms = skinned_alive.library("transforms")
        layer_below_matrix, layer_matrix, faded_layer_matrix = transforms.active_layer_matrices(item=item)
        return Reference(
            world_matrix=world_matrix,
            parent_matrix=transforms.parent_world_matrix(item=item),
            layer_below_matrix=layer_below_matrix,
            layer_matrix=layer_matrix,
            faded_layer_matrix=faded_layer_matrix,
            rotation_order=transform.get_rotation_order(layer_name=layer_name),
            stored_rotation=transform.get_euler_rotation(layer_name=layer_name).raw().copy(),
        )


# ----------------------------------------------------------------------------------------------------------------------
class VertexTargets:
    """
    Transforms the selected vertices of meshes by changing their rest
    positions, in mesh space. The pivot comes from where the vertices are
    drawn, after their deformers.

    The vertex selection keeps its ids sorted, so the first and last vertex
    are the lowest and highest ids, of the first and last mesh selected.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def capture(self, selection: Any, keep_children: bool = False) -> Capture | None:
        """
        Captures the selected vertices as they are now.

        Args:
            selection: The selection of the scene.
            keep_children: Not used, as nothing is below a vertex.

        Returns:
            The Capture, or None if no vertices are selected.

        """
        # -- {item: (mesh world matrix, vertex ids, rest positions of every vertex)}
        meshes = {}
        world_positions = []
        for item, vertex_ids in selection.get("vertices").items():
            if not item.has_traits(["mesh", "transform"]) or not len(vertex_ids):
                continue

            mesh = item.trait("mesh")
            world_matrix = item.trait("transform").world_matrix().raw().copy()
            rest_positions = np.asarray(mesh.get_vertex_positions(), dtype=np.float64).reshape(-1, 3)
            deformed_positions = np.asarray(mesh.get_deformed_positions(), dtype=np.float64).reshape(-1, 3)

            meshes[item] = (world_matrix, np.asarray(vertex_ids), rest_positions)
            world_positions.append(
                _transform_points(
                    points=deformed_positions[vertex_ids],
                    matrix=world_matrix,
                ),
            )

        if not meshes:
            return None

        positions = np.concatenate(world_positions)
        first_item = next(iter(meshes))
        last_item = list(meshes)[-1]

        return Capture(
            positions=positions,
            first=self._reference(
                item=first_item,
                world_matrix=meshes[first_item][0],
                position=positions[0],
            ),
            last=self._reference(
                item=last_item,
                world_matrix=meshes[last_item][0],
                position=positions[-1],
            ),
            data=meshes,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def problems(self, capture: Capture) -> list[str]:
        """
        Every selected vertex can be moved.

        Args:
            capture: What capture() gave.

        Returns:
            Nothing.

        """
        return []

    # ------------------------------------------------------------------------------------------------------------------
    def has_anything_to_move(self, capture: Capture) -> bool:
        """
        A capture of vertices is only made when there are some.

        Args:
            capture: What capture() gave.

        Returns:
            True.

        """
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def apply(self, capture: Capture, world_delta: np.ndarray) -> None:
        """
        Moves the captured vertices by a world space delta, from where they
        were when captured. The delta is taken into each mesh's own space.

        Args:
            capture: What capture() gave.
            world_delta: The 4x4 world space change.

        """
        for item, (world_matrix, vertex_ids, rest_positions) in capture.data.items():
            mesh_delta = np.linalg.inv(world_matrix) @ world_delta @ world_matrix

            positions = rest_positions.copy()
            positions[vertex_ids] = _transform_points(
                points=rest_positions[vertex_ids],
                matrix=mesh_delta,
            )
            item.trait("mesh").set_vertex_positions(positions=positions)

    # ------------------------------------------------------------------------------------------------------------------
    def restore(self, capture: Capture) -> None:
        """
        Puts the rest positions of every captured mesh back.

        Args:
            capture: What capture() gave.

        """
        for item, (_, _, rest_positions) in capture.data.items():
            item.trait("mesh").set_vertex_positions(positions=rest_positions)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _reference(item: Any, world_matrix: np.ndarray, position: np.ndarray) -> Reference:
        """
        Builds the reference for a vertex: it has the axes of its mesh, at its
        own position. Its parent is the mesh itself.

        Args:
            item: The mesh item.
            world_matrix: The mesh's world matrix.
            position: The vertex's world position.

        Returns:
            The Reference.

        """
        vertex_matrix = world_matrix.copy()
        vertex_matrix[:3, 3] = position
        in_mesh = np.linalg.pinv(world_matrix) @ vertex_matrix
        return Reference(
            world_matrix=vertex_matrix,
            parent_matrix=world_matrix.copy(),
            layer_below_matrix=world_matrix.copy(),
            layer_matrix=in_mesh,
            faded_layer_matrix=in_mesh,
        )


# -- What the transform tools offer to work on, and what transforms each
TARGETS_BY_SELECTION_TYPE = {
    OBJECTS: ItemTargets,
    "vertices": VertexTargets,
}


# ----------------------------------------------------------------------------------------------------------------------
def _is_skinned(item: Any) -> bool:
    """
    Says whether an item is a mesh which a skin places.

    Args:
        item: The item.

    Returns:
        True if it is.

    """
    return item.has_trait("mesh") and bool(skinned_alive.library("skinning").skins_on_mesh(mesh=item))


# ----------------------------------------------------------------------------------------------------------------------
def _layer_values(item: Any) -> tuple:
    """
    Reads the active layer of an item, so that it can be put back exactly.

    Args:
        item: An item with a transform.

    Returns:
        (layer name, position, euler rotation, scale).

    """
    transform = item.trait("transform")
    layer_name = transform.active_layer() or transform.base_layer
    return (
        layer_name,
        transform.get_position(layer_name=layer_name),
        transform.get_euler_rotation(layer_name=layer_name),
        transform.get_scale(layer_name=layer_name),
    )


# ----------------------------------------------------------------------------------------------------------------------
def _has_selected_ancestor(item: Any, selected: set) -> bool:
    """
    Says whether anything above an item is selected too.

    Args:
        item: The item.
        selected: The selected items.

    Returns:
        True if a parent, or anything further up, is selected.

    """
    parent = item.parent()
    while parent is not None:
        if parent in selected:
            return True
        parent = parent.parent()
    return False


# ----------------------------------------------------------------------------------------------------------------------
def _transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """
    Moves points by an affine 4x4 matrix.

    Args:
        points: An (n, 3) array of positions.
        matrix: The 4x4 matrix.

    Returns:
        An (n, 3) array of the moved positions.

    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return points @ matrix[:3, :3].T + matrix[:3, 3]

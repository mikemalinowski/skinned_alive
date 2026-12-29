"""
What the plugins for transforms share: aiming, mirroring and aligning, left and right
names, targets, and working in the bind pose.
"""
import re
import weakref
from collections.abc import Iterable
from typing import Any, NamedTuple

import numpy as np

import skinned_alive
from skinned_alive import constants, preferences
from skinned_alive.lib.types.transform import Matrix4

SIDE_NAMES = "transforms.names.sides"

# -- A direction shorter than this does not point anywhere
SHORTEST_DIRECTION = 1e-9

# -- What a name may be made of, which suits FBX and game engines
ALLOWED_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


# ----------------------------------------------------------------------------------------------------------------------
class RestShapes:
    """
    Remembers where the bones and meshes of every skin are at rest, given by
    TransformsLibrary.rest_shapes before moving anything. Moving a bone on the base
    layer moves the bind pose, so keep() then binds the skins to match and no mesh
    changes its shape. Moves on any other layer are left to deform.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, scene: Any):
        """
        Reads the skins as they are now.

        Args:
            scene: The scene.

        """
        self._matrices: dict[Any, Matrix4] = {}
        self._bind_matrices: dict[Any, list[Matrix4]] = {}
        for item in scene.all_with_trait("skin"):
            skin = item.trait("skin")
            self._bind_matrices[skin] = skin.bind_matrices()
            for used in [*skin.bones(), item.mesh()]:
                if used is not None and used not in self._matrices:
                    self._matrices[used] = used.base_world_matrix()

    # ------------------------------------------------------------------------------------------------------------------
    def keep(self) -> None:
        """
        Binds the skins to where the bones are at rest now. It always works from what
        was read at the start, so it can be called throughout a drag, and gives back
        exactly what there was once everything is back in its place.

        """
        for skin, bind_matrices in self._bind_matrices.items():
            skin.rebind_moved_bones(
                previous_matrices=self._matrices,
                previous_bind_matrices=bind_matrices,
            )


# ----------------------------------------------------------------------------------------------------------------------
class BindPose:
    """
    Works in the bind pose for a while, given by TransformsLibrary.bind_pose. Leaving
    puts every layer back as it was, apart from what has been changed since.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, library: "TransformsLibrary", scene: Any):
        """
        Changes nothing until it is entered.

        Args:
            library: The library.
            scene: The scene.

        """
        self._library = library
        self._scene = scene

        # -- What to put back: {(trait, layer name): alpha} and {trait: active layer}
        self._alphas: dict[tuple[Any, str], float] = {}
        self._active: dict[Any, str] = {}

    # ------------------------------------------------------------------------------------------------------------------
    def enter(self) -> tuple[str, list[str]]:
        """
        Goes to the bind pose. It can be entered again, such as after an undo has gone
        back to before it was.

        Returns:
            Why it can not be done, or empty when it was. Then the names of the layers
            which were muted and had moved something.

        """
        owners = [
            item.trait(trait_type)
            for trait_type in ("transform_stack", "transform")
            for item in self._scene.items_with_traits(trait_type)
        ]
        active = {
            owner: owner.active_layer()
            for owner in owners
            if owner.active_layer() not in (None, "base")
        }
        alphas = {
            (owner, layer_name): owner.get_layer_alpha(layer_name=layer_name)
            for owner in owners
            for layer_name in owner.layers()
            if layer_name != "base"
        }
        identity = Matrix4()
        posed = {
            layer_name
            for owner in owners
            if owner.identifier == "transform"
            for layer_name in owner.layers()[1:]
            if owner.matrix(layer_name=layer_name) != identity
        }

        problem, muted = self._library.enter_bind_pose(scene=self._scene)
        if problem:
            return problem, []

        # -- The first time is what to go back to
        for key, alpha in alphas.items():
            if alpha > 0.0:
                self._alphas.setdefault(key, alpha)
        for owner, layer_name in active.items():
            self._active.setdefault(owner, layer_name)
        return "", [
            layer_name
            for layer_name in muted
            if layer_name in posed
        ]

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Leave bind pose")
    def leave(self) -> None:
        """
        Puts the layers back. One which is gone, or which the user has brought back
        or made active in the meantime, is left alone.

        """
        for (owner, layer_name), alpha in self._alphas.items():
            if layer_name not in owner.layers() or owner.get_layer_alpha(layer_name=layer_name) != 0.0:
                continue
            if not owner.parameter(f"layer.{layer_name}.alpha").is_driven():
                owner.set_layer_alpha(layer_name=layer_name, alpha=alpha)

        for owner, layer_name in self._active.items():
            if owner.active_layer() in (None, "base") and layer_name in owner.layers():
                owner.set_active_layer(layer_name)
        self._alphas.clear()
        self._active.clear()


# ----------------------------------------------------------------------------------------------------------------------
class Movable(NamedTuple):
    """
    Which of some items can be moved, given by TransformsLibrary.movable.
    """
    items: list

    # -- Why each of the others can not be, and anything to know about these
    problems: list[str]
    warnings: list[str]


# ----------------------------------------------------------------------------------------------------------------------
class TransformTarget:
    """
    Somewhere for a tool to aim at or match, which is an item with a transform or some
    vertices. It is a reference, so moving it after it was stored still works, and it
    does not keep the items alive.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, item: Any = None, vertices: dict | None = None):
        """
        Stores one or the other.

        Args:
            item: The item, or None for vertices.
            vertices: {mesh item: vertex ids}, or None for an item.

        """
        self._item = weakref.ref(item) if item is not None else None
        self._vertices = [
            (weakref.ref(mesh), np.asarray(ids, dtype=np.int64))
            for mesh, ids in (vertices or {}).items()
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def is_valid(self, scene: Any) -> bool:
        """
        Says whether everything in it is still in the scene.

        Args:
            scene: The scene.

        Returns:
            True if it can be used.

        """
        references = [self._item] if self._item is not None else [
            reference
            for reference, _ in self._vertices
        ]
        items = [
            reference()
            for reference in references
        ]
        if not all(
            item is not None and scene.find_item(item.guid()) is item
            for item in items
        ):
            return False
        return all(
            ids.max() < reference().trait("mesh").vertex_count()
            for reference, ids in self._vertices
        )

    # ------------------------------------------------------------------------------------------------------------------
    def item(self) -> Any:
        """
        Gives the item.

        Returns:
            The item, or None when it is vertices.

        """
        return self._item() if self._item is not None else None

    # ------------------------------------------------------------------------------------------------------------------
    def matrix(self) -> np.ndarray:
        """
        Gives where it is in the world. An item is where it shows. Vertices are at
        the middle of their bounds at rest, with no rotation or scale of their own.

        Returns:
            The 4x4 matrix.

        """
        if self._item is not None:
            return self._item().trait("transform").world_matrix().raw().copy()

        matrix = np.eye(4)
        matrix[:3, 3] = skinned_alive.library("transforms").vertex_middle(
            vertices={
                reference(): ids
                for reference, ids in self._vertices
            },
        )
        return matrix

    # ------------------------------------------------------------------------------------------------------------------
    def text(self) -> str:
        """
        Says what it is.

        Returns:
            Such as "spine_02" or "12 vertices of body".

        """
        if self._item is not None:
            return skinned_alive.library("transforms").name_of(item=self._item())

        count = sum(
            len(ids)
            for _, ids in self._vertices
        )
        meshes = " and ".join(
            skinned_alive.library("transforms").name_of(item=reference())
            for reference, _ in self._vertices
        )
        return f"{count:,} {'vertex' if count == 1 else 'vertices'} of {meshes}"


# ----------------------------------------------------------------------------------------------------------------------
class TransformsLibrary(skinned_alive.Library):
    """
    Changes where items are in the world, whatever parents and layers they have, and
    holds the maths and the rules which the transform and creation tools share.

    Positions are column vectors, so a world matrix is the parent's times the local
    one, and up is +Y.
    """
    identifier = "transforms"
    required_libraries = ["skinning"]

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=SIDE_NAMES,
            label="Left and Right",
            default_value="_l _r, _L _R, _LF _RT, L_ R_, l_ r_",
            ui_type="table",
            options=["Left", "Right"],
        ),
    ]

    # -- {what is stored and shown: (column of a matrix, direction)}
    AXES = {
        "+X": (0, 1.0),
        "-X": (0, -1.0),
        "+Y": (1, 1.0),
        "-Y": (1, -1.0),
        "+Z": (2, 1.0),
        "-Z": (2, -1.0),
    }

    # -- {what is stored and shown: the axis across the plane}
    PLANES = {
        "YZ": 0,
        "XZ": 1,
        "XY": 2,
    }

    # -- Behaviour lets the same rotation values pose both sides. Orientation keeps the
    # -- axes pointing the same way in the world.
    STYLES = {
        "behaviour": "Behaviour",
        "orientation": "Orientation",
    }

    # -- Items
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def name_of(item: Any) -> str:
        """
        Gives what to call an item in a message.

        Args:
            item: The item.

        Returns:
            Its name.

        """
        return item.name() or "an unnamed item"

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def selected_items(selection: Any) -> list:
        """
        Gives the selected items which have a transform. Bones and transforms are
        selected apart from each other, so these are of whichever changed last.

        Args:
            selection: The selection of a scene.

        Returns:
            The items, where the last is the active one.

        """
        return [
            item
            for item in selection.last_items(include_components=False)
            if item.has_trait("transform")
        ]

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def is_plain(item: Any) -> bool:
        """
        Says whether an item is a transform and nothing else, such as a guide.

        Args:
            item: The item.

        Returns:
            True if it is, so False for a bone or a mesh.

        """
        return item.has_trait("transform") and not set(item.assigned_traits()) - {
            constants.DEFAULT_TRAIT,
            "hierarchical",
            "transform",
        }

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def parents_first(items: Iterable) -> list:
        """
        Puts items in an order where none comes before something above it.

        Args:
            items: The items.

        Returns:
            The items, which otherwise keep their order.

        """
        depths = {}
        for item in items:
            depth, parent = 0, item.parent()
            while parent is not None:
                depth, parent = depth + 1, parent.parent()
            depths[item] = depth
        return sorted(depths, key=depths.get)

    # ------------------------------------------------------------------------------------------------------------------
    def movable(self, items: Iterable, with_skinned: bool = False) -> Movable:
        """
        Finds which items a tool can move on their active layer.

        Args:
            items: The items, each with a transform.
            with_skinned: Whether meshes with a skin can be moved, such as to put
                them back after their parent has moved.

        Returns:
            Those it can, and what to tell the user.

        """
        movable, faded = [], 0
        skinned, hidden, driven, flat = [], [], [], []
        for item in items:
            transform = item.trait("transform")
            layer_name = transform.active_layer() or transform.base_layer
            alpha = 1.0 if layer_name == transform.base_layer else transform.get_layer_alpha(layer_name=layer_name)
            if (
                not with_skinned
                and item.has_trait("mesh")
                and skinned_alive.library("skinning").skins_on_mesh(mesh=item)
            ):
                skinned.append(item)
            elif alpha <= 0.0:
                hidden.append(item)
            elif self.is_layer_driven(item=item, layer_name=layer_name):
                driven.append(item)
            elif np.linalg.matrix_rank(self.parent_world_matrix(item=item)[:3, :3]) < 3:
                flat.append(item)
            else:
                movable.append(item)
                faded += alpha < 1.0

        warnings = []
        if faded:
            warnings.append("the active transform layer is not at full strength, so they only move part of the way")
        return Movable(
            items=movable,
            problems=[
                f"{self.names_text(items=stuck)} {reason}"
                for stuck, reason in (
                    (skinned, "can not be moved, as a skin places it"),
                    (hidden, "can not be moved, as the active transform layer is muted"),
                    (driven, "can not be moved, as something else drives it"),
                    (flat, "can not be moved, as its parent has a scale of zero"),
                )
                if stuck
            ],
            warnings=warnings,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def is_layer_driven(item: Any, layer_name: str) -> bool:
        """
        Says whether something drives a layer of an item, so that it can not be set.

        Args:
            item: The item.
            layer_name: The layer.

        Returns:
            True if its position, rotation or scale is driven.

        """
        transform = item.trait("transform")
        prefix = "" if layer_name == transform.base_layer else f"layer.{layer_name}."
        return any(
            transform.parameter(f"{prefix}{label}").is_driven()
            for label in ("position", "rotation", "scale")
        )

    # ------------------------------------------------------------------------------------------------------------------
    def names_text(self, items: list, most: int = 3) -> str:
        """
        Lists the names of some items, for a message.

        Args:
            items: The items.
            most: How many to name before the rest are only counted.

        Returns:
            Such as "a, b and 4 more".

        """
        names = ", ".join(
            self.name_of(item=item)
            for item in items[:most]
        )
        return f"{names} and {len(items) - most} more" if len(items) > most else names

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def target_from_selection(selection: Any) -> TransformTarget | None:
        """
        Makes a target from whatever was selected last.

        Args:
            selection: The selection of a scene.

        Returns:
            The active item or the selected vertices, or None when there are neither.

        """
        if selection.last_type() == "vertices":
            return TransformTarget(vertices=selection.get("vertices"))

        items = skinned_alive.library("transforms").selected_items(selection=selection)
        if items:
            return TransformTarget(item=items[-1])
        vertices = selection.get("vertices")
        return TransformTarget(vertices=vertices) if vertices else None

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def vertex_middle(vertices: dict) -> np.ndarray:
        """
        Gives the middle of the bounds of some vertices at rest. Unlike their mean
        it is not pulled towards where they are dense.

        Args:
            vertices: {mesh item: vertex ids}.

        Returns:
            The world position.

        """
        positions = np.concatenate(
            [
                skinned_alive.library("skinning").rest_positions(mesh=mesh)[ids]
                for mesh, ids in vertices.items()
            ],
        )
        return (positions.min(axis=0) + positions.max(axis=0)) / 2.0

    # -- Names
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def side_pair(name: str) -> tuple[str, str] | None:
        """
        Finds which side a name is on. A side only counts between underscores or at
        an end, so "_l" is in "hand_l" and "hand_l_end" but not in "hand_leg".

        Args:
            name: The name.

        Returns:
            What says the side, such as "_L", and what it would be on the other side.
            None for a name with no side, such as "spine".

        """
        for row in preferences.get_preference(preference_id=SIDE_NAMES).split(","):
            sides = row.split()
            if len(sides) != 2:
                continue
            for side, other in (sides, reversed(sides)):
                if re.search(TransformsLibrary.side_pattern(side=side), name):
                    return side, other
        return None

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def side_pattern(side: str) -> str:
        """
        Makes the pattern which finds a side in a name, only between underscores or at
        an end.

        Args:
            side: What says the side, such as "_L" or "L_".

        Returns:
            The regular expression.

        """
        before = "" if side.startswith("_") else "(?<![^_])"
        after = "" if side.endswith("_") else "(?=_|$)"
        return f"{before}{re.escape(side)}{after}"

    # ------------------------------------------------------------------------------------------------------------------
    def counterpart_name(self, name: str) -> str | None:
        """
        Gives the name of the same thing on the other side.

        Args:
            name: The name.

        Returns:
            The name, or None for one with no side.

        """
        pair = self.side_pair(name=name)
        if pair is None:
            return None
        side, other = pair
        return re.sub(self.side_pattern(side=side), lambda match: other, name)

    # ------------------------------------------------------------------------------------------------------------------
    def counterpart(self, item: Any) -> Any:
        """
        Finds the same thing on the other side. A bone is only matched by a bone.

        Args:
            item: The item.

        Returns:
            The item, or None if there is none.

        """
        name = self.counterpart_name(name=item.name())
        for other in item.scene().items_with_traits("transform") if name else []:
            if other.name() == name and other.has_trait("bone") == item.has_trait("bone"):
                return other
        return None

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def allowed_name(name: str) -> str:
        """
        Makes a name out of one which may have come from another program.

        Args:
            name: The name, such as "rig:hand 1".

        Returns:
            It with _ for whatever is not allowed, such as "rig_hand_1".

        """
        name = re.sub(r"[^A-Za-z0-9_]", "_", name)
        return f"_{name}" if name[:1].isdigit() else name

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def name_problem(scene: Any, name: str) -> str:
        """
        Says why something new can not have a name.

        Args:
            scene: The scene.
            name: The name.

        Returns:
            The reason, or empty when it can.

        """
        if not name:
            return "Type a name"
        if not ALLOWED_NAME.fullmatch(name):
            return "Use only letters, digits and _, and do not start with a digit"
        if any(
            item.name() == name
            for item in scene.all_items()
        ):
            return f"There is already something called {name}"
        return ""

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def free_name(scene: Any, name: str, digits: int = 1, first: int = 1) -> str:
        """
        Gives a name with the next free number after it.

        Args:
            scene: The scene.
            name: What comes before the number.
            digits: How many digits the number has at least.
            first: The number to start from.

        Returns:
            The name.

        """
        taken = {
            item.name()
            for item in scene.all_items()
        }
        number = first
        while f"{name}{number:0{digits}d}" in taken:
            number += 1
        return f"{name}{number:0{digits}d}"

    # -- Maths
    # ------------------------------------------------------------------------------------------------------------------
    def are_same_axis(self, first: str, second: str) -> bool:
        """
        Says whether two choices of axis are along the same line, as +X and -X are.

        Args:
            first: One of AXES.
            second: Another.

        Returns:
            True if they are.

        """
        return self.AXES[first][0] == self.AXES[second][0]

    # ------------------------------------------------------------------------------------------------------------------
    def aim_rotation(
        self,
        direction: np.ndarray,
        aim_axis: str,
        up_axis: str,
        up: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Gives the rotation which points one axis along a direction, and leans another
        towards up as far as that allows.

        Args:
            direction: Where to point, in the world.
            aim_axis: Which axis points there, one of AXES.
            up_axis: Which axis leans up, on another line.
            up: The way up, or None for the world's. When it is along the direction the
                world's axes are used instead, starting with +Y.

        Returns:
            The 3x3 rotation, which is none when the direction has no length.

        """
        length = np.linalg.norm(direction)
        if length < SHORTEST_DIRECTION:
            return np.eye(3)
        aim = np.asarray(direction, dtype=np.float64) / length

        for candidate in ([] if up is None else [up]) + [[0, 1, 0], [0, 0, 1], [1, 0, 0]]:
            candidate = np.asarray(candidate, dtype=np.float64)
            size = np.linalg.norm(candidate)
            if size < SHORTEST_DIRECTION:
                continue
            leaning = candidate / size - aim * np.dot(aim, candidate / size)
            if np.linalg.norm(leaning) > 1e-6:
                break
        leaning /= np.linalg.norm(leaning)

        local_aim, local_up = np.zeros(3), np.zeros(3)
        column, sign = self.AXES[aim_axis]
        local_aim[column] = sign
        column, sign = self.AXES[up_axis]
        local_up[column] = sign
        world = np.column_stack([aim, leaning, np.cross(aim, leaning)])
        local = np.column_stack([local_aim, local_up, np.cross(local_aim, local_up)])
        return world @ local.T

    # ------------------------------------------------------------------------------------------------------------------
    def mirrored(self, matrix: np.ndarray, plane: str, style: str, is_local: bool = False) -> np.ndarray:
        """
        Mirrors a matrix across a plane through the origin. The result is always a
        true rotation, never a reflection, and the scale is kept.

        Args:
            matrix: The 4x4 matrix.
            plane: One of PLANES.
            style: One of STYLES.
            is_local: Whether the matrix is relative to a parent which is itself
                mirrored, which only makes a difference for Behaviour.

        Returns:
            The 4x4 matrix.

        """
        position, rotation, scale = skinned_alive.lib.transformation.decompose(
            matrix=self._without_shear(matrix=np.asarray(matrix, dtype=np.float64)),
        )
        reflection = np.ones(3)
        reflection[self.PLANES[plane]] = -1.0
        if style == "behaviour" and is_local:
            position = -position
        elif style == "behaviour":
            position = position * reflection
            rotation = -reflection[:, np.newaxis] * rotation
        else:
            position = position * reflection
            rotation = reflection[:, np.newaxis] * rotation * reflection
        return skinned_alive.lib.transformation.compose(
            position=position,
            rotation=rotation,
            scale=scale,
        )

    # -- Changing where items are
    # ------------------------------------------------------------------------------------------------------------------
    def set_world_matrix(self, item: Any, matrix: np.ndarray) -> None:
        """
        Changes the active layer of an item so that its world matrix becomes the
        one given. The layers below and above the active one are left as they are
        and taken into account, which is exact when the active layer's alpha is 1.
        Shear, which scaling a rotated item along another item's axes gives, is
        removed, as a layer has no way to hold it.

        Args:
            item: An item with a transform trait.
            matrix: The 4x4 world matrix it should have.

        """
        transform = item.trait("transform")
        layer_name = transform.active_layer() or transform.base_layer

        # -- What the layers combined must give, relative to the parent
        local = np.linalg.inv(self.parent_world_matrix(item=item)) @ np.asarray(matrix, dtype=np.float64)

        below, above = self._layers_either_side(transform=transform, layer_name=layer_name)
        layer_matrix = np.linalg.inv(below) @ local @ np.linalg.inv(above)
        transform.set_matrix(
            matrix=Matrix4(self._without_shear(matrix=layer_matrix)),
            layer_name=layer_name,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def active_layer_matrices(self, item: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Gives the active layer of an item, and what it is relative to.

        Args:
            item: An item with a transform trait.

        Returns:
            (the world matrix of the layer below, or of the parent for the base layer,
            the matrix of the layer, the same as it is faded by its alpha), each 4x4.

        """
        transform = item.trait("transform")
        layer_name = transform.active_layer() or transform.base_layer
        below, _ = self._layers_either_side(transform=transform, layer_name=layer_name)
        return (
            self.parent_world_matrix(item=item) @ below,
            transform.matrix(layer_name=layer_name).raw().copy(),
            self._faded_layer_matrix(transform=transform, layer_name=layer_name).copy(),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _layers_either_side(self, transform: Any, layer_name: str) -> tuple[np.ndarray, np.ndarray]:
        """
        Combines the layers below a layer, and those above it, as local_matrix
        combines them.

        Args:
            transform: The TransformTrait.
            layer_name: The layer.

        Returns:
            (those below, those above), each as a 4x4 matrix.

        """
        below = np.eye(4)
        above = np.eye(4)
        reached_active = False
        for name in transform.layers():
            if name == layer_name:
                reached_active = True
                continue

            layer_matrix = self._faded_layer_matrix(
                transform=transform,
                layer_name=name,
            )
            if reached_active:
                above = above @ layer_matrix
            else:
                below = below @ layer_matrix
        return below, above

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def parent_world_matrix(item: Any) -> np.ndarray:
        """
        Gives the world matrix of an item's parent.

        Args:
            item: The item.

        Returns:
            The 4x4 matrix, or identity when there is no parent with a transform.

        """
        parent = item.parent()
        if parent is None or not parent.has_trait("transform"):
            return np.eye(4)
        return parent.trait("transform").world_matrix().raw().copy()

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _faded_layer_matrix(transform: Any, layer_name: str) -> np.ndarray:
        """
        Gives one layer's matrix as it adds to the local matrix: faded by its
        alpha, and left out when its alpha is zero.

        Args:
            transform: The TransformTrait.
            layer_name: The layer.

        Returns:
            The 4x4 matrix.

        """
        layer_matrix = transform.matrix(layer_name=layer_name)
        if layer_name == transform.base_layer:
            return layer_matrix.raw()

        # -- A driven alpha may be outside 0 to 1, so keep it within
        alpha = min(1.0, max(0.0, transform.get_layer_alpha(layer_name=layer_name)))
        if alpha <= 0.0:
            return np.eye(4)
        return layer_matrix.faded(alpha=alpha).raw()

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _without_shear(matrix: np.ndarray) -> np.ndarray:
        """
        Gives the nearest matrix with no shear: the same position, the length of
        each axis as its scale, and the closest true rotation.

        Args:
            matrix: A 4x4 matrix, which may have shear.

        Returns:
            The 4x4 matrix without shear.

        """
        position, rotation, scale = skinned_alive.lib.transformation.decompose(matrix=matrix)

        # -- The closest rotation to a matrix which is nearly one, from its
        # -- singular value decomposition
        u, _, vt = np.linalg.svd(rotation)
        rotation = u @ vt
        if np.linalg.det(rotation) < 0.0:
            u[:, -1] = -u[:, -1]
            rotation = u @ vt

        return skinned_alive.lib.transformation.compose(
            position=position,
            rotation=rotation,
            scale=scale,
        )

    # -- The bind pose
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def rest_shapes(scene: Any) -> RestShapes:
        """
        Gives a way to keep every skinned mesh in shape while bones are moved on the
        base layer.

        Args:
            scene: The scene, before anything is moved.

        Returns:
            The RestShapes, whose keep() is called after moving.

        """
        return RestShapes(scene=scene)

    # ------------------------------------------------------------------------------------------------------------------
    def bind_pose(self, scene: Any) -> BindPose:
        """
        Gives a way to work in the bind pose and then put the layers back.

        Args:
            scene: The scene.

        Returns:
            What enters and leaves it.

        """
        return BindPose(library=self, scene=scene)

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Go to bind pose")
    def enter_bind_pose(self, scene: Any) -> tuple[str, list[str]]:
        """
        Mutes every transform layer above base and makes base the active one, so that
        what is built is built at rest. They are left muted. Use bind_pose to put them
        back afterwards.

        Args:
            scene: The scene.

        Returns:
            Why it can not be done, in which case nothing has changed, or empty when it
            was. Then the names of the layers which were muted.

        """
        # -- The alphas of the scene's own layers are changed on the stack, as it
        # -- drives those of every transform
        stacks = [
            item.trait("transform_stack")
            for item in scene.items_with_traits("transform_stack")
        ]
        shown = [
            (stack, layer_name)
            for stack in stacks
            for layer_name in stack.layers()
            if stack.get_layer_alpha(layer_name=layer_name) > 0.0
        ]
        in_stack = {
            layer_name
            for stack in stacks
            for layer_name in stack.layers()
        }
        transforms = [
            item.trait("transform")
            for item in scene.items_with_traits("transform")
        ]
        for transform in transforms:
            for layer_name in transform.layers()[1:]:
                if layer_name not in in_stack and transform.get_layer_alpha(layer_name=layer_name) > 0.0:
                    shown.append((transform, layer_name))

        for owner, layer_name in shown:
            if owner.parameter(f"layer.{layer_name}.alpha").is_driven():
                return f"The transform layer {layer_name} can not be muted, as something drives its alpha", []

        for owner, layer_name in shown:
            owner.set_layer_alpha(layer_name=layer_name, alpha=0.0)
        for stack in stacks:
            stack.set_active_layer(None)
        for transform in transforms:
            if transform.active_layer() not in (None, transform.base_layer):
                transform.set_active_layer(None)
        muted = [
            layer_name
            for _, layer_name in shown
        ]
        return "", list(dict.fromkeys(muted))

    # ------------------------------------------------------------------------------------------------------------------
    def set_rest_matrix(self, item: Any, matrix: np.ndarray) -> None:
        """
        Changes the base layer of an item, so that it is somewhere in the world at
        rest. Everything below it moves too.

        Args:
            item: The item.
            matrix: The 4x4 world matrix it should have at rest.

        """
        parent = item.parent()
        above = np.eye(4)
        if parent is not None and parent.has_trait("transform"):
            above = parent.trait("transform").base_world_matrix().raw()
        transform = item.trait("transform")
        transform.set_matrix(
            matrix=Matrix4(self._without_shear(matrix=np.linalg.inv(above) @ matrix)),
            layer_name=transform.base_layer,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def set_rest_position(item: Any, position: np.ndarray) -> None:
        """
        Moves an item at rest without turning it. Unlike set_rest_matrix, whatever its
        parent does to its rotation and scale is left as it is.

        Args:
            item: The item.
            position: The world position it should have at rest.

        """
        parent = item.parent()
        above = np.eye(4)
        if parent is not None and parent.has_trait("transform"):
            above = parent.trait("transform").base_world_matrix().raw()

        # -- The nearest there is, as a parent with a scale of zero has no inverse
        local = np.linalg.pinv(above[:3, :3]) @ (np.asarray(position, dtype=np.float64) - above[:3, 3])
        transform = item.trait("transform")
        transform.set_position(position=local, layer_name=transform.base_layer)

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Align axis")
    def align_bones(self, bones: Iterable, forward_axis: str, up_axis: str) -> None:
        """
        Turns bones at rest so that one axis points at their first child bone. Every
        joint stays where it is, and so do children which are not among the bones. The
        skins are bound again to match, so no mesh changes at rest.

        A bone at the end of a chain is turned as its parent is, if that is one of
        these too, and otherwise as the world.

        Args:
            bones: The bones.
            forward_axis: Which axis points down the chain, one of AXES.
            up_axis: Which axis leans up, on another line.

        """
        bones = self.parents_first(items=bones)
        scene = bones[0].scene()
        rest = {
            item: item.trait("transform").base_world_matrix()
            for item in scene.items_with_traits("transform")
        }

        # -- Every new matrix is worked out before anything changes
        wanted, rotations = {}, {}
        for bone in bones:
            position, _, scale = rest[bone].decompose()
            child = next(
                (
                    child
                    for child in bone.children()
                    if child.has_trait("bone")
                ),
                None,
            )
            if child is not None:
                rotations[bone] = self.aim_rotation(
                    direction=rest[child].raw()[:3, 3] - position.raw(),
                    aim_axis=forward_axis,
                    up_axis=up_axis,
                )
            else:
                rotations[bone] = rotations.get(bone.parent(), np.eye(3))
            wanted[bone] = skinned_alive.lib.transformation.compose(
                position=position.raw(),
                rotation=rotations[bone],
                scale=scale.raw(),
            )

        for bone in bones:
            self.set_rest_matrix(item=bone, matrix=wanted[bone])
            for child in bone.children():
                if child in rest and child not in wanted:
                    self.set_rest_matrix(item=child, matrix=rest[child].raw())

        for skin in scene.all_with_trait("skin"):
            skin.trait("skin").rebind_moved_bones(previous_matrices=rest)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    @skinned_alive.undo_chunk("Delete")
    def delete_keeping_children(item: Any) -> None:
        """
        Deletes an item, but not what is below it, which goes to its parent and stays
        where it shows.

        Args:
            item: The item.

        """
        for child in list(item.children()):
            child.set_parent(parent=item.parent())
        item.delete()

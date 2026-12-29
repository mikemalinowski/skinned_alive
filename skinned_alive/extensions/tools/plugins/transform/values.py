"""
The numbers the transform tools show, and what changing one of them does.

An item has a position, a rotation and a scale, relative to the world or to its parent.
In the layer space they are those of its active transform layer, relative to the layer
below, whatever the layers above it and its alpha do.
In its own space it is always at zero, so there each number is an offset: 0 for the
position and the rotation, and 1 for the scale. Vertices only have a position, so for
them the rotation and the scale are offsets in every space.

    values = Values(capture=capture, space=PivotSpace.WORLD, position=PivotPosition.LAST)
    values.number(kind="rotate", axis=2)
    world_delta = values.delta(kind="rotate", axis=2, number=45.0)

The change is one in the world, for the apply of the targets, as for a drag of the
gizmo. So the others which are selected change by the same amount.
"""
import numpy as np

from skinned_alive.extensions.tools.plugins.transform import targets
from skinned_alive.extensions.tools.plugins.transform.pivot import (
    PivotPosition,
    PivotSpace,
    pivot_frame,
    reference_of,
    rotation_of,
)
from skinned_alive.lib.types.transform import Matrix3, Matrix4

MOVE = "move"
ROTATE = "rotate"
SCALE = "scale"
KINDS = (MOVE, ROTATE, SCALE)

# -- The smallest scale which can be given, as nothing comes back from a scale of zero
SMALLEST_SCALE = 1e-3

# -- How alike two rotations have to be to be the same one
SAME_ROTATION = 1e-6


# ----------------------------------------------------------------------------------------------------------------------
class Values:
    """
    The numbers of a capture in one space. They are those of the element the gizmo
    takes its axes from.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        capture: targets.Capture,
        space: PivotSpace,
        position: PivotPosition,
        likely_rotation: np.ndarray | None = None,
    ):
        """
        Reads the numbers.

        Args:
            capture: The captured selection.
            space: The space they are in.
            position: Where the pivot sits.
            likely_rotation: The angles last given. The same rotation can be written
                in many ways, so these are used if they still give it, and what the
                user typed stays as it was.

        """
        reference = reference_of(capture=capture, position=position)
        self._frame = pivot_frame(capture=capture, space=space, position=position)
        self._order = reference.rotation_order

        # -- What the numbers are of, in the world, and what a change to that has to be
        # -- followed by to be a change to the item
        self._matrix = reference.world_matrix
        self._to_item = np.eye(4)
        self._numbers = {
            MOVE: np.zeros(3),
            ROTATE: np.zeros(3),
            SCALE: np.ones(3),
        }

        # -- Which are offsets rather than where something is
        is_item = reference.rotation_order is not None
        is_local = space is PivotSpace.LOCAL
        self._offsets = {
            MOVE: is_local,
            ROTATE: is_local or not is_item,
            SCALE: is_local or not is_item,
        }

        # -- What the numbers are relative to
        self._space_matrix = np.eye(4)
        if space is PivotSpace.PARENT:
            self._space_matrix = reference.parent_matrix
        elif space is PivotSpace.LAYER:
            self._space_matrix = reference.layer_below_matrix
            if is_item:
                self._use_layer(reference=reference)
        if is_local or np.linalg.matrix_rank(self._space_matrix[:3, :3]) < 3:
            self._space_inverse = np.eye(4)
        else:
            self._space_inverse = np.linalg.inv(self._space_matrix)

        if not self._offsets[MOVE]:
            origin = self._matrix[:3, 3] if is_item else self._frame[:3, 3]
            self._numbers[MOVE] = (self._space_inverse @ np.append(origin, 1.0))[:3]
        if not self._offsets[ROTATE]:
            _, self._rotation, scale = _parts(matrix=self._space_inverse @ self._matrix)
            self._numbers[SCALE] = scale
            self._numbers[ROTATE] = self._angles(likely=(likely_rotation, reference.stored_rotation))

    # ------------------------------------------------------------------------------------------------------------------
    def _use_layer(self, reference: targets.Reference) -> None:
        """
        Makes the numbers those of the active layer of an item.

        Args:
            reference: The Reference of the item.

        """
        self._matrix = reference.layer_below_matrix @ reference.layer_matrix

        # -- The layers above may move the item away from where its layer is, and a turn
        # -- around anywhere else would also change the position
        self._frame[:3, 3] += self._matrix[:3, 3] - reference.world_matrix[:3, 3]

        # -- A change is applied to the item as it is, which only has part of a faded
        # -- layer. This makes up for the rest, so that the number given is what the
        # -- layer gets.
        faded = reference.layer_below_matrix @ reference.faded_layer_matrix
        if np.linalg.matrix_rank(faded[:3, :3]) == 3:
            self._to_item = self._matrix @ np.linalg.inv(faded)

    # ------------------------------------------------------------------------------------------------------------------
    def number(self, kind: str, axis: int) -> float:
        """
        Gives one of the numbers.

        Args:
            kind: One of KINDS.
            axis: 0, 1 or 2.

        Returns:
            The number, which is in degrees for a rotation.

        """
        return float(self._numbers[kind][axis])

    # ------------------------------------------------------------------------------------------------------------------
    def rotation_with(self, axis: int, number: float) -> np.ndarray | None:
        """
        Gives the angles there are once one is changed, for likely_rotation.

        Args:
            axis: 0, 1 or 2.
            number: The new angle, in degrees.

        Returns:
            The three angles, or None if they are offsets, which do not last.

        """
        if self._offsets[ROTATE]:
            return None
        angles = self._numbers[ROTATE].copy()
        angles[axis] = number
        return angles

    # ------------------------------------------------------------------------------------------------------------------
    def delta(self, kind: str, axis: int, number: float) -> np.ndarray | None:
        """
        Works out the change which gives one of the numbers another value.

        Args:
            kind: One of KINDS.
            axis: 0, 1 or 2.
            number: The new number.

        Returns:
            The change in the world as a 4x4 matrix, or None if there is none, such as
            for an item with a scale of zero.

        """
        delta = {
            MOVE: self._move_delta,
            ROTATE: self._rotate_delta,
            SCALE: self._scale_delta,
        }[kind](axis=axis, number=number)
        return delta @ self._to_item if delta is not None else None

    # ------------------------------------------------------------------------------------------------------------------
    def _move_delta(self, axis: int, number: float) -> np.ndarray:
        """
        Works out a move. An offset is in the units of the world, along the axes of
        the gizmo.

        Args:
            axis: 0, 1 or 2.
            number: The new number.

        Returns:
            The 4x4 matrix.

        """
        axes = self._frame if self._offsets[MOVE] else self._space_matrix
        delta = np.eye(4)
        delta[:3, 3] = axes[:3, axis] * (number - self._numbers[MOVE][axis])
        return delta

    # ------------------------------------------------------------------------------------------------------------------
    def _rotate_delta(self, axis: int, number: float) -> np.ndarray:
        """
        Works out a turn around the pivot.

        Args:
            axis: 0, 1 or 2.
            number: The new angle, in degrees.

        Returns:
            The 4x4 matrix.

        """
        if self._offsets[ROTATE]:
            angles = np.zeros(3)
            angles[axis] = number
            turn = np.eye(4)
            turn[:3, :3] = Matrix3.from_euler(angles).raw()
            return self._frame @ turn @ np.linalg.inv(self._frame)

        rotation = Matrix3.from_euler(self.rotation_with(axis=axis, number=number), order=self._order).raw()
        pivot = np.eye(4)
        pivot[:3, 3] = (self._space_inverse @ self._frame[:, 3])[:3]
        turn = np.eye(4)
        turn[:3, :3] = rotation @ self._rotation.T
        return self._space_matrix @ pivot @ turn @ np.linalg.inv(pivot) @ self._space_inverse

    # ------------------------------------------------------------------------------------------------------------------
    def _scale_delta(self, axis: int, number: float) -> np.ndarray | None:
        """
        Works out a scale from the pivot. That of an item is always along its own axes,
        whatever the space is, as those are what its scale is along.

        Args:
            axis: 0, 1 or 2.
            number: The new scale.

        Returns:
            The 4x4 matrix, or None if the scale is zero now.

        """
        if abs(number) < SMALLEST_SCALE:
            number = -SMALLEST_SCALE if number < 0.0 else SMALLEST_SCALE

        axes = self._frame.copy()
        if self._order is not None:
            columns = self._matrix[:3, :3]
            lengths = np.linalg.norm(columns, axis=0)
            if lengths.min() < 1e-12:
                return None
            axes[:3, :3] = columns / lengths

        ratios = np.ones(4)
        ratios[axis] = number / self._numbers[SCALE][axis]
        return axes @ np.diag(ratios) @ np.linalg.inv(axes)

    # ------------------------------------------------------------------------------------------------------------------
    def _angles(self, likely: tuple) -> np.ndarray:
        """
        Writes the rotation as angles.

        Args:
            likely: The angles to prefer, each of which can be None.

        Returns:
            The first which give the rotation, or otherwise angles worked out from it.

        """
        for angles in likely:
            if angles is not None:
                rotation = Matrix3.from_euler(angles, order=self._order).raw()
                if np.allclose(rotation, self._rotation, rtol=0.0, atol=SAME_ROTATION):
                    return np.array(angles, dtype=np.float64)
        return Matrix3(self._rotation).to_euler(order=self._order).raw().copy()


# ----------------------------------------------------------------------------------------------------------------------
def _parts(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Splits a matrix, which may have shear from a parent with an uneven scale.

    Args:
        matrix: The 4x4 matrix.

    Returns:
        (position, 3x3 rotation, scale).

    """
    position, rotation, scale = [
        part.raw().copy()
        for part in Matrix4(matrix).decompose()
    ]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
        rotation = rotation_of(matrix=matrix)
    return position, rotation, scale

"""
Where a scene is looked at from. The scene keeps this so that it can be saved, and
the viewports take it up. It knows nothing of how anything is drawn.
"""
import math
from dataclasses import dataclass
from typing import Any


# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CameraView:
    """
    The place of a camera, and what it needs to go on moving from there as before.
    """

    # -- In world space, with the rotation as a quaternion of [x, y, z, w]
    position: tuple[float, ...]
    rotation: tuple[float, ...]

    # -- How far in front of the camera the point it orbits round is
    distance: float

    # -- The width and height of what is seen at that point, which is the zoom of
    # -- an orthographic camera, and the size of the scene the clip planes suit
    view_size: tuple[float, ...]
    depth: float

    orthographic: bool = False

    # ------------------------------------------------------------------------------------------------------------------
    def serialise(self) -> dict:
        """
        Gives the view as data which can be written as json.

        Returns:
            The data, which deserialise takes.

        """
        return dict(
            position=list(self.position),
            rotation=list(self.rotation),
            distance=self.distance,
            view_size=list(self.view_size),
            depth=self.depth,
            orthographic=self.orthographic,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def deserialise(cls, data: Any) -> "CameraView":
        """
        Makes a view from what serialise gave. It raises a ValueError for anything
        a camera could not be put at.

        Args:
            data: The data.

        Returns:
            The view.

        """
        try:
            view = cls(
                position=_numbers(values=data["position"], count=3),
                rotation=_numbers(values=data["rotation"], count=4),
                distance=float(data["distance"]),
                view_size=_numbers(values=data["view_size"], count=2),
                depth=float(data["depth"]),
                orthographic=bool(data["orthographic"]),
            )
        except (KeyError, TypeError) as error:
            raise ValueError(f"The camera is incomplete: {error!r}") from error

        # -- With no size there is nothing to see, and no way to zoom back out
        sizes = (view.distance, view.depth, *view.view_size)
        if not all(map(math.isfinite, sizes)) or min(sizes) <= 0.0:
            raise ValueError("The camera has a size which is not above zero")

        if abs(math.hypot(*view.rotation) - 1.0) > 1e-3:
            raise ValueError("The rotation of the camera is not a unit quaternion")
        return view


# ----------------------------------------------------------------------------------------------------------------------
def _numbers(values: Any, count: int) -> tuple[float, ...]:
    """
    Reads a list of numbers, raising a ValueError if it is not one.

    Args:
        values: The list.
        count: How many there should be.

    Returns:
        The numbers.

    """
    numbers = tuple(map(float, values))
    if len(numbers) != count or not all(map(math.isfinite, numbers)):
        raise ValueError(f"{values!r} is not {count} numbers")
    return numbers

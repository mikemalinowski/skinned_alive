"""
How the camera of a viewport moves: orbiting, looking along an axis, and changing
between perspective and orthographic.

    viewport.navigation.look_along([1, 0, 0])
    viewport.navigation.set_orthographic(False)

A pygfx camera with a field of view of 0 is orthographic. pygfx then puts the point
it orbits round at the camera itself, so while it is orthographic the distance to
that point is kept here. Orbiting always goes back to perspective.
"""
import numpy as np
import pygfx as gfx
from numpy.typing import ArrayLike
from pygfx.cameras._perspective import fov_distance_factor, fov_limit

from .. import preferences
from ..core.camera_view import CameraView

# -- The id of the preference for how much the camera lags behind the pointer
LAG_PREFERENCE = "viewport.camera.lag"

# -- The field of view of a new camera, in degrees
FIELD_OF_VIEW = 50.0

# -- The way a camera looks to begin with, down at a corner
START_DIRECTION = (-1.0, -0.6, -1.4)

# -- How far from the origin it is in an empty scene. A scene is in centimetres, so
# -- this is three metres.
START_DISTANCE = 300.0

# -- How much more than what it frames the camera sees
FRAME_MARGIN = 1.2

# -- How far a drag of one pixel turns the camera with orbit, in radians
ORBIT_PER_PIXEL = 0.01

preferences.declare_preference(
    preference_id=LAG_PREFERENCE,
    label="Camera Lag (0 is none, 10 is a lot)",
    default_value=3.0,
    ui_type="float",
    owner=__name__,
)


# ----------------------------------------------------------------------------------------------------------------------
class CameraController(gfx.OrbitController):
    """
    The orbit controller of pygfx, which goes back to perspective before a drag
    turns the camera, and can zoom from a drag in any direction.
    """

    # -- pygfx only accepts actions which are used in here
    _default_controls = {
        **gfx.OrbitController._default_controls,
        "alt+mouse2": ("zoom_by_drag", "drag", (0.005, -0.005)),
    }

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, navigation: "Navigation") -> None:
        """
        Controls the camera of a Navigation.

        Args:
            navigation: The Navigation.

        """
        super().__init__(navigation.camera)
        self._navigation = navigation

    # ------------------------------------------------------------------------------------------------------------------
    def handle_event(self, event, viewport) -> None:
        """
        Takes an event from the renderer.

        Args:
            event: The pygfx event.
            viewport: The pygfx viewport it came from.

        """
        if event.type == "pointer_down":
            held = sorted(map(str.lower, event.modifiers))
            control = self.controls.get("+".join([*held, f"mouse{event.button}"]))
            if control and control[0] == "rotate":
                self._navigation.set_orthographic(False)

        super().handle_event(event, viewport)

    # ------------------------------------------------------------------------------------------------------------------
    def _update_zoom_by_drag(self, delta: tuple[float, float]) -> None:
        """
        Zooms by how far a drag has gone both across and up. The zoom of pygfx
        only uses the second while the aspect ratio of the camera is kept. pygfx
        calls this for the "zoom_by_drag" action.

        Args:
            delta: How much to zoom in for the drag across, and for the drag up.

        """
        self._update_zoom(float(sum(delta)))

    # ------------------------------------------------------------------------------------------------------------------
    def settle(self) -> None:
        """
        Forgets any drag or zoom which is still easing to a stop, as it would
        put the camera back where it was going.

        """
        self._actions.clear()


# ----------------------------------------------------------------------------------------------------------------------
class Navigation:
    """
    Moves one camera.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, camera: gfx.PerspectiveCamera) -> None:
        """
        Creates the controller of the camera.

        Args:
            camera: The camera to move.

        """
        self.camera = camera

        # -- The field of view to go back to, and while it is orthographic, how
        # -- far in front of the camera the point it orbits round is
        self._perspective_fov = float(camera.fov) or FIELD_OF_VIEW
        self._orthographic_distance = 0.0

        self.controller = CameraController(navigation=self)
        self.apply_lag_preference()

    # ------------------------------------------------------------------------------------------------------------------
    def apply_lag_preference(self) -> None:
        """
        Makes the camera ease after the pointer by as much as the preference says.

        """
        self.controller.damping = max(0.0, preferences.number_preference(preference_id=LAG_PREFERENCE))

    # ------------------------------------------------------------------------------------------------------------------
    def is_orthographic(self) -> bool:
        """
        Says whether the camera is orthographic.

        Returns:
            True if it is, or False for perspective.

        """
        return not self.camera.fov

    # ------------------------------------------------------------------------------------------------------------------
    def set_orthographic(self, state: bool) -> None:
        """
        Changes between orthographic and perspective. The camera goes on looking
        the same way, and what is round its centre stays the same size.

        Args:
            state: True for orthographic, or False for perspective.

        """
        if state == self.is_orthographic():
            return

        centre = self.centre()
        self.controller.settle()
        if state:
            self._perspective_fov = float(self.camera.fov)
            self.camera.fov = 0
        else:
            self.camera.fov = self._perspective_fov
        self._stand_back(centre=centre)

    # ------------------------------------------------------------------------------------------------------------------
    def distance(self) -> float:
        """
        Gives how far the camera is from its centre. In orthographic this
        changes nothing which can be seen, other than what tools measure by it.

        Returns:
            The distance in world units.

        """
        if self.is_orthographic():
            return self._orthographic_distance
        return self._viewing_distance()

    # ------------------------------------------------------------------------------------------------------------------
    def centre(self) -> np.ndarray:
        """
        Gives the point the camera orbits round.

        Returns:
            The world position.

        """
        return self._position() + self.forward() * self.distance()

    # ------------------------------------------------------------------------------------------------------------------
    def forward(self) -> np.ndarray:
        """
        Gives the way the camera looks.

        Returns:
            A world space direction, one unit long.

        """
        return np.asarray(self.camera.world.forward, dtype=np.float64)

    # ------------------------------------------------------------------------------------------------------------------
    def orbit(self, across: float, down: float) -> None:
        """
        Turns the camera round its centre by a drag, in perspective. What is
        nearest the camera follows the pointer.

        Args:
            across: How far the drag went to the right, in logical pixels.
            down: How far it went down.

        """
        self.set_orthographic(False)
        self.controller.settle()
        self.controller.rotate(
            (across * ORBIT_PER_PIXEL, down * ORBIT_PER_PIXEL),
            (0, 0, 1, 1),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def look_along(self, direction: ArrayLike) -> None:
        """
        Looks at the centre from one side, in orthographic. From above, -Z is up
        on the screen, and from below, +Z.

        Args:
            direction: Where to look from, as a world space direction. [1, 0, 0]
                looks from +X, towards -X.

        """
        direction = np.asarray(direction, dtype=np.float64)
        direction = direction / np.linalg.norm(direction)

        centre = self.centre()
        self.set_orthographic(True)
        self.controller.settle()

        # -- Y cannot be up on the screen when looking along it
        up = (0.0, 1.0, 0.0)
        if abs(direction[1]) > 0.999:
            up = (0.0, 0.0, -1.0 if direction[1] > 0.0 else 1.0)

        # -- Orbiting afterwards still keeps Y up
        self.camera.local.position = tuple(centre + direction)
        self.camera.world.reference_up = up
        self.camera.look_at(tuple(centre))
        self.camera.world.reference_up = (0.0, 1.0, 0.0)
        self._stand_back(centre=centre)

    # ------------------------------------------------------------------------------------------------------------------
    def frame(self, middle: ArrayLike, radius: float, view_direction: tuple | None = None) -> None:
        """
        Moves the camera to see a sphere.

        Args:
            middle: The world position of the middle of it.
            radius: Its radius.
            view_direction: The way to look, or None for the way it looks now.

        """
        self.controller.settle()
        rotation = np.array(self.camera.local.rotation)
        self.camera.show_object(
            (*middle, radius),
            view_dir=view_direction,
            up=(0, 1, 0),
            scale=FRAME_MARGIN,
        )

        # -- pygfx turns the camera so that Y is up, which would spin a view
        # -- from above
        if view_direction is None:
            self.camera.local.rotation = rotation
        self._stand_back(centre=np.asarray(middle, dtype=np.float64))

    # ------------------------------------------------------------------------------------------------------------------
    def start_radius(self) -> float:
        """
        Gives the radius of the sphere which frame would stand START_DISTANCE back
        to see.

        Returns:
            The radius, in world units.

        """
        factor = fov_distance_factor(float(self.camera.fov))
        return START_DISTANCE / (factor * 2.0 * FRAME_MARGIN)

    # ------------------------------------------------------------------------------------------------------------------
    def go_to_start(self) -> None:
        """
        Looks at the origin from three metres away, at an angle and in perspective,
        which is how an empty scene is seen.

        """
        self.set_orthographic(False)
        self.frame(
            middle=(0.0, 0.0, 0.0),
            radius=self.start_radius(),
            view_direction=START_DIRECTION,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def view(self) -> CameraView:
        """
        Gives where the camera is, such as to save it with the scene.

        Returns:
            The view, which set_view takes.

        """
        return CameraView(
            position=tuple(map(float, self.camera.local.position)),
            rotation=tuple(map(float, self.camera.local.rotation)),
            distance=float(self.distance()),
            view_size=(float(self.camera.width), float(self.camera.height)),
            depth=float(self.camera.depth),
            orthographic=self.is_orthographic(),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def set_view(self, view: CameraView) -> None:
        """
        Puts the camera where view said it was.

        Args:
            view: The view.

        """
        self.set_orthographic(view.orthographic)
        self.controller.settle()

        # -- In perspective pygfx works the distance out from the size of the view
        self.camera.width, self.camera.height = view.view_size
        self.camera.depth = view.depth
        self._orthographic_distance = view.distance
        self.camera.local.position = view.position
        self.camera.local.rotation = view.rotation

    # ------------------------------------------------------------------------------------------------------------------
    def _stand_back(self, centre: np.ndarray) -> None:
        """
        Puts the camera as far from its centre as a perspective camera would
        be, looking the way it does now.

        Args:
            centre: The world position to be the centre.

        """
        self._orthographic_distance = self._viewing_distance()
        self.camera.local.position = tuple(centre - self.forward() * self._orthographic_distance)

    # ------------------------------------------------------------------------------------------------------------------
    def _viewing_distance(self) -> float:
        """
        Gives how far a perspective camera is from its centre, which pygfx works
        out from the size of the view and the field of view.

        Returns:
            The distance in world units.

        """
        fov = fov_limit(float(self.camera.fov) or self._perspective_fov)
        return fov_distance_factor(fov) * 0.5 * (self.camera.width + self.camera.height)

    # ------------------------------------------------------------------------------------------------------------------
    def _position(self) -> np.ndarray:
        """
        Gives where the camera is.

        Returns:
            The world position.

        """
        return np.asarray(self.camera.world.position, dtype=np.float64)

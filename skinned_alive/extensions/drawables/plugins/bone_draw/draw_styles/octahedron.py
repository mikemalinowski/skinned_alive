from typing import Any

import numpy as np
import pygfx as gfx

import skinned_alive.viewport
from skinned_alive import resources
from skinned_alive.extensions.drawables.plugins.bone_draw import shapes
from skinned_alive.extensions.drawables.plugins.bone_draw.draw_style import BoneDrawState, BoneDrawStyle

# -- The corners are the bone, four in a ring, then the child. Each triangle goes
# -- anticlockwise seen from outside, as the faces turned away are not drawn.
OCTAHEDRON_TRIANGLES = np.array(
    [
        [0, 2, 1],
        [0, 3, 2],
        [0, 4, 3],
        [0, 1, 4],
        [5, 1, 2],
        [5, 2, 3],
        [5, 3, 4],
        [5, 4, 1],
    ],
    dtype=np.int32,
)


# ----------------------------------------------------------------------------------------------------------------------
def octahedron_corners(start: np.ndarray, end: np.ndarray, ring_distance: float, ring_radius: float) -> np.ndarray:
    """
    Works out the corners of an octahedron which is stretched from one position
    to another.

    Args:
        start: The position of the near point.
        end: The position of the far point, which must not be the same.
        ring_distance: How far along the widest part is, from 0.0 to 1.0.
        ring_radius: How wide it is there, as a part of its length.

    Returns:
        The six corners, in the order OCTAHEDRON_TRIANGLES uses.

    """
    along = end - start
    length = np.linalg.norm(along)
    direction = along / length

    # -- Any two directions square to the length will do, so start from the axis
    # -- it is furthest from lying along
    side = np.cross(direction, np.eye(3)[np.argmin(np.abs(direction))])
    side /= np.linalg.norm(side)
    other_side = np.cross(direction, side)

    middle = start + along * ring_distance
    radius = length * ring_radius
    return np.array(
        [
            start,
            middle + side * radius,
            middle + other_side * radius,
            middle - side * radius,
            middle - other_side * radius,
            end,
        ],
    )


# ----------------------------------------------------------------------------------------------------------------------
class OctahedronStyle(BoneDrawStyle):
    """
    Draws a bone as a ball, with a solid octahedron to each of its children
    which is widest near the bone, so its direction can be seen.

    The octahedrons are always see-through, so that they do not hide the mesh
    they are inside. The opacity the user asks for fades them further. Their edges
    are black, whatever the colour of the bone, and as opaque as the user asks.
    """
    identifier = "octahedron"
    label = "Octahedron"
    icon = resources.icon("bone_octahedron")
    order = 10

    # -- The opacity of the octahedrons when the user asks for fully opaque bones
    octahedron_opacity = 0.5

    # -- How thick the edges are, in pixels. An outer one shows half of it, as the
    # -- other half is off the side of its triangle.
    edge_thickness = 1.0

    # -- How wide the ball is, in pixels. It does not shrink with distance, as it is all
    # -- there is to click on a bone with no children.
    ball_diameter = 10.0

    ring_distance = 0.15
    ring_radius = 0.08

    # ------------------------------------------------------------------------------------------------------------------
    def build(self) -> list[Any]:
        """
        Creates the ball, and one mesh for all of the octahedrons with their edges.

        Returns:
            The octahedron and ball world objects.

        """
        self.octahedrons = gfx.Mesh(
            gfx.Geometry(
                positions=np.zeros((6, 3), dtype=np.float32),
                indices=OCTAHEDRON_TRIANGLES,
            ),
            # -- Depth is ignored so that they show through the mesh. Leaving out
            # -- the faces turned away is then what stops them being drawn over
            # -- the near ones, and the shading shows the shape.
            gfx.MeshPhongMaterial(
                flat_shading=True,
                side="front",
                depth_test=False,
                pick_write=True,
            ),
        )
        self.octahedrons.render_order = skinned_alive.viewport.layers.XRAY
        self.octahedrons.visible = False

        # -- The edges are the outlines of the triangles, leaving out the ones turned
        # -- away. They are below the octahedrons, so they show and hide with them.
        self.edges = gfx.Mesh(
            self.octahedrons.geometry,
            gfx.MeshBasicMaterial(
                color="#000000",
                wireframe=True,
                wireframe_thickness=self.edge_thickness,
                side="front",
                depth_test=False,
                pick_write=False,
            ),
        )
        self.edges.render_order = skinned_alive.viewport.layers.XRAY + 0.5
        self.octahedrons.add(self.edges)

        # -- The ball goes over the points of the octahedrons
        self.ball = shapes.build_screen_size_ball(diameter=self.ball_diameter)
        self.ball.render_order = skinned_alive.viewport.layers.XRAY + 1
        return [self.octahedrons, self.ball]

    # ------------------------------------------------------------------------------------------------------------------
    def update(self, state: BoneDrawState) -> None:
        """
        Places the ball and the octahedrons, in the colour asked for. The
        opacity asked for is multiplied into that of the octahedrons.

        Args:
            state: What to draw.

        """
        self.ball.material.color = state.colour
        self.ball.material.opacity = state.opacity
        self.ball.local.position = state.position

        self.octahedrons.material.color = state.colour
        self.octahedrons.material.opacity = state.opacity * self.octahedron_opacity
        self.edges.material.opacity = state.opacity

        # -- A child in the same place as the bone has no direction to draw
        corners = [
            octahedron_corners(
                start=state.position,
                end=child_position,
                ring_distance=self.ring_distance,
                ring_radius=self.ring_radius,
            )
            for child_position in state.child_positions
            if not np.allclose(child_position, state.position)
        ]
        self.octahedrons.visible = bool(corners)
        if not corners:
            return

        # -- Each one uses the next six positions
        shapes.set_positions(
            world_object=self.octahedrons,
            positions=np.concatenate(corners).astype(np.float32),
            indices=np.concatenate(
                [
                    OCTAHEDRON_TRIANGLES + index * 6
                    for index in range(len(corners))
                ],
            ),
        )

        # -- The geometry is replaced when the number of children changes
        if self.edges.geometry is not self.octahedrons.geometry:
            self.edges.geometry = self.octahedrons.geometry

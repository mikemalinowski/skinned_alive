"""
The surface which leaves only the wireframe of a mesh to be seen.
"""
import numpy as np
import pytest
from rendercanvas.offscreen import OffscreenRenderCanvas

import skinned_alive
import skinned_alive.viewport
from skinned_alive import preferences
from skinned_alive.viewport.picking import seen_triangles

WIREFRAME = "mesh.wireframe"
SIZE = 400


# ----------------------------------------------------------------------------------------------------------------------
class Box:
    """
    A cube seen from straight ahead, with green edges.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, app):
        """
        Makes the cube and a viewport with its wireframe.

        Args:
            app: The app.

        """
        preferences.set_preference("viewport.wireframe.colour", [0.0, 1.0, 0.0, 1.0])
        preferences.set_preference("viewport.grid.opacity", 0.0)
        self.scene = app.scene()
        self.mesh = self.scene.add_item("mesh")
        self.mesh.set_faces(
            [
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
            ],
            [
                [0, 1, 2, 3],
                [5, 4, 7, 6],
                [1, 5, 6, 2],
                [4, 0, 3, 7],
                [3, 2, 6, 7],
                [4, 5, 1, 0],
            ],
        )

        self.canvas = OffscreenRenderCanvas(size=(SIZE, SIZE), pixel_ratio=1)
        self.viewport = skinned_alive.viewport.Viewport(canvas=self.canvas, scene=self.scene)
        self.settings = self.viewport.display_settings
        self.settings.set(key="mesh.vertices", value=False)
        self.settings.set(key="label_draw", value=False)
        self.settings.set(key="mesh.surface", value=WIREFRAME)
        self.viewport.navigation.frame(
            middle=(0.0, 0.0, 0.0),
            radius=2.0,
            view_direction=(0.0, 0.0, -1.0),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def image(self):
        """
        Draws a frame.

        Returns:
            Its pixels, as integers.

        """
        return np.asarray(self.canvas.draw())[..., :3].astype(int)

    # ------------------------------------------------------------------------------------------------------------------
    def pixel(self, point):
        """
        Works out where a point is in the last frame.

        Args:
            point: The point in the world.

        Returns:
            Its pixel, as (x, y).

        """
        clip = self.viewport.camera.camera_matrix @ np.array([*point, 1.0])
        x, y = clip[:2] / clip[3]
        return round((x + 1) * SIZE / 2), round((1 - y) * SIZE / 2)

    # ------------------------------------------------------------------------------------------------------------------
    def picked(self, point):
        """
        Picks where a point is in the last frame.

        Args:
            point: The point in the world.

        Returns:
            The drawable which is there, and what pygfx says about the pick.

        """
        pick = self.viewport.renderer.get_pick_info(self.pixel(point=point))
        return self.viewport.drawable_for_world_object(world_object=pick["world_object"]), pick


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def box(app):
    """
    Gives a Box.

    """
    return Box(app=app)


# ----------------------------------------------------------------------------------------------------------------------
def test_only_the_edges_are_seen(box):
    """
    The edges at the front and at the back are drawn, and nothing between them.

    """
    image = box.image()
    for edge in ([1.0, 0.0, 1.0], [1.0, 0.0, -1.0]):
        x, y = box.pixel(point=edge)
        red, green, _ = image[y, x - 1:x + 2].max(axis=0)
        assert green > red + 100

    # -- The same as with no surface at all, which is only the background
    x, y = box.pixel(point=[0.4, 0.3, 1.0])
    box.settings.set(key="mesh.surface", value=None)
    assert np.abs(image[y, x] - box.image()[y, x]).max() <= 1


# ----------------------------------------------------------------------------------------------------------------------
def test_the_front_can_still_be_clicked_and_painted(box):
    """
    A click lands on the front of the mesh, and so does a brush.

    """
    box.image()
    drawable, pick = box.picked(point=[0.8, 0.8, 1.0])
    assert drawable.identifier == "mesh"
    assert drawable.vertex_from_pick(pick) == 2

    # -- The first face is the two first triangles
    seen = seen_triangles(
        viewport=box.viewport,
        low=np.array([190.0, 190.0]),
        high=np.array([210.0, 210.0]),
    )
    assert (seen.objects != 0).all()
    assert (seen.triangles < 2).all()


# ----------------------------------------------------------------------------------------------------------------------
def test_what_is_behind_is_not_hidden(box):
    """
    A solid mesh behind it, the edges of others and the vertices at the back are seen,
    and a bone inside of it can still be clicked.

    """
    behind = box.scene.add_item("mesh")
    behind.set_faces([[-3, -3, -4], [3, -3, -4], [3, 3, -4], [-3, 3, -4]], [[0, 1, 2, 3]])
    box.settings.set(key="mesh.surface", value="mesh.shaded", item=behind)
    preferences.set_preference("viewport.mesh.colour", [1.0, 0.0, 0.0, 1.0])
    preferences.set_preference("viewport.vertices.colour", [0.0, 0.0, 1.0, 1.0])
    box.settings.set(key="mesh.vertices", value=True)
    bone = box.scene.add_item(["bone"])

    image = box.image()
    x, y = box.pixel(point=[0.6, 0.3, 1.0])
    red, green, _ = image[y, x]
    assert red > green + 100

    x, y = box.pixel(point=[1.0, 1.0, -1.0])
    near = image[y - 2:y + 3, x - 2:x + 3]
    assert (near[..., 2] - near[..., :2].max(axis=-1)).max() > 100

    drawable, _ = box.picked(point=[0.0, 0.0, 0.0])
    assert drawable.item() is bone


# ----------------------------------------------------------------------------------------------------------------------
def test_it_leaves_nothing_behind(box):
    """
    Another surface is solid again, with no edges, and is drawn where surfaces are.

    """
    box.image()
    box.settings.set(key="mesh.surface", value="mesh.shaded")
    image = box.image()
    world_object = box.viewport.drawable(item=box.mesh, identifier="mesh").mesh.world_object
    assert world_object.render_order == skinned_alive.viewport.layers.SURFACE
    assert box.viewport.drawable(item=box.mesh, identifier=WIREFRAME) is None
    x, y = box.pixel(point=[1.0, 0.0, 1.0])
    red, green, _ = image[y, x - 1:x + 2].T
    assert (green - red).max() < 50


# ----------------------------------------------------------------------------------------------------------------------
def test_it_follows_the_mesh_and_preferences(box):
    """
    New faces give new edges, and the lines change with their preferences.

    """
    box.image()
    drawable = box.viewport.drawable(item=box.mesh, identifier=WIREFRAME)
    assert drawable.edges.world_object.geometry.positions.nitems == 24

    box.mesh.set_faces([[0, 0, 0], [1, 0, 0], [1, 1, 0]], [[0, 1, 2]])
    preferences.set_preference("viewport.wireframe.thickness", 4.0)
    box.image()
    assert drawable.edges.world_object.geometry.positions.nitems == 6
    assert drawable.edges.material.thickness == 4.0

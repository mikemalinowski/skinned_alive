"""
The surface which shows the diffuse textures of a mesh.
"""
import os

import numpy as np
import pytest
from Qt import QtGui
from rendercanvas.offscreen import OffscreenRenderCanvas

import skinned_alive
import skinned_alive.viewport

TEXTURED = "mesh.shaded_textured"
COLOURS = {
    "red": (230, 20, 20),
    "green": (20, 200, 20),
    "blue": (20, 20, 230),
    "yellow": (220, 220, 20),
}


# ----------------------------------------------------------------------------------------------------------------------
def name_of(pixel):
    """
    Names a colour, however brightly it is lit.

    Args:
        pixel: The red, green and blue.

    Returns:
        A name in COLOURS, or "grey".

    """
    pixel = np.asarray(pixel, dtype=float)
    if np.ptp(pixel) < 25:
        return "grey"
    is_strong = pixel > 0.6 * pixel.max()
    return {
        (True, False, False): "red",
        (False, True, False): "green",
        (False, False, True): "blue",
        (True, True, False): "yellow",
    }.get(tuple(is_strong.tolist()), str(pixel))


# ----------------------------------------------------------------------------------------------------------------------
class Card:
    """
    Two squares side by side facing the camera, each with a material and uvs from 0 to 1.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, app, folder):
        """
        Makes the squares, whose materials have no textures yet.

        Args:
            app: The app.
            folder: Where to write images.

        """
        self.folder = folder
        self.scene = app.scene()
        self.mesh = self.scene.add_item("mesh")
        self.mesh.set_faces(
            [
                [0, 0, 0],
                [1, 0, 0],
                [2, 0, 0],
                [0, 1, 0],
                [1, 1, 0],
                [2, 1, 0],
            ],
            [[0, 1, 4, 3], [1, 2, 5, 4]],
        )
        self.set_uvs(size=1.0)
        self.materials = [
            self.scene.add_item("material")
            for _ in range(2)
        ]
        for slot, material in enumerate(self.materials):
            assert self.mesh.add_material(material) == slot
            self.mesh.set_face_material(slot, slot)

        self.canvas = OffscreenRenderCanvas(size=(400, 400), pixel_ratio=1)
        self.viewport = skinned_alive.viewport.Viewport(canvas=self.canvas, scene=self.scene)
        self.viewport.display_settings.set(key="mesh.vertices", value=None)
        self.viewport.display_settings.set(key="mesh.surface", value=TEXTURED)
        self.viewport.frame_all()

    # ------------------------------------------------------------------------------------------------------------------
    def set_uvs(self, size):
        """
        Gives each square its uvs.

        Args:
            size: How often an image is repeated along each side.

        """
        for face in range(2):
            for corner, uv in enumerate([(0, 0), (size, 0), (size, size), (0, size)]):
                self.mesh.set_corner_uv(face * 4 + corner, uv)

    # ------------------------------------------------------------------------------------------------------------------
    def image(self, name, colours, size=64):
        """
        Writes an image of four colours.

        Args:
            name: The name of the file.
            colours: The names of those at the top left, top right, bottom left and
                bottom right.
            size: The length of its sides in pixels.

        Returns:
            The path of the file.

        """
        pixels = np.zeros((size, size, 3), dtype=np.uint8)
        half = size // 2
        pixels[:half, :half] = COLOURS[colours[0]]
        pixels[:half, half:] = COLOURS[colours[1]]
        pixels[half:, :half] = COLOURS[colours[2]]
        pixels[half:, half:] = COLOURS[colours[3]]
        path = str(self.folder / name)
        assert QtGui.QImage(pixels.tobytes(), size, size, size * 3, QtGui.QImage.Format_RGB888).save(path)
        return path

    # ------------------------------------------------------------------------------------------------------------------
    def seen(self, square, places=((0.25, 0.75), (0.75, 0.75), (0.25, 0.25), (0.75, 0.25))):
        """
        Draws the squares, and names the colours of one of them.

        Args:
            square: 0 or 1.
            places: How far across and up it to look. By default this is the middle of
                each quarter, in the order image takes them.

        Returns:
            The name of the colour at each place.

        """
        self.viewport.sync()
        self.viewport.camera.local.position = (1.0, 0.2, 3.0)
        self.viewport.camera.look_at((1.0, 0.2, 0.0))
        pixels = np.asarray(self.canvas.draw())[..., :3]
        camera = self.viewport.camera
        found = []
        for across, up in places:
            clip = camera.camera_matrix @ np.array([square + across, up, 0.0, 1.0])
            x, y = clip[:2] / clip[3]
            found.append(name_of(pixels[int((1 - y) * 200), int((x + 1) * 200)]))
        return found


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def card(app, tmp_path):
    """
    Gives the squares, and closes their viewport afterwards.

    Args:
        app: The app.
        tmp_path: Where images are written.

    """
    card = Card(app=app, folder=tmp_path)
    yield card
    card.viewport.close()


# ----------------------------------------------------------------------------------------------------------------------
def test_images_are_the_right_way_up(card):
    """
    Each material has its own image, whatever their sizes are, and the top of an image
    is where v is 1.

    """
    first = ["red", "green", "blue", "yellow"]
    second = ["yellow", "blue", "red", "green"]
    card.materials[0].set_diffuse_texture(card.image("first.png", first))
    card.materials[1].set_diffuse_texture(card.image("second.jpg", second, size=256))
    assert card.seen(square=0) == first
    assert card.seen(square=1) == second

    # -- The untextured one has none of it
    card.viewport.display_settings.set(key="mesh.surface", value="mesh.shaded")
    assert card.seen(square=0) == ["grey"] * 4


# ----------------------------------------------------------------------------------------------------------------------
def test_images_repeat(card):
    """
    A uv past 1 starts the image again.

    """
    card.materials[0].set_diffuse_texture(card.image("first.png", ["red", "green", "blue", "yellow"]))
    card.set_uvs(size=2.0)
    places = [(0.125, 0.875), (0.375, 0.875), (0.625, 0.875), (0.875, 0.625)]
    assert card.seen(square=0, places=places) == ["red", "green", "red", "yellow"]


# ----------------------------------------------------------------------------------------------------------------------
def test_without_a_texture_it_is_plain(card, tmp_path, caplog):
    """
    An empty slot, a file which is missing or is no image, and corners with no uv are
    all shown in the plain colour, and the rest of the mesh keeps its textures.

    """
    colours = ["red", "green", "blue", "yellow"]
    path = card.image("first.png", colours)
    assert card.seen(square=0) == ["grey"] * 4
    card.materials[0].set_diffuse_texture(path)

    broken = tmp_path / "broken.png"
    broken.write_text("not an image", encoding="utf-8")
    for bad in (str(tmp_path / "gone.png"), str(broken)):
        caplog.clear()
        card.materials[1].set_diffuse_texture(bad)
        assert card.seen(square=1) == ["grey"] * 4
        assert card.seen(square=0) == colours
        assert caplog.text.count(bad) == 1

    card.materials[1].set_diffuse_texture(path)
    assert card.seen(square=1) == colours
    card.mesh.set_material(1, None)
    assert card.seen(square=1) == ["grey"] * 4
    card.mesh.set_face_material(1, 7)
    assert card.seen(square=1) == ["grey"] * 4

    # -- New faces have neither uvs nor materials
    card.mesh.set_faces([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]])
    assert card.seen(square=0) == ["grey"] * 4


# ----------------------------------------------------------------------------------------------------------------------
def test_it_follows_the_materials(card):
    """
    Changing the path of a texture, or which texture a material has, is shown, and so
    is undoing it.

    """
    first, second = ["red", "green", "blue", "yellow"], ["yellow", "blue", "red", "green"]
    card.materials[0].set_diffuse_texture(card.image("first.png", first))
    assert card.seen(square=0) == first
    texture = card.scene.add_item("texture")
    texture.set_filepath(card.image("second.png", second))
    card.materials[0].set_diffuse_texture(texture)
    assert card.seen(square=0) == second
    skinned_alive.undo_stack().undo()
    assert card.seen(square=0) == first
    skinned_alive.undo_stack().redo()
    texture.set_filepath("")
    assert card.seen(square=0) == ["grey"] * 4


# ----------------------------------------------------------------------------------------------------------------------
def test_a_textured_mesh_can_be_picked(card):
    """
    A click finds the mesh and the vertex it is nearest to.

    """
    card.materials[0].set_diffuse_texture(card.image("first.png", ["red", "green", "blue", "yellow"]))
    card.seen(square=0)
    clip = card.viewport.camera.camera_matrix @ np.array([0.9, 0.9, 0.0, 1.0])
    x, y = clip[:2] / clip[3]
    pick = card.viewport.renderer.get_pick_info(((x + 1) * 200, (1 - y) * 200))
    assert card.viewport.drawable(item=card.mesh, identifier="mesh").vertex_from_pick(pick) == 4


# ----------------------------------------------------------------------------------------------------------------------
def test_meshes_share_images_and_reread_them(card):
    """
    Two meshes with the same image use one texture. A file which has changed on disk is
    read again once the surface is next shown.

    """
    path = card.image("first.png", ["red", "green", "blue", "yellow"])
    card.materials[0].set_diffuse_texture(path)
    other = card.scene.add_item("mesh")
    other.set_faces([[0, 5, 0], [1, 5, 0], [1, 6, 0]], [[0, 1, 2]])
    other.add_material(card.materials[0])
    card.seen(square=0)
    shown = [
        card.viewport.drawable(item=item, identifier=TEXTURED).material.bindings()["t_images"][1].texture
        for item in (card.mesh, other)
    ]
    assert shown[0] is shown[1]
    assert shown[0].generate_mipmaps

    changed = ["blue"] * 4
    card.image("first.png", changed)
    os.utime(path, (2_000_000_000, 2_000_000_000))
    card.viewport.display_settings.set(key="mesh.surface", value="mesh.shaded")
    card.seen(square=0)
    card.viewport.display_settings.set(key="mesh.surface", value=TEXTURED)
    assert card.seen(square=0) == changed

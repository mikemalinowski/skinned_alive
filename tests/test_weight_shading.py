"""
The surfaces which draw weights as lines, bands, dots and patterns.
"""
import numpy as np
import pytest
from rendercanvas.offscreen import OffscreenRenderCanvas

import skinned_alive
import skinned_alive.viewport
from skinned_alive.testing import add_to_stack

ONE_BONE = ["mesh.weight_contours", "mesh.weight_bands", "mesh.any_bone_weight"]
ALL_BONES = ["mesh.bone_territories", "mesh.bone_share_dots", "mesh.bone_patterns"]
SIDE = 5


# ----------------------------------------------------------------------------------------------------------------------
class Sheet:
    """
    A flat grid facing the camera with two bones, where the weight goes from all of the
    first on the left to all of the second on the right.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, app):
        """
        Makes the sheet and a viewport which shows only it.

        Args:
            app: The app.

        """
        self.scene = app.scene()
        self.mesh = self.scene.add_item("mesh")
        self.across = np.tile(np.linspace(0.0, 1.0, SIDE), SIDE)
        self.mesh.set_faces(
            [
                [x, y, 0.0]
                for y in np.linspace(0.0, 1.0, SIDE)
                for x in np.linspace(0.0, 1.0, SIDE)
            ],
            [
                [corner, corner + 1, corner + SIDE + 1, corner + SIDE]
                for row in range(SIDE - 1)
                for corner in range(row * SIDE, row * SIDE + SIDE - 1)
            ],
        )
        item = self.scene.add_item("skin")
        add_to_stack(mesh=self.mesh, deformer=item)
        self.skin = item.trait("skin")
        self.bones = [
            self.scene.add_item("bone")
            for _ in range(2)
        ]
        for bone in self.bones:
            self.skin.add_bone(bone)
        self.skin.set_weights(np.column_stack([1.0 - self.across, self.across]).tolist())

        self.canvas = OffscreenRenderCanvas(size=(400, 400), pixel_ratio=1)
        self.viewport = skinned_alive.viewport.Viewport(canvas=self.canvas, scene=self.scene)
        self.scene.selection().select(type_identifier="bones", entries=self.bones[1])

        self.viewport.display_settings.set(key="mesh.vertices", value=None)

        # -- So that how near and far the camera sees fits the sheet
        self.viewport.frame_all()

    # ------------------------------------------------------------------------------------------------------------------
    def show(self, surface, eye=(0.5, 0.5, 1.2), target=(0.5, 0.5, 0.0)):
        """
        Draws the sheet with a surface.

        Args:
            surface: The identifier of the surface.
            eye: Where to look from.
            target: Where to look at, which is the middle of the sheet.

        Returns:
            The red, green and blue of the pixels in the middle of the picture, where
            there is only the sheet.

        """
        self.viewport.display_settings.set(key="mesh.surface", value=surface)
        self.viewport.sync()
        self.viewport.camera.local.position = eye
        self.viewport.camera.look_at(target)
        return np.asarray(self.canvas.draw())[130:270, 130:270, :3].astype(float)

    # ------------------------------------------------------------------------------------------------------------------
    def material(self, surface):
        """
        Gives the material of the surface which is shown.

        Args:
            surface: The identifier of the surface.

        Returns:
            The material.

        """
        return self.viewport.drawable(item=self.mesh, identifier=surface).material


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def sheet(app):
    """
    Gives the sheet, and closes its viewport afterwards.

    Args:
        app: The app.

    """
    sheet = Sheet(app=app)
    yield sheet
    sheet.viewport.close()


# ----------------------------------------------------------------------------------------------------------------------
def test_each_style_is_its_own_picture(sheet):
    """
    Every style is drawn by its own shader, also when another was drawn before it, and
    going back to one gives the same picture.

    """
    pictures = {
        surface: sheet.show(surface=surface)
        for surface in ["mesh.shaded", *ONE_BONE, *ALL_BONES]
    }
    names = list(pictures)
    for index, first in enumerate(names):
        for second in names[index + 1:]:
            assert np.abs(pictures[first] - pictures[second]).mean() > 3, (first, second)
    np.testing.assert_allclose(sheet.show(surface="mesh.weight_bands"), pictures["mesh.weight_bands"], atol=1)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("surface", ONE_BONE + ALL_BONES)
def test_a_surface_follows_the_weights(sheet, surface):
    """
    It changes with the weights, can still be picked, and keeps up with new vertices.

    """
    before = sheet.show(surface=surface)
    sheet.skin.set_weights([[1.0, 0.0]] * SIDE ** 2)
    after = sheet.show(surface=surface)
    assert np.abs(before - after).mean() > 3

    pick = sheet.viewport.renderer.get_pick_info((201, 199))
    mesh = sheet.viewport.drawable(item=sheet.mesh, identifier="mesh")
    assert pick["world_object"] is mesh.mesh.world_object
    assert mesh.vertex_from_pick(pick) == SIDE ** 2 // 2

    # -- More vertices than the skin has weights for
    sheet.mesh.set_faces([[x, y, 0.0] for x, y in np.random.default_rng(0).uniform(size=(90, 2))], [[0, 1, 2]] * 40)
    sheet.show(surface=surface)

    # -- The skin has nothing to show with no bones
    for bone in sheet.bones:
        sheet.skin.remove_bone(bone)
    sheet.scene.selection().clear()
    sheet.show(surface=surface)


# ----------------------------------------------------------------------------------------------------------------------
def test_lines_are_where_the_weight_is(sheet):
    """
    The bold line is at half, which is in the middle of the picture. Its width and the
    number of steps are preferences.

    """
    def dark_columns():
        """
        Counts the columns near the middle which are dark all the way down.

        Returns:
            The number of columns, and where they are on average.

        """
        dark = np.flatnonzero(sheet.show(surface="mesh.weight_bands")[:, 58:82].max(axis=(0, 2)) < 150) + 58
        return len(dark), dark.mean()

    thin, middle = dark_columns()
    assert 67 < middle < 72
    skinned_alive.preferences.set_preference(preference_id="viewport.weights.line_width", value=4.0)
    assert dark_columns()[0] > thin + 1

    skinned_alive.preferences.set_preference(preference_id="viewport.weights.line_width", value=0.0)
    ten = sheet.show(surface="mesh.weight_bands")
    skinned_alive.preferences.set_preference(preference_id="viewport.weights.steps", value=3)
    assert np.abs(sheet.show(surface="mesh.weight_bands") - ten).mean() > 3


# ----------------------------------------------------------------------------------------------------------------------
def test_any_weight_is_red(sheet):
    """
    The least weight is as red as all of it, no weight is navy, and there is a sharp edge
    between the two. With no bone selected it is all navy.

    """
    pictures = []
    for weight in (0.001, 1.0):
        weights = np.where(sheet.across > 0.3, weight, 0.0)
        sheet.skin.set_weights(np.column_stack([1.0 - weights, weights]).tolist())
        pictures.append(sheet.show(surface="mesh.any_bone_weight"))
    np.testing.assert_allclose(pictures[0], pictures[1], atol=1)

    # -- Columns are either one or the other, apart from the few of the edge
    red, green, blue = pictures[0].mean(axis=0).T
    is_red = (red > 3 * blue) & (red > 3 * green)
    is_navy = (blue > 1.3 * red) & (blue > 1.3 * green)
    assert is_navy[0] and is_red[-1]
    assert np.count_nonzero(~is_red & ~is_navy) <= 4
    assert np.flatnonzero(is_navy).max() < np.flatnonzero(is_red).min()

    sheet.scene.selection().clear()
    red, _, blue = sheet.show(surface="mesh.any_bone_weight").reshape(-1, 3).T
    assert (blue > 1.3 * red).all()


# ----------------------------------------------------------------------------------------------------------------------
def test_dots_show_the_shares(sheet):
    """
    The area of the dots is the share of the bone with less weight, and none of the
    colours are mixed.

    """
    skinned_alive.preferences.set_preference(preference_id="viewport.weights.pattern_size", value=8.0)
    sheet.skin.set_weights([[1.0, 0.0]] * SIDE ** 2)
    first = sheet.show(surface="mesh.bone_share_dots").mean(axis=(0, 1))
    sheet.skin.set_weights([[0.0, 1.0]] * SIDE ** 2)
    second = sheet.show(surface="mesh.bone_share_dots").mean(axis=(0, 1))

    sheet.skin.set_weights([[0.75, 0.25]] * SIDE ** 2)
    pixels = sheet.show(surface="mesh.bone_share_dots")
    is_second = np.linalg.norm(pixels - second, axis=2) < np.linalg.norm(pixels - first, axis=2)
    assert is_second.mean() == pytest.approx(0.25, abs=0.06)


# ----------------------------------------------------------------------------------------------------------------------
def test_dots_on_an_even_split_are_whole(sheet):
    """
    Pixels agree on which bone is around a dot when its middle is where both have the
    same weight. Otherwise rounding makes such dots grainy.

    """
    skinned_alive.preferences.set_preference(preference_id="viewport.weights.pattern_size", value=40.0)

    # -- Larger and to one side, with middles of dots on the line at half. Where the
    # -- weights are the same numbers as the positions, the rounding cancels out.
    points = np.asarray(sheet.mesh.get_vertex_positions()).reshape(-1, 3)
    sheet.mesh.set_vertex_positions((points * 3.0 + [1.0, 0.0, 0.0]).tolist())
    sheet.viewport.frame_all()
    between = []
    for eye in ((2.5, 1.5, 3.6), (3.7, 2.4, 3.3), (1.6, 2.1, 3.0)):
        pixels = sheet.show(surface="mesh.bone_share_dots", eye=eye, target=(2.5, 1.5, 0.0))

        # -- Grain is smoothed into shades between the colours of the two bones, which
        # -- are otherwise only at the edges of the dots
        first, second = pixels[70, 2], pixels[70, -3]
        shares = (pixels - first) @ (second - first) / np.sum((second - first) ** 2)
        between.append(((shares > 0.2) & (shares < 0.8)).mean())
    assert max(between) < 0.08, between


# ----------------------------------------------------------------------------------------------------------------------
def test_patterns_stay_on_the_surface(sheet):
    """
    Where the vertices are at rest is what patterns are drawn on, so it is not changed
    by posing the bones.

    """
    sheet.show(surface="mesh.bone_patterns")
    material = sheet.material(surface="mesh.bone_patterns")
    rest = material.bindings()["s_rest"].data.copy()
    np.testing.assert_allclose(rest, sheet.mesh.get_vertex_positions())

    transform = sheet.bones[1].trait("transform")
    transform.add_layer("pose")
    transform.set_position([0.0, 0.0, 0.3], "pose")
    sheet.show(surface="mesh.bone_patterns")
    assert np.ptp(np.asarray(sheet.mesh.get_deformed_positions())[:, 2]) > 0.2
    np.testing.assert_array_equal(material.bindings()["s_rest"].data, rest)


# ----------------------------------------------------------------------------------------------------------------------
def test_many_bones_on_a_vertex(sheet):
    """
    There can be more bones on a vertex than a pixel has room for. The rest are shown
    in grey, and what each vertex has is kept in full.

    """
    skinned_alive.preferences.set_preference(preference_id="skin.influences.max", value=32)
    for _ in range(30):
        sheet.skin.add_bone(sheet.scene.add_item("bone"))
    weights = np.full((SIDE ** 2, 32), 0.5 / 31, dtype=np.float32)
    weights[:, 3] = 0.5
    sheet.skin.set_weights_array(weights)
    for surface in ALL_BONES:
        assert np.ptp(sheet.show(surface=surface)) > 0 or surface == "mesh.bone_territories"

    bindings = sheet.material(surface="mesh.bone_patterns").bindings()
    offsets = bindings["s_offsets"].data
    assert offsets.tolist() == list(range(0, 32 * SIDE ** 2 + 1, 32))
    entries = bindings["s_weights"].data[:32]
    assert entries[0].tolist() == [3.0, pytest.approx(0.5, abs=1e-5)]
    assert sorted(entries[:, 0]) == list(range(32))
    assert entries[:, 1].sum() == pytest.approx(1.0, abs=1e-4)


# ----------------------------------------------------------------------------------------------------------------------
def test_bones_which_meet_look_different(app):
    """
    Bones which share vertices have different patterns, and those with the same colour
    are given other shades of it.

    """
    library = skinned_alive.library("weight_shading")
    weights = np.zeros((6, 7))
    for vertex in range(6):
        weights[vertex, vertex:vertex + 2] = 0.5
    colours, patterns = library.bone_looks(colours=[(0.9, 0.3, 0.3)] * 7, weights=weights)
    assert (np.diff(patterns) != 0).all()
    assert (np.linalg.norm(np.diff(colours, axis=0), axis=1) > 0.3).all()
    np.testing.assert_allclose(colours[0], (0.9, 0.3, 0.3))

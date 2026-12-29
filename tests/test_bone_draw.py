"""
Tests for drawing bones: that the style can be changed, that a style is free to
use the colour and opacity as it likes, and that a parent owns what is between
it and its children.
"""
import logging

import numpy as np
import pygfx
import pytest
from Qt import QtCore, QtWidgets
from rendercanvas.offscreen import RenderCanvas

import skinned_alive
from skinned_alive import preferences
from skinned_alive.extensions.drawables.plugins.bone_draw.bone_draw import BoneDraw
from skinned_alive.extensions.drawables.plugins.bone_draw.draw_style import (
    BoneDrawStyleFactory,
    available_draw_styles,
)
from skinned_alive.ui.widgets.viewport_bar import ViewportBar

DRAW_STYLE = "internal.viewport.bones.draw_style"

STUDIO_STYLES = """
from skinned_alive import preferences
from skinned_alive.extensions.drawables.plugins.bone_draw import shapes
from skinned_alive.extensions.drawables.plugins.bone_draw.draw_style import BoneDrawStyle


class RedStyle(BoneDrawStyle):
    identifier = "studio_red"
    preferences = [
        preferences.Preference(
            preference_id="viewport.studio_red.size",
            default_value=0.1,
            ui_type="float",
        ),
    ]

    def build(self):
        self.ball = shapes.build_ball(radius=0.1)
        return [self.ball]

    def update(self, state):
        self.ball.material.color = "#ff0000"
        self.ball.material.opacity = 0.5 * state.opacity


class BrokenStyle(BoneDrawStyle):
    identifier = "studio_broken"

    def build(self):
        raise RuntimeError("broken on purpose")
"""


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def viewport(app):
    """
    Gives a viewport of the app with a root bone at the origin, and a child bone
    two units to the right of it, in its root and child attributes.

    """
    viewport = app.add_viewport(canvas=RenderCanvas(size=(200, 200)))
    viewport.root = app.scene().add_item("bone")
    viewport.child = app.scene().add_item("bone")
    viewport.root.add_child(viewport.child)
    viewport.child.set_position([2.0, 0.0, 0.0])
    viewport.sync()
    return viewport


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def studio_styles(tmp_path, monkeypatch):
    """
    Adds the styles above from a plugin folder outside of the project.

    """
    (tmp_path / "studio_styles.py").write_text(STUDIO_STYLES, encoding="utf-8")
    monkeypatch.setenv(skinned_alive.constants.PLUGIN_ENVVAR, str(tmp_path))
    monkeypatch.setattr(BoneDrawStyleFactory, "instance", None)


# ----------------------------------------------------------------------------------------------------------------------
def bone_draw_for(viewport, bone):
    """
    Gives the drawable of a bone, brought up to date.

    Args:
        viewport: The viewport.
        bone: The bone item.

    Returns:
        The BoneDraw.

    """
    viewport.sync()
    return viewport.drawable(item=bone, identifier="bone")


# ----------------------------------------------------------------------------------------------------------------------
def item_between_bones(viewport):
    """
    Draws a frame, and picks half way between the two bones.

    Args:
        viewport: The viewport, from the fixture.

    Returns:
        The item found there, or None.

    """
    viewport.frame_all()
    viewport.canvas.draw()

    # -- frame_all looks at the middle of what is drawn. Lines are thin, so look
    # -- a few pixels round it.
    for x in range(94, 107):
        for y in range(94, 107):
            world_object = viewport.renderer.get_pick_info((x, y))["world_object"]
            drawable = viewport.drawable_for_world_object(world_object=world_object)
            if drawable is not None:
                return drawable.item()
    return None


# ----------------------------------------------------------------------------------------------------------------------
def test_the_style_preference(viewport):
    """
    The preference is not shown in the preferences panel. Changing it replaces
    what is drawn, in the same drawable, and leaves nothing of the last style.

    """
    assert preferences.default_preference(DRAW_STYLE) == "octahedron"
    assert preferences.preference_declarations()[DRAW_STYLE].ui_type is None

    bone_draw = bone_draw_for(viewport, viewport.root)
    for draw_style in available_draw_styles():
        preferences.set_preference(DRAW_STYLE, draw_style.identifier)
        assert bone_draw_for(viewport, viewport.root) is bone_draw
        assert type(bone_draw.draw_style) is draw_style
        assert len(bone_draw.holder.children) == 2

    preferences.reset_preference(DRAW_STYLE)
    assert bone_draw_for(viewport, viewport.root).draw_style.identifier == "octahedron"


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("identifier", ["ball_and_line", "octahedron", "dotted"])
def test_the_parent_owns_what_is_between(viewport, identifier):
    """
    A click between two bones finds the parent, whichever style draws it.

    """
    preferences.set_preference(DRAW_STYLE, identifier)
    assert item_between_bones(viewport) is viewport.root


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("identifier", ["ball_and_line", "octahedron", "dotted"])
def test_every_style_can_be_seen(viewport, identifier):
    """
    Each style changes the picture, less so at a lower opacity.

    """
    preferences.set_preference(DRAW_STYLE, identifier)
    settings = viewport.display_settings
    viewport.frame_all()

    def picture():
        """
        Draws a frame.

        Returns:
            The colours of its pixels.

        """
        return np.asarray(viewport.canvas.draw())[..., :3].astype(int)

    full = picture()
    settings.set(key=BoneDraw.opacity_key, value=0.4)
    faded = picture()
    settings.set(key=BoneDraw.visible_key, value=False)
    without = picture()
    assert np.abs(full - without).sum() > np.abs(faded - without).sum() > 0


# ----------------------------------------------------------------------------------------------------------------------
def test_octahedrons_multiply_their_own_opacity(viewport):
    """
    The octahedrons are see-through to begin with, and the user fades them
    further. The ball is as opaque as the user asks.

    """
    preferences.set_preference(DRAW_STYLE, "octahedron")
    draw_style = bone_draw_for(viewport, viewport.root).draw_style
    assert draw_style.octahedrons.material.opacity == pytest.approx(0.5)

    viewport.display_settings.set(key=BoneDraw.opacity_key, value=0.5)
    viewport.sync()
    assert draw_style.octahedrons.material.opacity == pytest.approx(0.25)
    assert draw_style.ball.material.opacity == pytest.approx(0.5)


# ----------------------------------------------------------------------------------------------------------------------
def test_octahedrons_face_outwards(viewport, app):
    """
    Every triangle faces away from the middle of its octahedron, whichever way
    the bone points, as the others are not drawn. A child in the same place as
    its parent is left out.

    """
    preferences.set_preference(DRAW_STYLE, "octahedron")
    for position in ([0.0, -3.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 2.0, 0.5]):
        child = app.scene().add_item("bone")
        viewport.root.add_child(child)
        child.set_position(position)

    octahedrons = bone_draw_for(viewport, viewport.root).draw_style.octahedrons
    corners = octahedrons.geometry.positions.data
    triangles = octahedrons.geometry.indices.data
    assert (len(corners), len(triangles)) == (4 * 6, 4 * 8)

    for triangle in triangles:
        first, second, third = corners[triangle]
        first_corner = triangle[0] // 6 * 6
        middle = corners[first_corner:first_corner + 6].mean(axis=0)
        normal = np.cross(second - first, third - first)
        assert np.dot(normal, first - middle) > 0

    child.set_position([0.0, 0.0, 0.0])
    octahedrons = bone_draw_for(viewport, viewport.root).draw_style.octahedrons
    assert len(octahedrons.geometry.positions.data) == 3 * 6


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("identifier", ["ball_and_line", "octahedron", "dotted"])
@pytest.mark.parametrize("length", [0.3, 2.0, 200.0])
def test_a_bone_with_no_children_can_be_clicked(viewport, length, identifier):
    """
    The ball is all there is of the last bone in a chain, so it can be clicked
    a few pixels from its middle whatever the scale of the scene.

    """
    preferences.set_preference(DRAW_STYLE, identifier)
    viewport.child.set_position([length, 0.0, 0.0])
    viewport.frame_all()
    viewport.canvas.draw()

    clip = np.asarray(viewport.camera.camera_matrix) @ [length, 0.0, 0.0, 1.0]
    x = (clip[0] / clip[3] + 1.0) * 100.0
    y = (1.0 - clip[1] / clip[3]) * 100.0
    for offset in [(0, 0), (3, 0), (-3, 0), (0, 3), (0, -3)]:
        pick_info = viewport.renderer.get_pick_info((x + offset[0], y + offset[1]))
        drawable = viewport.drawable_for_world_object(world_object=pick_info["world_object"])
        assert drawable is not None and drawable.item() is viewport.child


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("identifier", ["ball_and_line", "octahedron", "dotted"])
def test_a_lone_bone_can_be_framed(viewport, identifier):
    """
    Its ball has no size in the world, which must not put the camera inside it.

    """
    preferences.set_preference(DRAW_STYLE, identifier)
    viewport.child.set_visibility(False)
    viewport.frame_all()
    assert np.linalg.norm(viewport.camera.world.position) == pytest.approx(300.0, rel=0.01)


# ----------------------------------------------------------------------------------------------------------------------
def test_the_parent_follows_its_children(viewport, app):
    """
    The line follows a child which moves on its own, is hidden, or is moved to
    another parent.

    """
    def line_ends():
        """
        Gives where the lines of the root bone go.

        Returns:
            A position for each line, or nothing when they are hidden.

        """
        lines = bone_draw_for(viewport, viewport.root).draw_style.lines
        return lines.geometry.positions.data[1::2].tolist() if lines.visible else []

    preferences.set_preference(DRAW_STYLE, "ball_and_line")
    assert line_ends() == [[2.0, 0.0, 0.0]]
    viewport.child.set_position([0.0, 3.0, 0.0])
    assert line_ends() == [[0.0, 3.0, 0.0]]

    second = app.scene().add_item("bone")
    viewport.root.add_child(second)
    second.set_position([1.0, 0.0, 0.0])
    assert line_ends() == [[0.0, 3.0, 0.0], [1.0, 0.0, 0.0]]

    second.set_visibility(False)
    assert line_ends() == [[0.0, 3.0, 0.0]]
    viewport.child.set_parent(second)
    assert line_ends() == []


# ----------------------------------------------------------------------------------------------------------------------
def test_a_bone_below_a_transform_has_a_link(viewport, app):
    """
    No bone owns the line from a transform to a bone, so the transform link draws
    it. Between two bones it does not.

    """
    assert viewport.drawable(item=viewport.root, identifier="transform_link") is None

    transform = app.scene().add_item(["transform"])
    transform.add_child(viewport.root)
    viewport.sync()
    assert viewport.drawable(item=viewport.root, identifier="transform_link").line.visible
    assert viewport.drawable(item=viewport.child, identifier="transform_link") is None


# ----------------------------------------------------------------------------------------------------------------------
def test_labels_are_drawn_over_bones(viewport):
    """
    What a style builds is sorted by its own render order. In a gfx.Group it would
    be drawn over labels, whatever its order.

    """
    bone_draw = bone_draw_for(viewport, viewport.root)
    assert not isinstance(bone_draw.holder, pygfx.Group)
    for world_object in bone_draw.holder.children:
        assert world_object.render_order < skinned_alive.viewport.layers.ANNOTATION


# ----------------------------------------------------------------------------------------------------------------------
def test_a_style_from_a_plugin_folder(viewport, studio_styles):
    """
    A style can ignore the colour, use the opacity as it likes, and have
    preferences.

    """
    preferences.set_preference(DRAW_STYLE, "studio_red")
    bone_draw = bone_draw_for(viewport, viewport.root)
    viewport.display_settings.set(key=BoneDraw.opacity_key, value=0.5)
    viewport.sync()

    material = bone_draw.draw_style.ball.material
    assert material.opacity == pytest.approx(0.25)
    assert tuple(material.color)[:3] == (1.0, 0.0, 0.0)
    assert preferences.get_preference("viewport.studio_red.size") == 0.1


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("identifier", ["studio_broken", "studio_gone"])
def test_a_style_which_can_not_be_used(viewport, studio_styles, identifier, caplog):
    """
    A style which is broken or missing is logged, and the default is used.

    """
    with caplog.at_level(logging.WARNING):
        preferences.set_preference(DRAW_STYLE, identifier)
        assert bone_draw_for(viewport, viewport.root).draw_style.identifier == "ball_and_line"
    assert identifier in caplog.text
    assert preferences.get_preference(DRAW_STYLE) == identifier


# ----------------------------------------------------------------------------------------------------------------------
def test_the_style_button(viewport):
    """
    The bar has a button which steps through the styles, for every viewport. It
    follows the preference, and lets go of it once the bar has gone.

    """
    qt_application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    before = len(preferences.Preferences.changed._callables)
    bar = ViewportBar(viewport=viewport)
    button = bar.widgets()["bone"].draw_style_button
    assert button.choices() == ["ball_and_line", "octahedron", "dotted"]

    button.click()
    assert preferences.get_preference(DRAW_STYLE) == "dotted"
    assert bone_draw_for(viewport, viewport.root).draw_style.identifier == "dotted"

    preferences.set_preference(DRAW_STYLE, "ball_and_line")
    assert button.active_choice() == "ball_and_line"

    bar.deleteLater()
    qt_application.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    assert len(preferences.Preferences.changed._callables) == before


# ----------------------------------------------------------------------------------------------------------------------
def test_octahedrons_have_black_edges(viewport):
    """
    They darken the bone, on the sides facing the camera. A click on an edge finds the
    bone.

    """
    preferences.set_preference(DRAW_STYLE, "octahedron")
    draw_style = bone_draw_for(viewport, viewport.root).draw_style
    viewport.frame_all()
    with_edges = np.asarray(viewport.canvas.draw())[..., :3].astype(int)
    draw_style.edges.visible = False
    without = np.asarray(viewport.canvas.draw())[..., :3].astype(int)
    draw_style.edges.visible = True

    # -- Where an edge is smoothed a pixel or two may come out lighter
    darker = np.count_nonzero((without - with_edges).max(axis=2) > 20)
    assert darker > 20 * np.count_nonzero((with_edges - without).max(axis=2) > 20)
    assert 20 < darker < 1000
    assert draw_style.edges.material.opacity == draw_style.ball.material.opacity
    assert not draw_style.edges.material.pick_write

    # -- They follow when there are more octahedrons
    another = viewport.scene().add_item("bone")
    viewport.root.add_child(another)
    another.set_position([0.0, 2.0, 0.0])
    viewport.sync()
    assert draw_style.edges.geometry is draw_style.octahedrons.geometry
    assert len(draw_style.edges.geometry.positions.data) == 12

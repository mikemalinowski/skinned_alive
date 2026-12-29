"""
Tests the viewport's slots, required drawables and display settings, drawing into
an offscreen canvas.
"""
import gc
import logging
import weakref

import numpy as np
import pytest

gfx = pytest.importorskip("pygfx")
offscreen = pytest.importorskip("rendercanvas.offscreen")

import skinned_alive
import skinned_alive.viewport
from skinned_alive import preferences
from skinned_alive.viewport.drawables import dependency_depths


# ----------------------------------------------------------------------------------------------------------------------
def build_strip(scene: skinned_alive.Scene, name: str) -> skinned_alive.Item:
    """
    Builds a strip of two quads along x, with six vertices.

    Args:
        scene: The scene to build it in.
        name: The name to give the mesh.

    Returns:
        The mesh item.

    """
    mesh = scene.add_item("mesh")
    mesh.set_name(name)
    mesh.set_faces(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
        ],
        [
            [0, 1, 4, 3],
            [1, 2, 5, 4],
        ],
    )
    return mesh


# ----------------------------------------------------------------------------------------------------------------------
def build_skinned_strip(scene: skinned_alive.Scene) -> tuple:
    """
    Builds a strip skinned to two bones. The middle two vertices are moved by
    both bones, and the rest by one.

    Args:
        scene: The scene to build it in.

    Returns:
        The mesh, deformer stack, skin and bones, as (mesh, stack, skin, bones).

    """
    mesh = build_strip(scene=scene, name="skinned")

    bones = []
    for name, position in (("left", [0.0, 0.5, 0.0]), ("right", [2.0, 0.5, 0.0])):
        bone = scene.add_item("bone")
        bone.set_name(name)
        bone.set_position(position)
        bones.append(bone)

    stack = scene.add_item("deformer_stack")
    stack.set_name("stack")
    mesh.add_child(stack)

    skin = scene.add_item("skin")
    skin.set_name("skin")
    stack.add_deformer(skin)
    for bone in bones:
        skin.add_bone(bone)

    skin.set_weights(
        [
            [1.0, 0.0],
            [0.5, 0.5],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.5, 0.5],
            [0.0, 1.0],
        ],
    )
    return mesh, stack, skin, bones


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def scene() -> skinned_alive.Scene:
    """
    Gives an empty scene.

    Returns:
        A new scene.

    """
    return skinned_alive.Scene()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def viewport(scene: skinned_alive.Scene) -> skinned_alive.viewport.Viewport:
    """
    Gives a viewport onto the scene which draws into an offscreen canvas.

    Args:
        scene: The scene to draw.

    Returns:
        The viewport.

    """
    canvas = offscreen.RenderCanvas(size=(64, 64))
    return skinned_alive.viewport.Viewport(scene, canvas=canvas)


# ----------------------------------------------------------------------------------------------------------------------
def identifiers(viewport: skinned_alive.viewport.Viewport, item: skinned_alive.Item) -> list[str]:
    """
    Brings the viewport up to date and lists the drawables bound to an item.

    Args:
        viewport: The viewport.
        item: The item.

    Returns:
        The identifiers of the item's drawables, in dependency order.

    """
    viewport.sync()
    return [
        drawable.identifier
        for drawable in viewport.drawables(item)
    ]


# ----------------------------------------------------------------------------------------------------------------------
def test_display_settings_prefer_item_values():
    """
    A value set for an item wins over one for the whole viewport, None is a
    value, and changed is only emitted for real changes.

    """
    display = skinned_alive.viewport.DisplaySettings()
    scene = skinned_alive.Scene()
    item = build_strip(scene=scene, name="strip")

    changes = []
    display.changed.connect(lambda key, changed_item: changes.append((key, changed_item)))

    assert display.get(key="mesh.surface", item=item) is skinned_alive.viewport.UNSET

    display.set(key="mesh.surface", value="mesh.bone_colours")
    display.set(key="mesh.surface", value="mesh.bone_colours")
    display.set(key="mesh.surface", value=None, item=item)
    assert display.get(key="mesh.surface") == "mesh.bone_colours"
    assert display.get(key="mesh.surface", item=item) is None

    display.unset(key="mesh.surface", item=item)
    display.unset(key="mesh.surface", item=item)
    assert display.get(key="mesh.surface", item=item) == "mesh.bone_colours"
    assert changes == [
        ("mesh.surface", None),
        ("mesh.surface", item),
        ("mesh.surface", item),
    ]


# ----------------------------------------------------------------------------------------------------------------------
def test_mesh_is_shaded_by_default(scene, viewport):
    """
    A mesh gets the mesh drawable and the default surface, and none of the
    drawables which wait to be asked for.

    """
    mesh, _, _, _ = build_skinned_strip(scene=scene)
    names = identifiers(viewport=viewport, item=mesh)

    assert "mesh" in names
    assert "mesh.shaded" in names
    assert names.index("mesh") < names.index("mesh.shaded")
    for opt_in in ("mesh.bone_colours", "mesh.polygon_edges", "mesh.bones_per_vertex"):
        assert opt_in not in names

    world_object = viewport.drawable(item=mesh, identifier="mesh").mesh.world_object
    assert world_object.visible
    assert world_object.material.color_mode == "uniform"


# ----------------------------------------------------------------------------------------------------------------------
def test_switching_surface_keeps_the_mesh(scene, viewport):
    """
    Changing the surface replaces only the surface drawable, so the mesh
    drawable and its pygfx mesh are the same objects as before.

    """
    mesh, _, _, _ = build_skinned_strip(scene=scene)
    viewport.sync()
    mesh_draw = viewport.drawable(item=mesh, identifier="mesh")
    world_object = mesh_draw.mesh.world_object

    viewport.display_settings.set(key="mesh.surface", value="mesh.bone_colours")
    names = identifiers(viewport=viewport, item=mesh)

    assert "mesh.bone_colours" in names
    assert "mesh.shaded" not in names
    assert viewport.drawable(item=mesh, identifier="mesh") is mesh_draw
    assert mesh_draw.mesh.world_object is world_object
    assert world_object.visible
    assert world_object.material.color_mode == "vertex"

    # -- Two quads have eight corners, each with an RGBA colour
    assert world_object.geometry.colors.data.shape == (8, 4)


# ----------------------------------------------------------------------------------------------------------------------
def test_named_surface_falls_back_when_it_cannot_bind(scene, viewport):
    """
    Asking for bone colours across the viewport leaves a mesh without a skin
    shaded.

    """
    skinned, _, _, _ = build_skinned_strip(scene=scene)
    plain = build_strip(scene=scene, name="plain")

    viewport.display_settings.set(key="mesh.surface", value="mesh.bone_colours")
    assert "mesh.bone_colours" in identifiers(viewport=viewport, item=skinned)
    assert "mesh.shaded" in identifiers(viewport=viewport, item=plain)


# ----------------------------------------------------------------------------------------------------------------------
def test_empty_surface_hides_the_mesh(scene, viewport):
    """
    Setting the surface slot to None leaves it empty, which hides the mesh, and
    unsetting it brings back the default.

    """
    mesh = build_strip(scene=scene, name="plain")
    viewport.sync()
    world_object = viewport.drawable(item=mesh, identifier="mesh").mesh.world_object

    viewport.display_settings.set(key="mesh.surface", value=None)
    assert "mesh.shaded" not in identifiers(viewport=viewport, item=mesh)
    assert not world_object.visible

    viewport.display_settings.unset(key="mesh.surface")
    assert "mesh.shaded" in identifiers(viewport=viewport, item=mesh)
    assert world_object.visible


# ----------------------------------------------------------------------------------------------------------------------
def test_item_values_only_change_that_item(scene, viewport):
    """
    Edges asked for on one mesh are drawn on that mesh alone.

    """
    first = build_strip(scene=scene, name="first")
    second = build_strip(scene=scene, name="second")

    viewport.display_settings.set(key="mesh.edges", value="mesh.polygon_edges", item=first)
    assert "mesh.polygon_edges" in identifiers(viewport=viewport, item=first)
    assert "mesh.polygon_edges" not in identifiers(viewport=viewport, item=second)

    # -- A quad has four edges, and the two quads share one
    edges = viewport.drawable(item=first, identifier="mesh.polygon_edges")
    assert edges.line.geometry.positions.nitems == 7 * 2


# ----------------------------------------------------------------------------------------------------------------------
def test_removing_the_skin_falls_back_to_shaded(scene, viewport):
    """
    Drawables which need a skin go when it is removed from the stack, and the
    surface goes back to the default.

    """
    mesh, stack, skin, _ = build_skinned_strip(scene=scene)
    viewport.display_settings.set(key="mesh.surface", value="mesh.bone_colours")
    viewport.display_settings.set(key="mesh.vertex_marks", value="mesh.bones_per_vertex")
    names = identifiers(viewport=viewport, item=mesh)
    assert "mesh.bone_colours" in names
    assert "mesh.bones_per_vertex" in names

    stack.remove_deformer(skin)
    names = identifiers(viewport=viewport, item=mesh)
    assert "mesh.shaded" in names
    assert "mesh.bone_colours" not in names
    assert "mesh.bones_per_vertex" not in names


# ----------------------------------------------------------------------------------------------------------------------
def test_bones_per_vertex_follows_the_limit(scene, viewport):
    """
    Vertices are flagged when more bones move them than the preference allows,
    and changing the preference flags them again.

    """
    mesh, _, _, _ = build_skinned_strip(scene=scene)
    viewport.display_settings.set(key="mesh.vertex_marks", value="mesh.bones_per_vertex")

    preferences.set_preference("skin.influences.max", 1)
    viewport.sync()
    drawable = viewport.drawable(item=mesh, identifier="mesh.bones_per_vertex")
    assert list(drawable._flagged) == [1, 4]
    assert drawable.points.visible

    preferences.set_preference("skin.influences.max", 2)
    viewport.sync()
    assert len(drawable._flagged) == 0
    assert not drawable.points.visible


# ----------------------------------------------------------------------------------------------------------------------
def test_bones_per_vertex_draws_larger_squares(scene, viewport):
    """
    The squares are one and a half times the size of the vertices, and go under
    those which are selected, so that these can still be told apart.

    """
    mesh, _, _, _ = build_skinned_strip(scene=scene)
    viewport.display_settings.set(key="mesh.vertex_marks", value="mesh.bones_per_vertex")
    preferences.set_preference("skin.influences.max", 1)
    viewport.sync()
    drawable = viewport.drawable(item=mesh, identifier="mesh.bones_per_vertex")
    vertices = viewport.drawable(item=mesh, identifier="mesh.vertices")
    assert drawable.material.marker == "square"
    assert drawable.material.size == pytest.approx(1.5 * vertices.material.size)

    preferences.set_preference("viewport.vertices.size", 8.0)
    assert drawable.material.size == pytest.approx(12.0)
    assert drawable.points.geometry.positions.nitems == 2
    assert not drawable.selected_points.visible

    scene.selection().select("vertices", {mesh: [0, 4]})
    viewport.sync()
    for points, vertex in ((drawable.points, 1), (drawable.selected_points, 4)):
        expected = np.asarray(mesh.get_deformed_positions())[vertex]
        assert points.visible
        assert np.allclose(points.geometry.positions.data, [expected])
    assert drawable.selected_points.render_order < vertices.vertex_points.render_order < drawable.points.render_order


# ----------------------------------------------------------------------------------------------------------------------
def test_dependents_follow_the_deformation(scene, viewport):
    """
    Moving a bone deforms the mesh, and the edges which require the mesh move
    with it in the same frame.

    """
    mesh, _, _, bones = build_skinned_strip(scene=scene)
    viewport.display_settings.set(key="mesh.edges", value="mesh.polygon_edges")
    viewport.sync()
    edges = viewport.drawable(item=mesh, identifier="mesh.polygon_edges")
    before = edges.line.geometry.positions.data.copy()

    bones[1].set_position([2.0, 1.5, 0.0])
    viewport.sync()
    after = edges.line.geometry.positions.data

    assert not np.allclose(before, after)
    assert not edges.is_dirty()


# ----------------------------------------------------------------------------------------------------------------------
def test_every_surface_renders(scene, viewport):
    """
    Every way of colouring the mesh draws without error, including a ramp,
    which no drawable uses yet.

    """
    mesh, _, _, _ = build_skinned_strip(scene=scene)
    viewport.display_settings.set(key="mesh.edges", value="mesh.polygon_edges")
    viewport.display_settings.set(key="mesh.vertex_marks", value="mesh.bones_per_vertex")
    preferences.set_preference("skin.influences.max", 1)
    viewport.frame_all()

    for surface in ("mesh.shaded", "mesh.bone_colours", None):
        viewport.display_settings.set(key="mesh.surface", value=surface)
        image = np.asarray(viewport.canvas.draw())
        assert image.shape[:2] == (64, 64)

    viewport.display_settings.set(key="mesh.surface", value="mesh.shaded")
    viewport.sync()
    mesh_draw = viewport.drawable(item=mesh, identifier="mesh")
    mesh_draw.set_vertex_scalars(values=np.linspace(0.0, 1.0, 6), ramp=gfx.cm.viridis)
    viewport.canvas.draw()
    assert mesh_draw.mesh.world_object.material.color_mode == "vertex_map"


# ----------------------------------------------------------------------------------------------------------------------
def test_broken_requirements_are_logged(caplog):
    """
    Drawables which require each other in a cycle, or require one which does
    not exist, are left out and logged, and the rest are given depths.

    """
    class First(skinned_alive.viewport.Drawable):
        identifier = "test.first"
        required_drawables = ["test.second"]

    class Second(skinned_alive.viewport.Drawable):
        identifier = "test.second"
        required_drawables = ["test.first"]

    class Orphan(skinned_alive.viewport.Drawable):
        identifier = "test.orphan"
        required_drawables = ["test.missing"]

    class Base(skinned_alive.viewport.Drawable):
        identifier = "test.base"

    class Dependent(skinned_alive.viewport.Drawable):
        identifier = "test.dependent"
        required_drawables = ["test.base"]

    with caplog.at_level(logging.ERROR):
        depths = dependency_depths(
            drawable_classes=(
                First,
                Second,
                Orphan,
                Base,
                Dependent,
            ),
        )

    assert depths == {Base: 0, Dependent: 1}
    assert "cycle" in caplog.text
    assert "test.missing" in caplog.text


# -- Closing
# ----------------------------------------------------------------------------------------------------------------------
class CountingCanvas(offscreen.RenderCanvas):
    """
    An offscreen canvas which counts the draws asked of it.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args, **kwargs):
        """
        Creates the canvas with no draws counted.

        Args:
            *args: Passed on to the canvas.
            **kwargs: Passed on to the canvas.

        """
        self.draw_requests = 0
        super().__init__(*args, **kwargs)

    # ------------------------------------------------------------------------------------------------------------------
    def request_draw(self, draw_function=None):
        """
        Counts the request, then asks for the draw as usual.

        Args:
            draw_function: The draw function to set, if any.

        """
        self.draw_requests += 1
        super().request_draw(draw_function)


# ----------------------------------------------------------------------------------------------------------------------
def test_a_closed_viewport_is_disconnected_and_freed(scene):
    """
    Checks a closed viewport is freed, and that later scene, selection and
    preference changes ask its canvas for no draws.

    Args:
        scene: The scene fixture.

    """
    canvas = CountingCanvas(size=(64, 64))
    viewport = skinned_alive.viewport.Viewport(scene, canvas=canvas)
    build_strip(scene=scene, name="strip")
    viewport.sync()
    assert viewport.drawables(scene.all_items()[0])

    viewport.close()
    assert viewport.is_closed()

    # -- Nothing the scene, selection or preferences emit reaches it, and
    # -- the canvas, which is still alive, no longer holds it
    reference = weakref.ref(viewport)
    del viewport
    gc.collect()
    assert reference() is None

    # -- Changing things afterwards asks the canvas for nothing
    requests = canvas.draw_requests
    build_strip(scene=scene, name="another")
    scene.selection().select(
        type_identifier="transforms",
        entries=scene.all_items(),
    )
    preferences.set_preference("skin.influences.max", 2)
    assert canvas.draw_requests == requests


# ----------------------------------------------------------------------------------------------------------------------
def test_closing_twice_is_fine(viewport):
    """
    Checks a viewport can be closed twice, and asked to draw once closed.

    Args:
        viewport: The viewport fixture.

    """
    viewport.close()
    viewport.close()
    viewport.request_draw()
    assert viewport.is_closed()


# ----------------------------------------------------------------------------------------------------------------------
def test_removing_a_viewport_from_the_app_closes_it(app):
    """
    Checks removing a viewport from the app closes it and makes another
    active, and closing the app closes the rest.

    Args:
        app: The App fixture.

    """
    first = app.add_viewport(canvas=offscreen.RenderCanvas(size=(64, 64)))
    second = app.add_viewport(canvas=offscreen.RenderCanvas(size=(64, 64)))

    app.remove_viewport(first)
    assert first.is_closed()
    assert app.viewports() == [second]
    assert app.active_viewport() is second

    app.close()
    assert second.is_closed()
    assert app.viewports() == []
    assert app.active_viewport() is None


# ----------------------------------------------------------------------------------------------------------------------
def test_a_surface_does_not_cover_what_lies_on_it(scene):
    """
    The points and lines of a mesh seen at an angle are as large with its surface
    as without it, rather than half buried in it.

    """
    preferences.set_preference("viewport.vertices.colour", [1, 0, 0, 1])
    preferences.set_preference("viewport.edges.colour", [0, 0, 1, 1])
    build_strip(scene=scene, name="strip")

    viewport = skinned_alive.viewport.Viewport(scene, canvas=offscreen.RenderCanvas(size=(1200, 800)))
    settings = viewport.display_settings
    settings.set(key="label_draw", value=False)
    settings.set(key="mesh.edges", value="mesh.polygon_edges")
    viewport.camera.show_object((1.0, 0.5, 0.0, 1.2), view_dir=(-1.0, -0.6, -0.6), up=(0, 1, 0))

    def counts():
        """
        Draws a frame.

        Returns:
            How many pixels are red, and how many are blue.

        """
        image = np.asarray(viewport.canvas.draw()).astype(int)
        red = image[..., 0] - image[..., 1:3].max(axis=-1)
        blue = image[..., 2] - image[..., :2].max(axis=-1)
        return int((red > 100).sum()), int((blue > 100).sum())

    points, lines = counts()
    settings.set(key="mesh.surface", value=None)
    all_points, all_lines = counts()
    assert all_points > 50 and all_lines > 200

    # -- Their edges blend with what is behind them, so the counts differ a little
    assert points >= all_points * 0.9
    assert lines >= all_lines * 0.9

# ----------------------------------------------------------------------------------------------------------------------
def test_the_grid_follows_its_preferences(viewport):
    """
    Checks the ground grid of an open viewport changes with its preferences,
    and goes back to being endless when they are cleared.

    Args:
        viewport: The viewport fixture.

    """
    grid = viewport.ground_grid
    assert grid.material.infinite
    assert grid.material.major_step == (100.0, 100.0)

    preferences.set_preference("viewport.grid.size", 10.0)
    preferences.set_preference("viewport.grid.spacing", 2.0)
    preferences.set_preference("viewport.grid.opacity", 0.25)

    # -- Its corners are half its size either side of the origin
    corners = [
        grid.world.matrix @ [x, y, 0.0, 1.0]
        for x, y in ((0.0, 0.0), (1.0, 1.0))
    ]
    assert np.allclose(corners, [[-5.0, 0.0, -5.0, 1.0], [5.0, 0.0, 5.0, 1.0]])
    assert not grid.material.infinite
    assert grid.material.major_step == (2.0, 2.0)
    assert grid.material.minor_step == (0.5, 0.5)
    assert grid.material.opacity == pytest.approx(0.25)

    preferences.clear_stored_preferences()
    assert grid.material.infinite
    assert grid.material.major_step == (100.0, 100.0)
    assert grid.material.opacity == 0.5


# ----------------------------------------------------------------------------------------------------------------------
def test_the_camera_lag_follows_its_preference(scene, viewport):
    """
    Checks an open viewport and a new one both have the lag of the preference, and
    that what can not be used is ignored.

    Args:
        scene: The scene fixture.
        viewport: The viewport fixture.

    """
    assert viewport.controller.damping == 3.0
    preferences.set_preference("viewport.camera.lag", 0.0)
    assert viewport.controller.damping == 0.0

    preferences.set_preference("viewport.camera.lag", 9)
    assert viewport.controller.damping == 9.0
    other = skinned_alive.viewport.Viewport(scene, canvas=offscreen.RenderCanvas(size=(64, 64)))
    assert other.controller.damping == 9.0
    other.close()

    preferences.set_preference("viewport.camera.lag", -3.0)
    assert viewport.controller.damping == 0.0
    preferences.set_preference("viewport.camera.lag", "slow")
    assert viewport.controller.damping == 3.0


# ----------------------------------------------------------------------------------------------------------------------
def test_the_grid_copes_with_values_it_cannot_draw(viewport):
    """
    Checks numbers out of range are kept to what can be drawn, and that
    something which is not a number is ignored.

    Args:
        viewport: The viewport fixture.

    """
    grid = viewport.ground_grid

    preferences.set_preference("viewport.grid.size", -5.0)
    preferences.set_preference("viewport.grid.spacing", 0.0)
    preferences.set_preference("viewport.grid.opacity", 7.0)
    assert grid.material.infinite
    assert grid.material.major_step[0] > 0.0
    assert grid.material.opacity == 1.0

    preferences.set_preference("viewport.grid.spacing", "wide")
    assert grid.material.major_step == (100.0, 100.0)

    preferences.set_preference("viewport.grid.opacity", 0.0)
    assert not grid.visible

"""
Tests the Move, Rotate and Scale tools: the pivot, what each selection type
does with a delta, the maths of each handle, and a whole drag of the gizmo in
an offscreen viewport, with its undo.
"""
import types

import numpy as np
import pytest

gfx = pytest.importorskip("pygfx")
offscreen = pytest.importorskip("rendercanvas.offscreen")

import skinned_alive
from skinned_alive.extensions.tools.plugins.transform import base
from skinned_alive.extensions.tools.plugins.transform import gizmos
from skinned_alive.extensions.tools.plugins.transform import targets
from skinned_alive.extensions.tools.plugins.transform.rotate import RotateTool, axis_rotation
from skinned_alive.testing import add_to_stack


# ----------------------------------------------------------------------------------------------------------------------
def add_bone(scene, name, position, rotation=(0.0, 0.0, 0.0), parent=None):
    """
    Adds a bone to a scene.

    Args:
        scene: The scene.
        name: The bone's name.
        position: Its position relative to its parent.
        rotation: Its euler rotation in degrees.
        parent: The item to parent it to, or None.

    Returns:
        The bone item.

    """
    bone = scene.add_item("bone")
    bone.set_name(name)
    bone.set_position(position)
    bone.set_euler_rotation(rotation)
    if parent is not None:
        parent.add_child(bone)
    return bone


# ----------------------------------------------------------------------------------------------------------------------
def world_position(item):
    """
    Gives where an item is in the world.

    Args:
        item: An item with a transform.

    Returns:
        The position as an array.

    """
    return np.asarray(item.trait("transform").world_matrix().translation.raw())


# ----------------------------------------------------------------------------------------------------------------------
def translation(offset):
    """
    Builds a 4x4 translation.

    Args:
        offset: The [x, y, z] offset.

    Returns:
        The 4x4 matrix.

    """
    matrix = np.eye(4)
    matrix[:3, 3] = offset
    return matrix


# ----------------------------------------------------------------------------------------------------------------------
def capture_of(app, type_identifier):
    """
    Captures the selection of one type, as the tools do.

    Args:
        app: The App.
        type_identifier: The selection type.

    Returns:
        The targets object and the Capture.

    """
    target = targets.TARGETS_BY_SELECTION_TYPE[type_identifier]()
    return target, target.capture(selection=app.selection())


# ----------------------------------------------------------------------------------------------------------------------
def test_the_three_tools_are_found_and_the_mixin_is_not(app):
    """
    Checks the Move, Rotate and Scale tools are all registered, and the shared
    base mixin, which has no identifier, is not.

    Args:
        app: The App fixture.

    """
    identifiers = {
        tool.identifier
        for tool in app.tools()
    }
    assert {"move", "rotate", "scale"} <= identifiers
    assert "" not in identifiers


# ----------------------------------------------------------------------------------------------------------------------
def test_the_tools_share_their_options(app):
    """
    Checks that the space, pivot position and selection type set on one
    transform tool are seen by the others, and that an unknown selection type
    is refused.

    Args:
        app: The App fixture.

    """
    app.tool("move").space = "local"
    app.tool("move").pivot_position = base.PivotPosition.LAST
    app.tool("move").selection_type = "vertices"

    for identifier in ("rotate", "scale"):
        tool = app.tool(identifier)
        assert tool.space is base.PivotSpace.LOCAL
        assert tool.pivot_position is base.PivotPosition.LAST
        assert tool.selection_type == "vertices"

    with pytest.raises(ValueError):
        app.tool("move").selection_type = "nothing"


# ----------------------------------------------------------------------------------------------------------------------
def test_the_pivot_sits_at_the_center_first_or_last(app):
    """
    Checks the world space pivot sits at the middle of the selection, on the
    first selected bone or on the last, with world axes.

    Args:
        app: The App fixture.

    """
    scene = app.scene()
    first = add_bone(scene=scene, name="first", position=[0.0, 0.0, 0.0])
    second = add_bone(scene=scene, name="second", position=[2.0, 0.0, 0.0])
    third = add_bone(scene=scene, name="third", position=[4.0, 6.0, 0.0])
    app.selection().select("bones", [second, first, third])

    _, capture = capture_of(app=app, type_identifier="objects")
    expected = {
        base.PivotPosition.CENTER: [2.0, 2.0, 0.0],
        base.PivotPosition.FIRST: [2.0, 0.0, 0.0],
        base.PivotPosition.LAST: [4.0, 6.0, 0.0],
    }
    for position, origin in expected.items():
        frame = base.pivot_frame(
            capture=capture,
            space=base.PivotSpace.WORLD,
            position=position,
        )
        assert np.allclose(frame[:3, 3], origin)
        assert np.allclose(frame[:3, :3], np.eye(3))


# ----------------------------------------------------------------------------------------------------------------------
def test_the_pivot_takes_local_or_parent_axes_from_the_reference(app):
    """
    Checks that in local and parent space the pivot takes its axes from the
    reference item, the first or last selected, while Center uses world axes.

    Args:
        app: The App fixture.

    """
    scene = app.scene()
    parent = add_bone(scene=scene, name="parent", position=[0.0, 0.0, 0.0], rotation=[0.0, 0.0, 90.0])
    child = add_bone(
        scene=scene,
        name="child",
        position=[1.0, 0.0, 0.0],
        rotation=[90.0, 0.0, 0.0],
        parent=parent,
    )
    other = add_bone(scene=scene, name="other", position=[5.0, 0.0, 0.0])
    app.selection().select("bones", [child, other])

    _, capture = capture_of(app=app, type_identifier="objects")

    # -- First takes its axes from the child, Center and Last from the other
    child_rotation = base.rotation_of(matrix=child.trait("transform").world_matrix().raw())
    parent_rotation = base.rotation_of(matrix=parent.trait("transform").world_matrix().raw())

    local_first = base.pivot_frame(
        capture=capture,
        space=base.PivotSpace.LOCAL,
        position=base.PivotPosition.FIRST,
    )
    parent_first = base.pivot_frame(
        capture=capture,
        space=base.PivotSpace.PARENT,
        position=base.PivotPosition.FIRST,
    )
    local_center = base.pivot_frame(
        capture=capture,
        space=base.PivotSpace.LOCAL,
        position=base.PivotPosition.CENTER,
    )

    assert np.allclose(local_first[:3, :3], child_rotation)
    assert np.allclose(parent_first[:3, :3], parent_rotation)
    assert np.allclose(local_center[:3, :3], np.eye(3))
    assert np.allclose(local_first[:3, 3], world_position(item=child))


# ----------------------------------------------------------------------------------------------------------------------
def test_a_child_selected_with_its_parent_moves_once(app):
    """
    Checks a child selected along with its parent is moved only by its parent,
    not twice, but still counts towards the pivot.

    Args:
        app: The App fixture.

    """
    scene = app.scene()
    parent = add_bone(scene=scene, name="parent", position=[0.0, 0.0, 0.0])
    child = add_bone(scene=scene, name="child", position=[1.0, 0.0, 0.0], parent=parent)
    app.selection().select("bones", [parent, child])

    target, capture = capture_of(app=app, type_identifier="objects")
    target.apply(capture=capture, world_delta=translation(offset=[0.0, 2.0, 0.0]))

    assert np.allclose(world_position(item=parent), [0.0, 2.0, 0.0])
    assert np.allclose(world_position(item=child), [1.0, 2.0, 0.0])

    # -- And it still counted towards the pivot
    frame = base.pivot_frame(capture=capture, space=base.PivotSpace.WORLD, position=base.PivotPosition.CENTER)
    assert np.allclose(frame[:3, 3], [0.5, 0.0, 0.0])


# ----------------------------------------------------------------------------------------------------------------------
def test_restore_puts_items_back_exactly(app):
    """
    Checks that restoring a capture after a move gives back the exact
    position, rotation and scale the bone had.

    Args:
        app: The App fixture.

    """
    scene = app.scene()
    bone = add_bone(scene=scene, name="bone", position=[1.0, 2.0, 3.0], rotation=[10.0, 200.0, -30.0])
    app.selection().select("bones", [bone])

    before = (bone.get_position(), bone.get_euler_rotation(), bone.get_scale())

    target, capture = capture_of(app=app, type_identifier="objects")
    target.apply(capture=capture, world_delta=translation(offset=[5.0, 0.0, 0.0]))
    target.restore(capture=capture)

    assert (bone.get_position(), bone.get_euler_rotation(), bone.get_scale()) == before


# ----------------------------------------------------------------------------------------------------------------------
def test_set_world_matrix_changes_only_the_active_layer(app):
    """
    Checks set_world_matrix reaches the wanted world matrix on a bone with
    several transform layers by changing only the active layer.

    Args:
        app: The App fixture.

    """
    scene = app.scene()
    parent = add_bone(scene=scene, name="parent", position=[1.0, 0.0, 0.0], rotation=[0.0, 0.0, 45.0])
    bone = add_bone(
        scene=scene,
        name="bone",
        position=[1.0, 1.0, 0.0],
        rotation=[0.0, 30.0, 0.0],
        parent=parent,
    )

    transform = bone.trait("transform")
    transform.add_layer("below")
    transform.add_layer("active")
    transform.add_layer("above")
    transform.set_position([0.0, 0.5, 0.0], layer_name="below")
    transform.set_euler_rotation([0.0, 0.0, 20.0], layer_name="above")
    transform.set_active_layer("active")

    base_before = transform.matrix(layer_name=transform.base_layer)
    wanted = skinned_alive.lib.Matrix4.compose(
        position=[3.0, -2.0, 1.0],
        rotation=skinned_alive.lib.Matrix3.from_euler([15.0, 25.0, 35.0]),
    )
    skinned_alive.library("transforms").set_world_matrix(item=bone, matrix=wanted.raw())

    assert transform.world_matrix().is_close(wanted, tolerance=1e-6)
    assert transform.matrix(layer_name=transform.base_layer) == base_before


# ----------------------------------------------------------------------------------------------------------------------
def test_vertices_move_in_the_world_whatever_the_mesh_transform(app):
    """
    Checks vertex targets capture and move vertices in world space on a moved
    and rotated mesh, leave unselected vertices alone and restore exactly.

    Args:
        app: The App fixture.

    """
    scene = app.scene()
    mesh = scene.add_item("mesh")
    mesh.set_name("mesh")
    mesh.set_faces(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        [
            [0, 1, 2],
        ],
    )
    mesh.set_position([10.0, 0.0, 0.0])
    mesh.set_euler_rotation([0.0, 0.0, 90.0])
    app.selection().select("vertices", {mesh: [1]})

    world_matrix = mesh.trait("transform").world_matrix()
    start = world_matrix.transform_point(mesh.get_vertex_position(1)).raw()

    target, capture = capture_of(app=app, type_identifier="vertices")
    assert np.allclose(capture.positions, [start])

    target.apply(capture=capture, world_delta=translation(offset=[0.0, 0.0, 3.0]))
    moved = world_matrix.transform_point(mesh.get_vertex_position(1)).raw()
    assert np.allclose(moved, start + [0.0, 0.0, 3.0])

    # -- The others are left alone
    assert np.allclose(mesh.get_vertex_position(0), [0.0, 0.0, 0.0])

    target.restore(capture=capture)
    assert np.allclose(mesh.get_vertex_position(1), [1.0, 0.0, 0.0])


# ----------------------------------------------------------------------------------------------------------------------
def test_closest_point_along_an_axis():
    """
    Checks closest_along_axis finds where a ray passes closest to an axis, and
    gives None for a ray running along the axis.

    """
    ray = base.Ray(origin=np.array([3.0, 5.0, 0.0]), direction=np.array([0.0, -1.0, 0.0]))
    assert base.closest_along_axis(ray=ray, axis=np.array([1.0, 0.0, 0.0])) == pytest.approx(3.0)

    # -- A ray along the axis has no single closest point
    along = base.Ray(origin=np.array([0.0, 0.0, 5.0]), direction=np.array([0.0, 0.0, -1.0]))
    assert base.closest_along_axis(ray=along, axis=np.array([0.0, 0.0, 1.0])) is None


# ----------------------------------------------------------------------------------------------------------------------
def test_ray_meets_plane():
    """
    Checks ray_on_plane finds where a ray meets a plane through the origin, and
    gives None when the ray runs parallel to the plane.

    """
    ray = base.Ray(origin=np.array([1.0, 2.0, 5.0]), direction=np.array([0.0, 0.0, -1.0]))
    assert np.allclose(base.ray_on_plane(ray=ray, normal=np.array([0.0, 0.0, 1.0])), [1.0, 2.0, 0.0])
    assert base.ray_on_plane(ray=ray, normal=np.array([1.0, 0.0, 0.0])) is None


# ----------------------------------------------------------------------------------------------------------------------
def make_context(
    handle,
    start_ray,
    ray,
    start_pointer=(0.0, 0.0),
    pointer=(0.0, 0.0),
    snap=False,
    state=None,
):
    """
    Builds a DragContext looking down -z, with the pivot at the screen's origin.

    Args:
        handle: The handle dragged.
        start_ray: The ray when the drag started.
        ray: The ray now.
        start_pointer: The pointer when the drag started.
        pointer: The pointer now.
        snap: Whether ctrl is held.
        state: The drag's state, or None for a new one.

    Returns:
        The DragContext.

    """
    return base.DragContext(
        handle=handle,
        start_ray=start_ray,
        ray=ray,
        start_pointer=np.asarray(start_pointer, dtype=np.float64),
        pointer=np.asarray(pointer, dtype=np.float64),
        pivot_on_screen=np.zeros(2),
        view_direction=np.array([0.0, 0.0, -1.0]),
        snap=snap,
        state={} if state is None else state,
    )


# ----------------------------------------------------------------------------------------------------------------------
def down_at(x, y):
    """
    Builds a ray looking straight down -z at a point.

    Args:
        x: The x position.
        y: The y position.

    Returns:
        The Ray.

    """
    return base.Ray(origin=np.array([x, y, 10.0]), direction=np.array([0.0, 0.0, -1.0]))


# ----------------------------------------------------------------------------------------------------------------------
def test_move_follows_its_handle(app):
    """
    Checks the Move tool's delta along an axis handle and in a plane handle,
    that ctrl snaps it, and that an axis pointing at the camera gives None.

    Args:
        app: The App fixture.

    """
    tool = app.tool("move")

    along_x = tool.drag_delta(
        context=make_context(handle="x", start_ray=down_at(1.0, 0.0), ray=down_at(3.0, 4.0)),
    )
    assert np.allclose(along_x[:3, 3], [2.0, 0.0, 0.0])

    in_plane = tool.drag_delta(
        context=make_context(handle="xy", start_ray=down_at(1.0, 1.0), ray=down_at(3.0, 4.0)),
    )
    assert np.allclose(in_plane[:3, 3], [2.0, 3.0, 0.0])

    snapped = tool.drag_delta(
        context=make_context(handle="x", start_ray=down_at(0.0, 0.0), ray=down_at(0.26, 0.0), snap=True),
    )
    assert np.allclose(snapped[:3, 3], [0.3, 0.0, 0.0])

    # -- An axis pointing at the camera cannot be followed
    toward_camera = tool.drag_delta(
        context=make_context(handle="z", start_ray=down_at(0.0, 0.0), ray=down_at(1.0, 0.0)),
    )
    assert toward_camera is None


# ----------------------------------------------------------------------------------------------------------------------
def test_rotate_adds_up_the_turn_around_the_pivot(app):
    """
    Checks the Rotate tool adds up the pointer's turn around the pivot, past
    half a turn, and that the z ring, facing the camera, turns the other way.

    Args:
        app: The App fixture.

    """
    tool = app.tool("rotate")
    state = {}

    # -- A quarter turn clockwise on the screen, then on past half a turn
    for pointer, degrees in (((0.0, 50.0), 90.0), ((-50.0, 0.0), 180.0), ((0.0, -50.0), 270.0)):
        delta = tool.drag_delta(
            context=make_context(
                handle="view",
                start_ray=down_at(0.0, 0.0),
                ray=down_at(0.0, 0.0),
                start_pointer=(50.0, 0.0),
                pointer=pointer,
                state=state,
            ),
        )
        assert np.allclose(delta[:3, :3], axis_rotation(axis=np.array([0.0, 0.0, -1.0]), degrees=degrees))

    # -- The z ring points toward the camera, so it turns the other way
    delta = tool.drag_delta(
        context=make_context(
            handle="z",
            start_ray=down_at(0.0, 0.0),
            ray=down_at(0.0, 0.0),
            start_pointer=(50.0, 0.0),
            pointer=(0.0, 50.0),
        ),
    )
    assert np.allclose(delta[:3, :3], axis_rotation(axis=np.array([0.0, 0.0, 1.0]), degrees=-90.0))


# ----------------------------------------------------------------------------------------------------------------------
def test_the_ball_follows_a_push(app):
    """
    Checks the ball rolls the way it is pushed, by as much as its nearest part has
    to move to stay under the pointer, that going back undoes it, and that ctrl
    snaps the angle.

    Args:
        app: The App fixture.

    """
    tool = app.tool("rotate")

    def rolled(pointer, snap=False):
        """
        Pushes the ball from the pivot.

        Args:
            pointer: Where to, in pixels.
            snap: Whether ctrl is held.

        Returns:
            Where the point nearest the viewer goes, or None.

        """
        delta = tool.drag_delta(
            context=make_context(
                handle="free",
                start_ray=down_at(0.0, 0.0),
                ray=down_at(0.0, 0.0),
                pointer=pointer,
                snap=snap,
            ),
        )
        return None if delta is None else delta[:3, :3] @ [0.0, 0.0, 1.0]

    quarter = 100.0 * gizmos.BALL_RADIUS * np.pi / 2.0
    assert np.allclose(rolled(pointer=(quarter, 0.0)), [1.0, 0.0, 0.0])

    # -- Down on the screen is -y
    assert np.allclose(rolled(pointer=(0.0, quarter)), [0.0, -1.0, 0.0])
    assert rolled(pointer=(0.0, 0.0)) is None
    assert np.allclose(rolled(pointer=(quarter * 0.98, 0.0), snap=True), [1.0, 0.0, 0.0])


# ----------------------------------------------------------------------------------------------------------------------
def test_axis_rotation_turns_anticlockwise():
    """
    Checks axis_rotation turns anticlockwise about its axis, taking x to y for
    a quarter turn about z.

    """
    quarter_turn = axis_rotation(axis=np.array([0.0, 0.0, 1.0]), degrees=90.0)
    assert np.allclose(quarter_turn @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])


# ----------------------------------------------------------------------------------------------------------------------
def test_scale_compares_against_where_the_drag_started(app):
    """
    Checks the Scale tool's delta along an axis and for the uniform handle is
    measured against where the drag started.

    Args:
        app: The App fixture.

    """
    tool = app.tool("scale")

    along_x = tool.drag_delta(
        context=make_context(handle="x", start_ray=down_at(1.0, 0.0), ray=down_at(3.0, 0.0)),
    )
    assert np.allclose(np.diag(along_x), [3.0, 1.0, 1.0, 1.0])

    # -- A triangle scales its two axes by the same, whichever way it is dragged out
    for end in ((2.0, 2.0), (3.0, 1.0)):
        in_plane = tool.drag_delta(
            context=make_context(handle="xy", start_ray=down_at(1.0, 1.0), ray=down_at(*end)),
        )
        assert np.allclose(np.diag(in_plane), [2.0, 2.0, 1.0, 1.0])

    uniform = tool.drag_delta(
        context=make_context(
            handle="uniform",
            start_ray=down_at(0.0, 0.0),
            ray=down_at(0.0, 0.0),
            start_pointer=(0.0, 0.0),
            pointer=(100.0, 0.0),
        ),
    )
    assert np.allclose(np.diag(uniform), [2.0, 2.0, 2.0, 1.0])


# ----------------------------------------------------------------------------------------------------------------------
def test_scaling_a_rotated_item_along_world_axes_stays_a_transform(app):
    """
    Checks that scaling a rotated bone along a world axis leaves a layer
    matrix with a true rotation, with the shear taken out.

    Args:
        app: The App fixture.

    """
    scene = app.scene()
    bone = add_bone(scene=scene, name="bone", position=[0.0, 0.0, 0.0], rotation=[0.0, 0.0, 45.0])
    app.selection().select("bones", [bone])

    target, capture = capture_of(app=app, type_identifier="objects")
    target.apply(capture=capture, world_delta=np.diag([3.0, 1.0, 1.0, 1.0]))

    # -- The shear is gone, so the layer's matrix is a true rotation and scale
    position, rotation, scale = bone.trait("transform").matrix().decompose()
    assert np.allclose(np.asarray(rotation) @ np.asarray(rotation).T, np.eye(3), atol=1e-9)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def viewport(app):
    """
    Gives a viewport onto the app's scene, drawing offscreen, looking down -z
    at the origin from ten units away.

    Args:
        app: The App.

    Returns:
        The viewport.

    """
    viewport = app.add_viewport(canvas=offscreen.RenderCanvas(size=(200, 200)))
    viewport.camera.local.position = (0.0, 0.0, 10.0)
    viewport.camera.look_at((0.0, 0.0, 0.0))
    return viewport


# ----------------------------------------------------------------------------------------------------------------------
def pointer_event(x, y, button=1, modifiers=()):
    """
    Builds a stand in for a pygfx pointer event.

    Args:
        x: The x position, in logical pixels.
        y: The y position, in logical pixels.
        button: The button.
        modifiers: The modifier keys held.

    Returns:
        The event.

    """
    return types.SimpleNamespace(
        x=x,
        y=y,
        button=button,
        modifiers=modifiers,
    )


# ----------------------------------------------------------------------------------------------------------------------
def x_arrow_on_screen(viewport, pivot):
    """
    Gives where the tip of the move gizmo's x arrow is on the screen.

    Args:
        viewport: The viewport, drawn at least once.
        pivot: The pivot's world position.

    Returns:
        The (x, y) position in logical pixels.

    """
    size = viewport.world_units_per_pixel(position=pivot) * 110.0
    return base.to_screen(viewport=viewport, position=np.asarray(pivot) + [0.9 * size, 0.0, 0.0])


# ----------------------------------------------------------------------------------------------------------------------
def test_what_can_be_grabbed(app, viewport):
    """
    Checks a line is grabbed from a few pixels off, and that dots and lines win over
    the ball of the rotate gizmo, which fills the space between them.

    Args:
        app: The App fixture.
        viewport: An offscreen viewport onto the app's scene.

    """
    bone = add_bone(scene=app.scene(), name="bone", position=[0.0, 0.0, 0.0])
    app.selection().select("bones", [bone])
    skinned_alive.preferences.set_preference(preference_id="tools.transform.gizmo_size", value=80.0)

    def handles(tool, *offsets):
        """
        Asks what is at some places.

        Args:
            tool: The identifier of the tool.
            *offsets: How far from the pivot each is, in pixels.

        Returns:
            The handle at each.

        """
        app.tool(tool).start(viewport=viewport)
        viewport.canvas.draw()
        gizmo = app.tool(tool)._session.gizmo
        return [
            gizmo.handle_at(x=100.0 + x, y=100.0 - y)
            for x, y in offsets
        ]

    # -- The camera looks along z, so the ring round z is the outline of the ball
    ball = 80.0 * gizmos.BALL_RADIUS
    diagonal = ball * 0.7071
    assert handles("rotate", (ball, 0.0), (0.0, ball), (diagonal, diagonal)) == ["x", "y", "z"]
    assert handles("rotate", (30.0, 30.0), (4.0, 30.0), (30.0, 4.0)) == ["free", "x", "y"]
    assert handles("rotate", (diagonal * 1.14, diagonal * 1.14), (90.0, 0.0)) == ["view", None]

    assert handles("move", (70.0, 5.0), (0.0, 0.0), (24.0, 24.0), (50.0, 50.0)) == ["x", "view", "xy", None]
    assert handles("scale", (0.0, 76.0), (3.0, 3.0), (24.0, 24.0), (40.0, 40.0)) == ["y", "uniform", "xy", None]
    assert handles("move", (15.0, 32.0), (32.0, 15.0), (32.0, 32.0)) == ["xy", "xy", None]
    app.tool("scale").stop()


# ----------------------------------------------------------------------------------------------------------------------
def test_the_middle_button_goes_through_the_ball(app, viewport):
    """
    Checks a bone inside the ball of the rotate gizmo can be selected, as the gizmo
    is never picked.

    Args:
        app: The App fixture.
        viewport: An offscreen viewport onto the app's scene.

    """
    bone = add_bone(scene=app.scene(), name="bone", position=[0.0, 0.0, 0.0])
    other = add_bone(scene=app.scene(), name="other", position=[1.0, 1.0, 0.0])
    app.selection().select("bones", [bone])
    app.tool("rotate").start(viewport=viewport)
    viewport.canvas.draw()

    x, y = base.to_screen(viewport=viewport, position=np.array([1.0, 1.0, 0.0]))
    assert app.tool("rotate")._session.gizmo.handle_at(x=x, y=y) == "free"
    send(viewport=viewport, event_type="pointer_down", x=x, y=y, button=3)
    send(viewport=viewport, event_type="pointer_up", x=x, y=y, button=3)
    assert app.selection().items("bones") == [other]
    app.tool("rotate").stop()


# ----------------------------------------------------------------------------------------------------------------------
def test_dragging_the_x_arrow_moves_along_x_as_one_undo_step(app, viewport):
    """
    Checks that dragging the move gizmo's x arrow in a viewport moves the bone
    along x only, records one undo step, and that undo puts it back.

    Args:
        app: The App fixture.
        viewport: An offscreen viewport onto the app's scene.

    """
    bone = add_bone(scene=app.scene(), name="bone", position=[0.0, 0.0, 0.0])
    app.selection().select("bones", [bone])
    skinned_alive.undo_stack().clear()

    tool = app.tool("move")
    tool.start(viewport=viewport)
    viewport.canvas.draw()

    session = tool._session
    assert session.gizmo.root.visible

    x, y = x_arrow_on_screen(viewport=viewport, pivot=[0.0, 0.0, 0.0])
    assert session.gizmo.handle_at(x=x, y=y) == "x"

    session.on_pointer_down(pointer_event(x=x, y=y))
    session.on_pointer_move(pointer_event(x=x + 20.0, y=y + 15.0))
    session.on_pointer_up(pointer_event(x=x + 20.0, y=y + 15.0))

    moved = world_position(item=bone)
    assert moved[0] > 0.1
    assert np.allclose(moved[1:], [0.0, 0.0])
    assert len(skinned_alive.undo_stack().undo_labels) == 1

    skinned_alive.undo()
    assert np.allclose(world_position(item=bone), [0.0, 0.0, 0.0])

    tool.stop()


# ----------------------------------------------------------------------------------------------------------------------
def test_escape_cancels_a_drag_then_stops_the_tool(app, viewport):
    """
    Checks the first escape cancels a drag, putting the bone back and recording
    nothing, and the second stops the tool and disconnects it from the viewport.

    Args:
        app: The App fixture.
        viewport: An offscreen viewport onto the app's scene.

    """
    bone = add_bone(scene=app.scene(), name="bone", position=[0.0, 0.0, 0.0])
    app.selection().select("bones", [bone])
    skinned_alive.undo_stack().clear()

    tool = app.tool("move")
    tool.start(viewport=viewport)
    viewport.canvas.draw()
    session = tool._session

    x, y = x_arrow_on_screen(viewport=viewport, pivot=[0.0, 0.0, 0.0])
    session.on_pointer_down(pointer_event(x=x, y=y))
    session.on_pointer_move(pointer_event(x=x + 30.0, y=y))
    assert world_position(item=bone)[0] > 0.1

    assert session.on_key_down("escape")
    assert np.allclose(world_position(item=bone), [0.0, 0.0, 0.0])
    assert skinned_alive.undo_stack().undo_labels == []
    assert tool.is_running()

    assert session.on_key_down("escape")
    assert not tool.is_running()
    assert session.on_before_draw not in viewport.before_draw._callables


# ----------------------------------------------------------------------------------------------------------------------
def test_starting_another_transform_tool_ends_the_first(app, viewport):
    """
    Checks starting one transform tool stops the one running, so only one is
    ever drawn in the viewport.

    Args:
        app: The App fixture.
        viewport: An offscreen viewport onto the app's scene.

    """
    move = app.tool("move")
    rotate = app.tool("rotate")

    move.start(viewport=viewport)
    rotate.start(viewport=viewport)

    assert not move.is_running()
    assert rotate.is_running()
    assert len(viewport.before_draw._callables) == 1

    rotate.stop()
    assert viewport.before_draw._callables == []


# ----------------------------------------------------------------------------------------------------------------------
def test_a_click_off_the_gizmo_selects(app, viewport):
    """
    Checks a click which misses the gizmo selects what it lands on instead.

    Args:
        app: The App fixture.
        viewport: An offscreen viewport onto the app's scene.

    """
    bone = add_bone(scene=app.scene(), name="bone", position=[2.0, 0.0, 0.0])
    other = add_bone(scene=app.scene(), name="other", position=[-2.0, 0.0, 0.0])
    app.selection().select("bones", [bone])

    tool = app.tool("move")
    tool.start(viewport=viewport)
    viewport.canvas.draw()

    # -- Bones are selected with the middle button
    x, y = base.to_screen(viewport=viewport, position=np.array([-2.0, 0.0, 0.0]))
    send(viewport=viewport, event_type="pointer_down", x=x, y=y, button=3)
    send(viewport=viewport, event_type="pointer_up", x=x, y=y, button=3)

    assert app.selection().items("bones") == [other]
    assert tool.is_running()

    # -- The left button is only for the gizmo when it lands on it
    send(viewport=viewport, event_type="pointer_down", x=5.0, y=5.0)
    assert tool._session.drag is None
    assert viewport._pointer_router.underlying_has_mouse()
    send(viewport=viewport, event_type="pointer_up", x=5.0, y=5.0)
    assert app.selection().items("bones") == [other]
    tool.stop()


# ----------------------------------------------------------------------------------------------------------------------
def send(viewport, event_type, x, y, button=1, modifiers=()):
    """
    Sends a mouse event through the canvas, as the real mouse does.

    Args:
        viewport: The viewport.
        event_type: Such as "pointer_down".
        x: The x position, in logical pixels.
        y: The y position.
        button: The button.
        modifiers: The modifier keys held.

    """
    viewport.canvas.submit_event(
        {
            "event_type": event_type,
            "x": x,
            "y": y,
            "button": 0 if event_type == "pointer_move" else button,
            "buttons": () if event_type == "pointer_up" else (button,),
            "modifiers": modifiers,
            "ntouches": 0,
            "touches": {},
            "time_stamp": 0.0,
        },
    )
    viewport.canvas._events.flush()


# ----------------------------------------------------------------------------------------------------------------------
def test_objects_are_whatever_was_selected_last(app):
    """
    Plain transforms, meshes with no skin and what the Explorer selects are all
    moved, while a mesh with a skin is not, and is said to be left.

    Args:
        app: The App fixture.

    """
    scene = app.scene()
    messages = []
    app.message_sent.connect(messages.append)
    guide = scene.add_item("transform")
    mesh = scene.add_item("mesh")
    mesh.set_faces([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0, 1, 2]])
    app.selection().select_items([guide, mesh])

    target, capture = capture_of(app=app, type_identifier="objects")
    target.apply(capture=capture, world_delta=translation(offset=[1.0, 0.0, 0.0]))
    assert np.allclose(world_position(item=guide), [1.0, 0.0, 0.0])
    assert np.allclose(world_position(item=mesh), [1.0, 0.0, 0.0])

    skin = scene.add_item("skin")
    add_to_stack(mesh=mesh, deformer=skin)
    target, capture = capture_of(app=app, type_identifier="objects")
    assert list(capture.data["start_values"]) == [guide]

    app.add_viewport(canvas=offscreen.RenderCanvas(size=(64, 64)))
    app.tool("move").start()
    assert ["as a skin places it" in message.text for message in messages] == [True]
    app.selection().select_items([guide])
    assert len(messages) == 1
    app.selection().select_items([mesh])
    assert len(messages) == 2
    app.tool("move").stop()


# ----------------------------------------------------------------------------------------------------------------------
def test_an_old_choice_of_what_to_work_on(app):
    """
    Bones and transforms were once apart, and either stored now means objects.

    Args:
        app: The App fixture.

    """
    for stored in ("bones", "transforms"):
        skinned_alive.preferences.set_preference(preference_id="tools.transform.selection_type", value=stored)
        assert app.tool("move").selection_type == "objects"
    assert app.tool("move").selection_types() == ["objects", "vertices"]


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def skinned(app):
    """
    Gives a chain of two bones and a mesh with a vertex at each, moved by an Offset
    layer which nothing is on yet.

    Args:
        app: The App fixture.

    Returns:
        The upper bone, the lower bone, the mesh and the skin.

    """
    scene = app.scene()
    upper = add_bone(scene=scene, name="upper", position=[0.0, 0.0, 0.0])
    lower = add_bone(scene=scene, name="lower", position=[2.0, 0.0, 0.0], parent=upper)
    for bone in (upper, lower):
        bone.trait("transform").add_layer("Offset")

    mesh = scene.add_item("mesh")
    mesh.set_faces([[0, 0, 0], [2, 0, 0], [3, 1, 0]], [[0, 1, 2]])
    skin = scene.add_item("skin")
    add_to_stack(mesh=mesh, deformer=skin)
    for bone in (upper, lower):
        skin.trait("skin").add_bone(bone)
    skin.trait("skin").set_weights([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    return upper, lower, mesh, skin


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("delta", [translation([1.0, 2.0, 0.0]), np.diag([2.0, 1.0, 1.0, 1.0])])
def test_moving_the_bind_pose_does_not_deform(app, skinned, delta):
    """
    Checks a bone moved on the base layer moves the bind pose and not the mesh, and
    that one moved on any other layer deforms it.

    Args:
        app: The App fixture.
        skinned: The bones, the mesh and the skin.
        delta: What to move by.

    """
    upper, lower, mesh, skin = skinned
    before = np.array(mesh.get_deformed_positions())
    binds = skin.trait("skin").bind_matrices()

    # -- The parent carries the lower bone, so both are bound again
    for bone in (upper, lower):
        app.selection().select("bones", [bone])
        bone.trait("transform").set_active_layer("base")
        target, capture = capture_of(app=app, type_identifier="objects")
        target.apply(capture=capture, world_delta=translation([5.0, 5.0, 5.0]))
        target.apply(capture=capture, world_delta=delta)
        assert np.allclose(mesh.get_deformed_positions(), before, atol=1e-5)
        assert skin.trait("skin").bind_matrices() != binds

        # -- Letting go of a drag gives back exactly what there was
        target.restore(capture=capture)
        assert skin.trait("skin").bind_matrices() == binds

    lower.trait("transform").set_active_layer("Offset")
    target, capture = capture_of(app=app, type_identifier="objects")
    target.apply(capture=capture, world_delta=delta)
    assert skin.trait("skin").bind_matrices() == binds
    assert not np.allclose(mesh.get_deformed_positions(), before, atol=1e-3)


# ----------------------------------------------------------------------------------------------------------------------
def test_moving_the_bind_pose_undoes_in_one_step(app, viewport, skinned):
    """
    Checks a whole drag on the base layer, and its undo.

    Args:
        app: The App fixture.
        viewport: An offscreen viewport onto the app's scene.
        skinned: The bones, the mesh and the skin.

    """
    upper, _, mesh, skin = skinned
    upper.trait("transform").set_active_layer("base")
    app.selection().select("bones", [upper])
    before = np.array(mesh.get_deformed_positions())
    binds = skin.trait("skin").bind_matrices()

    tool = app.tool("move")
    tool.start(viewport=viewport)
    viewport.canvas.draw()
    session = tool._session
    x, y = x_arrow_on_screen(viewport=viewport, pivot=[0.0, 0.0, 0.0])
    session.on_pointer_down(pointer_event(x, y))
    for step in (10.0, 30.0):
        session.on_pointer_move(pointer_event(x + step, y))
    session.on_pointer_up(pointer_event(x + 30.0, y))

    assert world_position(upper)[0] > 0.1
    assert np.allclose(mesh.get_deformed_positions(), before, atol=1e-5)

    skinned_alive.undo_stack().undo()
    assert np.allclose(world_position(upper), 0.0)
    assert skin.trait("skin").bind_matrices() == binds
    assert np.allclose(mesh.get_deformed_positions(), before, atol=1e-6)
    tool.stop()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_group_carries_its_mesh_in_the_bind_pose(app, skinned):
    """
    Checks moving what is above both the bones and the mesh takes the mesh along in
    the shape it had.

    Args:
        app: The App fixture.
        skinned: The bones, the mesh and the skin.

    """
    upper, _, mesh, skin = skinned
    group = app.scene().add_item("transform")
    group.add_child(upper)
    group.add_child(mesh)
    before = np.array(mesh.get_deformed_positions())

    app.selection().select_items([group])
    target, capture = capture_of(app=app, type_identifier="objects")
    target.apply(capture=capture, world_delta=translation([0.0, 4.0, 0.0]))
    assert np.allclose(world_position(mesh), [0.0, 4.0, 0.0])
    assert np.allclose(mesh.get_deformed_positions(), before, atol=1e-5)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("identifier", ["match", "aim", "mirror_transforms"])
def test_the_other_tools_move_the_bind_pose_too(app, skinned, identifier):
    """
    Checks Match, Aim and Mirror leave the mesh as it was when they move a bone on the
    base layer, and undo in one step.

    Args:
        app: The App fixture.
        skinned: The bones, the mesh and the skin.
        identifier: The tool.

    """
    _, lower, mesh, skin = skinned
    target = add_bone(scene=app.scene(), name="target", position=[1.0, 5.0, 2.0], rotation=[0.0, 30.0, 0.0])
    lower.trait("transform").set_active_layer("base")
    before = np.array(mesh.get_deformed_positions())
    binds = skin.trait("skin").bind_matrices()
    start = lower.trait("transform").world_matrix()

    tool = app.tool(identifier)
    app.selection().select_items([target])
    if identifier == "match":
        tool.set_target()
    elif identifier == "aim":
        tool.set_target(which="Aim")
    app.selection().select_items([lower])
    run = tool.mirror_self if identifier == "mirror_transforms" else getattr(tool, identifier)
    run()

    assert lower.trait("transform").world_matrix() != start
    assert skin.trait("skin").bind_matrices() != binds
    assert np.allclose(mesh.get_deformed_positions(), before, atol=1e-5)

    skinned_alive.undo_stack().undo()
    assert lower.trait("transform").world_matrix() == start
    assert skin.trait("skin").bind_matrices() == binds

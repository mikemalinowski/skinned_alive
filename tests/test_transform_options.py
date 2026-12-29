"""
The options of the transform tools: keeping children in place, and the spaces, with
their buttons in the tools column.
"""
import types

import numpy as np
import pytest

offscreen = pytest.importorskip("rendercanvas.offscreen")

from Qt import QtWidgets

import skinned_alive
from skinned_alive.extensions.domains.base import domain_factory
from skinned_alive.extensions.tools.plugins.transform import base, targets
from skinned_alive.testing import add_to_stack
from skinned_alive.ui.widgets import library

COMPENSATION = "tools.transform.child_compensation"


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def chain(app):
    """
    Gives four bones, each below the last and turned a little.

    Args:
        app: The App fixture.

    Returns:
        The bones, from the top.

    """
    bones = []
    for index in range(4):
        bone = app.scene().add_item("bone")
        bone.set_name(f"bone_{index}")
        bone.set_position([1.0, 0.0, 0.0])
        bone.set_euler_rotation([10.0, 20.0 * index, 30.0])
        if bones:
            bones[-1].add_child(bone, retain_worldspace_transform=False)
        bones.append(bone)
    return bones


# ----------------------------------------------------------------------------------------------------------------------
def world(item):
    """
    Gives the world matrix of an item.

    Args:
        item: The item.

    Returns:
        A copy of it, as an array.

    """
    return item.trait("transform").world_matrix().raw().copy()


# ----------------------------------------------------------------------------------------------------------------------
def turn_and_move():
    """
    Gives a change which turns and moves.

    Returns:
        The 4x4 matrix.

    """
    delta = np.eye(4)
    delta[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    delta[:3, 3] = [3.0, -2.0, 1.0]
    return delta


# ----------------------------------------------------------------------------------------------------------------------
def captured(app, keep_children=True):
    """
    Captures the selected items, and takes out what can not be moved.

    Args:
        app: The App.
        keep_children: Whether to keep the children in place.

    Returns:
        (the targets, the Capture, what the user is told).

    """
    target = targets.ItemTargets()
    capture = target.capture(selection=app.selection(), keep_children=keep_children)
    return target, capture, target.problems(capture=capture)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("selected", [[0], [1], [0, 1], [0, 2], [0, 3], [0, 1, 2, 3], [3]])
def test_only_what_is_selected_moves(app, chain, selected):
    """
    Everything selected moves once and in full, even below something which stays, and
    everything else stays, or goes with what it is below.

    """
    before = [world(bone) for bone in chain]
    app.selection().select_items([chain[index] for index in selected])
    target, capture, problems = captured(app)
    assert problems == []

    # -- As a drag does, which applies a growing change
    target.apply(capture=capture, world_delta=np.diag([2.0, 2.0, 2.0, 1.0]))
    target.apply(capture=capture, world_delta=turn_and_move())
    for index, bone in enumerate(chain):
        expected = turn_and_move() @ before[index] if index in selected else before[index]
        assert np.allclose(world(bone), expected, atol=1e-6), index

    target.restore(capture=capture)
    for bone, matrix in zip(chain, before):
        assert np.allclose(world(bone), matrix, atol=1e-12)


# ----------------------------------------------------------------------------------------------------------------------
def test_children_are_carried_when_it_is_off(app, chain):
    """
    It is off to begin with, and the children then go along.

    """
    assert app.tool("move").child_compensation is False
    before = [world(bone) for bone in chain]
    app.selection().select_items([chain[1]])
    target, capture = app.tool("move").capture()
    target.apply(capture=capture, world_delta=turn_and_move())
    assert np.allclose(world(chain[0]), before[0])
    for bone, matrix in list(zip(chain, before))[1:]:
        assert np.allclose(world(bone), turn_and_move() @ matrix, atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_an_uneven_scale_keeps_the_position_of_children(app, chain):
    """
    A child can not hold the shear which undoing an uneven scale needs, but it still
    stays where it is.

    """
    before = world(chain[1])
    app.selection().select_items([chain[0]])
    target, capture, _ = captured(app)
    target.apply(capture=capture, world_delta=np.diag([3.0, 1.0, 1.0, 1.0]))
    assert np.allclose(world(chain[1])[:3, 3], before[:3, 3], atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("layer", ["base", "Offset"])
def test_a_skinned_mesh_stays_as_it_is(app, layer):
    """
    With a group moved above its bones and its mesh, on either layer, nothing the user
    can see changes.

    """
    scene = app.scene()
    group, bone, mesh, skin = (scene.add_item(kind) for kind in ("transform", "bone", "mesh", "skin"))
    mesh.set_faces([[0, 0, 0], [2, 0, 0], [3, 1, 0]], [[0, 1, 2]])
    add_to_stack(mesh=mesh, deformer=skin)
    skin.trait("skin").add_bone(bone)
    skin.trait("skin").set_weights([[1.0]] * 3)
    group.add_child(bone)
    group.add_child(mesh)
    for item in (group, bone, mesh):
        transform = item.trait("transform")
        if layer not in transform.layers():
            transform.add_layer(layer)
        transform.set_active_layer(layer)

    before = np.array(mesh.get_deformed_positions())
    matrices = [world(bone), world(mesh)]
    app.selection().select_items([group])
    target, capture, problems = captured(app)
    assert problems == []
    target.apply(capture=capture, world_delta=turn_and_move())
    assert np.allclose(world(group), turn_and_move(), atol=1e-6)
    assert np.allclose([world(bone), world(mesh)], matrices, atol=1e-6)
    assert np.allclose(mesh.get_deformed_positions(), before, atol=1e-5)


# ----------------------------------------------------------------------------------------------------------------------
def test_a_child_which_can_not_be_kept(app, chain):
    """
    The user is told of a child on a muted layer, and the parent still moves. Nothing
    is said about the children of what does not move.

    """
    transform = chain[1].trait("transform")
    if "Offset" not in transform.layers():
        transform.add_layer("Offset")
    transform.set_active_layer("Offset")
    transform.set_layer_alpha("Offset", 0.0)
    app.selection().select_items([chain[0]])
    target, capture, problems = captured(app)
    assert len(problems) == 1 and "bone_1 can not be kept in place" in problems[0]
    before = world(chain[0])
    target.apply(capture=capture, world_delta=turn_and_move())
    assert np.allclose(world(chain[0]), turn_and_move() @ before, atol=1e-6)

    app.selection().select_items([chain[1]])
    target, capture, problems = captured(app)
    assert len(problems) == 1 and "muted" in problems[0]
    assert not capture.data["kept_values"]


# ----------------------------------------------------------------------------------------------------------------------
def drag(viewport, tool, steps=(10.0, 30.0)):
    """
    Drags the x arrow of the move gizmo, at the origin.

    Args:
        viewport: The viewport.
        tool: The move tool, which is running.
        steps: How far across the pointer is at each move.

    """
    viewport.canvas.draw()
    size = viewport.world_units_per_pixel(position=[0.0, 0.0, 0.0]) * 110.0
    x, y = base.to_screen(viewport=viewport, position=np.array([0.9 * size, 0.0, 0.0]))

    def event(offset):
        """
        Makes a pointer event.

        """
        return types.SimpleNamespace(x=x + offset, y=y, button=1, buttons=(1,), modifiers=())

    tool._session.on_pointer_down(event(0.0))
    for step in steps:
        tool._session.on_pointer_move(event(step))
    tool._session.on_pointer_up(event(steps[-1]))


# ----------------------------------------------------------------------------------------------------------------------
def test_a_drag_keeps_the_children_and_undoes_in_one_step(app):
    """
    The parent moves without its child, and one undo gives both back exactly.

    """
    viewport = app.add_viewport(canvas=offscreen.RenderCanvas(size=(200, 200)))
    viewport.camera.local.position = (0.0, 0.0, 10.0)
    viewport.camera.look_at((0.0, 0.0, 0.0))
    parent, child = app.scene().add_item("bone"), app.scene().add_item("bone")
    parent.add_child(child)
    child.set_position([0.0, 1.0, 0.0])
    values = np.array(child.trait("transform").get_position().raw())
    app.selection().select_items([parent])
    tool = app.tool("move")
    tool.child_compensation = True
    tool.start(viewport=viewport)
    drag(viewport=viewport, tool=tool)

    assert world(parent)[0, 3] > 0.1
    assert np.allclose(world(child)[:3, 3], [0.0, 1.0, 0.0], atol=1e-6)
    skinned_alive.undo_stack().undo()
    assert np.allclose(world(parent), np.eye(4))
    assert np.allclose(child.trait("transform").get_position().raw(), values, atol=0)
    tool.stop()


# ----------------------------------------------------------------------------------------------------------------------
def test_the_gizmo_follows_the_space_of_another_tool(app, chain):
    """
    The options are shared, so changing one through any tool draws the running one
    again, until it stops.

    """
    viewport = app.add_viewport(canvas=offscreen.RenderCanvas(size=(200, 200)))
    app.selection().select_items([chain[2]])
    app.tool("rotate").start(viewport=viewport)
    asked = []
    viewport.request_draw = lambda *args: asked.append(True)

    expected = {
        "world": np.eye(3),
        "local": base.rotation_of(world(chain[2])),
        "parent": base.rotation_of(world(chain[1])),
    }
    for space in ("local", "parent", "world"):
        asked.clear()
        app.tool("move").space = space
        assert asked
        assert np.allclose(app.tool("rotate").pivot_frame()[:3, :3], expected[space], atol=1e-6)

    app.tool("rotate").stop()
    asked.clear()
    app.tool("move").space = "local"
    assert not asked


# ----------------------------------------------------------------------------------------------------------------------
def test_the_two_borders(app):
    """
    One tool gives the buttons of all three, with the options in a border below, all
    two wide and as wide as the numbers above. One space is always down, and the
    buttons follow the preferences and let go of them.

    """
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    # -- Widgets which other tests are done with would let go while this one counts
    application.sendPostedEvents(None, 52)
    application.processEvents()
    listening = len(skinned_alive.preferences.Preferences.changed._callables)
    domain = domain_factory().request("transformation")
    assert app.tool("rotate").ui(domain=domain) is None
    assert app.tool("scale").ui(domain=domain) is None
    widget = app.tool("move").ui(domain=domain)
    widget.show()
    application.processEvents()

    containers = {
        container.label(): container
        for container in widget.findChildren(library.BorderedContainer)
    }
    assert sorted(containers) == ["Move", "Options", "Rotate", "Scale", "Tools"]
    assert len({container.width() for container in containers.values()}) == 1
    tools, options = containers["Tools"], containers["Options"]
    assert (tools.depth(), tools.labels()) == (2, ["move", "rotate", "scale"])
    assert (options.depth(), options.labels()) == (2, [
        "world",
        "local",
        "parent",
        "layer",
        "center",
        "individual",
        "child_compensation",
    ])

    def down():
        """
        Gives the options which are down.

        """
        return [label for label in options.labels() if options.widget_by_label(label).isChecked()]

    assert down() == ["layer", "individual"]
    options.widget_by_label("world").click()
    options.widget_by_label("center").click()
    assert down() == ["world", "center"]
    options.widget_by_label("individual").click()
    assert app.tool("scale").pivot_position is base.PivotPosition.INDIVIDUAL
    assert down() == ["world", "individual"]

    # -- The two which are only in the right-click options
    app.tool("move").pivot_position = "last"
    options.widget_by_label("child_compensation").click()
    assert app.tool("scale").child_compensation
    options.widget_by_label("local").click()
    assert down() == ["local", "child_compensation"]
    options.widget_by_label("local").click()
    assert down() == ["local", "child_compensation"]
    skinned_alive.preferences.set_preference(preference_id="tools.transform.space", value="parent")
    skinned_alive.preferences.set_preference(preference_id=COMPENSATION, value=False)
    assert down() == ["parent"]

    # -- Outside of a domain any of them gives the widget
    other = app.tool("scale").ui()
    assert other is not None
    for made in (widget, other):
        made.close()
        made.deleteLater()
    application.sendPostedEvents(None, 52)
    application.processEvents()
    assert len(skinned_alive.preferences.Preferences.changed._callables) == listening


# ----------------------------------------------------------------------------------------------------------------------
def turn_z(degrees=90.0):
    """
    Gives a turn around z, at the origin.

    Args:
        degrees: How far.

    Returns:
        The 4x4 matrix.

    """
    turn = np.eye(4)
    turn[:3, :3] = skinned_alive.lib.Matrix3.from_euler([0.0, 0.0, degrees]).raw()
    return turn


# ----------------------------------------------------------------------------------------------------------------------
def turn_selected(tool, degrees=90.0):
    """
    Turns what is selected around z of the gizmo, as a drag of its ring does.

    Args:
        tool: The Rotate tool.
        degrees: How far.

    """
    edit = tool.begin_edit()
    frame = tool.pivot_frame(capture=edit.capture)
    for amount in (degrees / 3.0, degrees):
        edit.preview(world_delta=frame @ turn_z(amount) @ np.linalg.inv(frame))
    edit.commit(label="Rotate")


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("space", ["world", "local", "parent", "layer"])
def test_each_object_turns_around_itself(app, space):
    """
    With a pivot each they turn in place, along their own axes, as one undo step. With
    one in the middle they go around it.

    """
    bones = [app.scene().add_item("bone") for _ in range(3)]
    for index, bone in enumerate(bones):
        bone.set_position([4.0 * index, float(index), 0.0])
        bone.set_euler_rotation([25.0 * index, 0.0, 10.0])
    before = [world(bone) for bone in bones]
    app.selection().select_items(bones)
    tool = app.tool("rotate")
    tool.space = space
    tool.pivot_position = "center"
    turn_selected(tool)
    assert not np.allclose(world(bones[0])[:3, 3], before[0][:3, 3])
    skinned_alive.undo()

    tool.pivot_position = "individual"
    assert np.allclose(tool.pivot_frame()[:3, 3], before[2][:3, 3])
    turn_selected(tool)
    for bone, start in zip(bones, before):
        turn = turn_z()[:3, :3]
        expected = start[:3, :3] @ turn if space == "local" else turn @ start[:3, :3]
        assert np.allclose(world(bone)[:3, 3], start[:3, 3], atol=1e-6)
        assert np.allclose(world(bone)[:3, :3], expected, atol=1e-6)
    skinned_alive.undo()
    for bone, start in zip(bones, before):
        assert np.allclose(world(bone), start, atol=1e-12)


# ----------------------------------------------------------------------------------------------------------------------
def test_a_chain_curls(app, chain):
    """
    Each bone turns on top of what the one above does, and what is kept in place is not
    turned. A move is still made once.

    """
    app.selection().select_items(chain[:3])
    tool = app.tool("rotate")
    tool.pivot_position, tool.space = "individual", "local"
    before = [world(bone) for bone in chain]
    locals_before = [bone.trait("transform").matrix().raw().copy() for bone in chain]

    # -- The gizmo is on the only one which is not below another
    assert np.allclose(tool.pivot_frame()[:3, 3], before[0][:3, 3])
    turn_selected(tool, degrees=30.0)
    for bone, start in zip(chain[:3], locals_before):
        assert np.allclose(bone.trait("transform").matrix().raw(), start @ turn_z(30.0), atol=1e-6)
    assert np.allclose(chain[3].trait("transform").matrix().raw(), locals_before[3], atol=1e-6)
    skinned_alive.undo()

    tool.child_compensation = True
    turn_selected(tool, degrees=30.0)
    assert not np.allclose(world(chain[2]), before[2])
    assert np.allclose(world(chain[3]), before[3], atol=1e-6)
    skinned_alive.undo()

    offset = np.eye(4)
    offset[:3, 3] = [1.0, 2.0, 3.0]
    edit = app.tool("move").begin_edit()
    edit.preview(world_delta=offset)
    edit.cancel()
    edit.preview(world_delta=offset)
    edit.commit(label="Move")
    for bone, start in zip(chain[:3], before):
        assert np.allclose(world(bone), offset @ start, atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("space", ["world", "local", "parent", "layer"])
def test_a_typed_scale_and_rotation_are_around_each_object(app, space):
    """
    The numbers are those of the object with the gizmo, which gets what is typed, and
    nothing leaves its place.

    """
    from skinned_alive.extensions.tools.plugins.transform import boxes, values

    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    bones = [app.scene().add_item("bone") for _ in range(2)]
    for index, bone in enumerate(bones):
        bone.set_position([5.0 * index, 1.0, 0.0])
        bone.set_euler_rotation([0.0, 0.0, 40.0 * index])
    app.selection().select_items(bones)
    tool = app.tool("rotate")
    tool.pivot_position, tool.space = "individual", space
    widget = next(
        child
        for child in tool_widgets(app)
        if hasattr(child, "_on_typed")
    )
    widget._on_typed(kind=values.SCALE, axis=0, number=2.0)
    widget._on_typed(kind=values.ROTATE, axis=2, number=70.0)
    for index, bone in enumerate(bones):
        assert np.allclose(world(bone)[:3, 3], [5.0 * index, 1.0, 0.0], atol=1e-6)
        assert np.allclose(np.linalg.norm(world(bone)[:3, :3], axis=0), [2.0, 1.0, 1.0], atol=1e-6)
    angles = [bone.trait("transform").get_euler_rotation().raw()[2] for bone in bones]
    assert np.allclose(angles, [70.0, 110.0] if space == "local" else [30.0, 70.0], atol=1e-5)


# ----------------------------------------------------------------------------------------------------------------------
def tool_widgets(app):
    """
    Gives the widgets of the transform tools.

    Args:
        app: The App.

    Returns:
        Every widget in them.

    """
    widget = app.tool("move").ui()
    app.kept_widget = widget
    return widget.findChildren(QtWidgets.QWidget)


# ----------------------------------------------------------------------------------------------------------------------
def test_vertices_turn_around_their_middle(app):
    """
    A vertex has no transform, so one pivot each would do nothing.

    """
    mesh = app.scene().add_item("mesh")
    mesh.set_faces([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], [[0, 1, 2]])
    app.selection().select("vertices", {mesh: [0, 1]})
    tool = app.tool("rotate")
    tool.selection_type, tool.pivot_position = "vertices", "individual"
    assert np.allclose(tool.pivot_frame()[:3, 3], [1.0, 0.0, 0.0])
    turn_selected(tool)
    assert np.allclose(mesh.get_vertex_positions()[:2], [[1.0, -1.0, 0.0], [1.0, 1.0, 0.0]], atol=1e-6)

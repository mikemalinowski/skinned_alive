"""
Finding the two sides of something thick, matching their weights, and the mid surface
between them.
"""
import types

import numpy as np
import pytest
from Qt import QtWidgets

pytest.importorskip("pygfx")
offscreen = pytest.importorskip("rendercanvas.offscreen")

import skinned_alive
from skinned_alive import preferences
from skinned_alive.testing import check_undo
from skinned_alive.ui.rich_tool_tips import PAGE

KINDS = skinned_alive.MessageKind
OUTER_RADIUS, INNER_RADIUS, HEIGHT = 1.1, 1.0, 3.0


# ----------------------------------------------------------------------------------------------------------------------
def ring(radius, height, segments):
    """
    Gives the points of a circle round the y axis.

    Args:
        radius: Its radius.
        height: How high it is.
        segments: How many points there are.

    Returns:
        The points.

    """
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    return np.column_stack([radius * np.cos(angles), np.full(segments, height), radius * np.sin(angles)])


# ----------------------------------------------------------------------------------------------------------------------
def sleeve(profile, segments=16, is_closed=True):
    """
    Turns a profile round the y axis, such as up the outside, over the rim and down the
    inside.

    Args:
        profile: The radius and height of each ring, up the outside first.
        segments: How many vertices there are round each ring.
        is_closed: Whether the last ring joins the first.

    Returns:
        The positions and the faces.

    """
    positions = np.vstack(
        [
            ring(radius=radius, height=height, segments=segments)
            for radius, height in profile
        ],
    )
    count = len(profile)
    faces = [
        [
            first * segments + index,
            (first + 1) % count * segments + index,
            (first + 1) % count * segments + (index + 1) % segments,
            first * segments + (index + 1) % segments,
        ]
        for first in range(count if is_closed else count - 1)
        for index in range(segments)
    ]
    return positions, faces


# ----------------------------------------------------------------------------------------------------------------------
def profile_of(rim=(), rows=6):
    """
    Gives the profile of a sleeve.

    Args:
        rim: The radius, and how far past the end, of extra rings in the rim.
        rows: How many rings there are on each side.

    Returns:
        The rings.

    """
    heights = np.linspace(0.0, HEIGHT, rows)
    return [
        *((OUTER_RADIUS, height) for height in heights),
        *((radius, HEIGHT + past) for radius, past in rim),
        *((INNER_RADIUS, height) for height in heights[::-1]),
        *((radius, -past) for radius, past in reversed(rim)),
    ]


# ----------------------------------------------------------------------------------------------------------------------
def add_mesh(app, positions, faces, name="sleeve"):
    """
    Adds a mesh.

    Args:
        app: The app.
        positions: The positions.
        faces: The faces.
        name: Its name.

    Returns:
        The mesh item.

    """
    mesh = app.scene().add_item("mesh")
    mesh.set_name(name)
    mesh.set_faces(positions, faces)
    return mesh


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def rig(app):
    """
    Gives a selected sleeve of 6 rings of 16 vertices on each side, with two bones. The
    outside is on the first bone and the inside on the second.

    Args:
        app: The app.

    Returns:
        The app, mesh, skin, bones and messages.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    messages = []
    app.message_sent.connect(messages.append)
    with skinned_alive.undo_suspended():
        mesh = add_mesh(app, *sleeve(profile=profile_of()))
        skin = skinned_alive.library("skinning").add_skin(mesh=mesh)
        bones = []
        for index in range(2):
            bone = app.scene().add_item("bone")
            bone.set_name(f"bone{index}")
            bone.set_position([0.0, 1.5 * index, 0.0])
            bones.append(bone)
            skin.add_bone(bone)
        skin.set_weights([[1.0, 0.0]] * 96 + [[0.0, 1.0]] * 96)
        app.selection().select("vertices", {mesh: np.arange(192)})
    skinned_alive.undo_stack().clear()
    return types.SimpleNamespace(app=app, mesh=mesh, skin=skin, bones=bones, messages=messages)


# ----------------------------------------------------------------------------------------------------------------------
def opposite_of(vertex):
    """
    Gives the vertex of the sleeve of the rig which is opposite another.

    Args:
        vertex: The vertex ids.

    Returns:
        The vertex ids.

    """
    return (11 - vertex // 16) * 16 + vertex % 16


# -- Finding the sides
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "rim, on_neither",
    [
        ((), 0),
        # -- Flat with three rows, then two whose tip is on both sides: a bevel which comes
        # -- to an edge, and a rounded one
        (((1.08, 0.0), (1.02, 0.0)), 64),
        (((1.05, 0.05),), 0),
        (((1.085, 0.035), (1.05, 0.05), (1.015, 0.035)), 0),
    ],
)
def test_the_rim_does_not_matter(app, rim, on_neither):
    """
    Whatever joins them, both sides are found and what is opposite is right.

    Args:
        app: The app.
        rim: The extra rings of the rim.
        on_neither: How many vertices are on neither side.

    """
    positions, faces = sleeve(profile=profile_of(rim=rim))
    mesh = add_mesh(app, positions, faces)
    sides = skinned_alive.library("thickness").sides(mesh=mesh, vertices=np.arange(len(positions)))
    assert set(range(96)) <= set(sides.outer.vertices.tolist())
    inner_start = 96 + 16 * len(rim)
    assert set(range(inner_start, inner_start + 96)) <= set(sides.inner.vertices.tolist())
    assert len(sides.others) == on_neither
    assert sides.outer.has_opposite.all() and sides.inner.has_opposite.all()

    # -- Away from the rim it is exactly half way, on the way straight through
    middles = sides.outer.middles[np.searchsorted(sides.outer.vertices, np.arange(16, 80))]
    np.testing.assert_allclose(middles, positions[16:80] * [21 / 22, 1.0, 21 / 22], atol=1e-6)
    assert len(sides.following(lead=sides.outer).vertices) == len(positions) - len(sides.outer.vertices)


# ----------------------------------------------------------------------------------------------------------------------
def test_sides_with_other_polygons(app):
    """
    The lining can be coarser and not joined to the outside at all.

    """
    outside, outer_faces = sleeve(
        profile=[(OUTER_RADIUS, height) for height in np.linspace(0.0, HEIGHT, 10)],
        segments=32,
        is_closed=False,
    )
    lining, inner_faces = sleeve(
        profile=[(INNER_RADIUS, height) for height in np.linspace(HEIGHT, 0.0, 5)],
        segments=20,
        is_closed=False,
    )
    faces = outer_faces + [
        [vertex + len(outside) for vertex in face]
        for face in inner_faces
    ]
    mesh = add_mesh(app, np.vstack([outside, lining]), faces)
    sides = skinned_alive.library("thickness").sides(mesh=mesh, vertices=np.arange(420))
    assert sides.outer.vertices.tolist() == list(range(320))
    assert sides.inner.vertices.tolist() == list(range(320, 420))
    assert sides.outer.has_opposite.all() and sides.inner.has_opposite.all()
    np.testing.assert_allclose(np.linalg.norm(sides.outer.middles[:, [0, 2]], axis=1), 1.05, atol=0.015)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("gap", [0.2, 0.05])
def test_a_fold_is_not_the_other_side(app, gap):
    """
    A thick sheet is folded over itself, with less between the layers than the sheet is
    thick. Each vertex still goes with the one straight through from it.

    Args:
        app: The app.
        gap: How far apart the layers are.

    """
    thickness, across = 0.1, 6
    radius = (gap + thickness) / 2
    angles = np.linspace(0.0, np.pi, 9)
    path = np.vstack(
        [
            [[x, 0.0, 0.0, 1.0] for x in np.linspace(0.0, 1.8, 11)],
            np.column_stack(
                [2.0 + radius * np.sin(angles), radius - radius * np.cos(angles), -np.sin(angles), np.cos(angles)],
            ),
            [[x, 2 * radius, 0.0, -1.0] for x in np.linspace(1.8, 0.0, 11)],
        ],
    )
    layers = [
        np.repeat(path[:, :2] + path[:, 2:] * side * thickness / 2, across, axis=0)
        for side in (1.0, -1.0)
    ]
    flat = np.vstack(layers)
    count = len(path) * across
    positions = np.column_stack([flat, np.tile(np.arange(across) * 0.3, len(flat) // across)])
    faces = []
    for start, step in ((0, -1), (count, 1)):
        for along in range(len(path) - 1):
            for side in range(across - 1):
                corner = start + along * across + side
                faces.append([corner, corner + across, corner + across + 1, corner + 1][::step])
    mesh = add_mesh(app, positions, faces)
    sides = skinned_alive.library("thickness").sides(mesh=mesh, vertices=np.arange(len(positions)))
    for side in (sides.outer, sides.inner):
        nearest = side.opposite.vertices[np.arange(count), side.opposite.factors.argmax(axis=1)]
        assert side.has_opposite.all()
        assert (nearest % count).tolist() == (side.vertices % count).tolist()


# ----------------------------------------------------------------------------------------------------------------------
def test_where_the_mesh_is_makes_no_difference(rig):
    """
    It can be moved, turned inside out by its scale, and posed.

    """
    transform = rig.mesh.trait("transform")
    transform.set_matrix(
        matrix=[[-2.0, 0.0, 0.0, 5.0], [0.0, 2.0, 0.0, 1.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        layer_name=transform.base_layer,
    )
    rig.bones[0].set_position([3.0, 0.0, 0.0])
    sides = skinned_alive.library("thickness").sides(mesh=rig.mesh, vertices=np.arange(192))
    assert sides.outer.vertices.tolist() == list(range(96))
    np.testing.assert_allclose(np.linalg.norm(sides.outer.middles[:, [0, 2]] - [5.0, 0.0], axis=1), 2.1, atol=1e-6)


# -- Match Sides
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "direction, expected",
    [("average", [0.5, 0.5]), ("outer_to_inner", [1.0, 0.0]), ("inner_to_outer", [0.0, 1.0])],
)
def test_matching_the_sides(rig, direction, expected):
    """
    Both sides end up the same, in one undo step.

    Args:
        rig: The rig.
        direction: The direction.
        expected: The weights of every vertex.

    """
    preferences.set_preference(preference_id="internal.match_sides.direction", value=direction)
    assert check_undo(rig.app.tool("match_sides").match, rig.mesh) == 1
    np.testing.assert_allclose(rig.skin.weights_array(), [expected] * 192, atol=1e-6)
    assert [message.kind for message in rig.messages] == [KINDS.SUCCESS]


# ----------------------------------------------------------------------------------------------------------------------
def test_what_is_opposite_is_what_matches(rig):
    """
    Weights which are different everywhere are averaged with those straight through.

    """
    amounts = np.random.default_rng(1).random(192)
    rig.skin.set_weights(np.column_stack([amounts, 1.0 - amounts]))
    rig.app.tool("match_sides").match()
    wanted = (amounts + amounts[opposite_of(np.arange(192))]) / 2
    np.testing.assert_allclose(rig.skin.weights_array()[:, 0], wanted, atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_matching_leaves_the_rest_alone(rig):
    """
    Only what is selected changes, and locked vertices do not.

    """
    rig.app.selection().select("vertices", {rig.mesh: [*range(48), *range(144, 192)]})
    rig.skin.set_vertices_locked(np.array([0]), True)
    rig.app.tool("match_sides").match()
    weights = rig.skin.weights_array()[:, 0]
    np.testing.assert_allclose(weights[48:96], 1.0)
    np.testing.assert_allclose(weights[96:144], 0.0)
    assert weights[0] == 1.0 and weights[1] == pytest.approx(0.5)
    assert rig.messages[-1].kind == KINDS.PARTIAL


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("tool, name", [("match_sides", "match"), ("mid_surface", "create")])
def test_what_is_refused(rig, tool, name):
    """
    Nothing happens with nothing selected, only one side, or a depth which is too short.

    Args:
        rig: The rig.
        tool: The tool.
        name: What it does.

    """
    act = getattr(rig.app.tool(tool), name)
    before = rig.skin.weights_array().copy()
    count = len(rig.app.scene().all_items())
    rig.app.selection().select("vertices", {rig.mesh: range(96)})
    act()
    rig.app.selection().clear(type_identifier="vertices")
    act()
    rig.app.selection().select("vertices", {rig.mesh: range(192)})
    preferences.set_preference(preference_id="internal.thickness.depth", value=0.5)
    act()
    assert [message.kind for message in rig.messages] == [KINDS.REFUSAL] * 3
    assert len(rig.app.scene().all_items()) == count
    np.testing.assert_array_equal(rig.skin.weights_array(), before)


# -- The mid surface
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("topology, start", [("outer", 0), ("inner", 96)])
def test_creating_a_mid_surface(rig, topology, start):
    """
    It has the polygons of one side, half way through, and the average weights. The mesh it
    was made from is hidden, and it is all one undo step.

    Args:
        rig: The rig.
        topology: The side whose polygons it has.
        start: The first vertex of that side.

    """
    preferences.set_preference(preference_id="internal.mid_surface.topology", value=topology)
    surface, = rig.app.tool("mid_surface").create()
    assert surface.name() == "sleeve_mid"
    mesh = surface.trait("mesh")
    assert (mesh.vertex_count(), mesh.face_count()) == (96, 80)
    positions = np.array(rig.mesh.get_vertex_positions())
    middles = (positions + positions[opposite_of(np.arange(192))]) / 2
    np.testing.assert_allclose(mesh.get_vertex_positions(), middles[start:start + 96], atol=1e-6)

    skin, = skinned_alive.library("skinning").skins_on_mesh(mesh=surface)
    assert skin.bones() == rig.bones
    np.testing.assert_allclose(skin.weights_array(), 0.5, atol=1e-6)
    assert not rig.mesh.visibility() and surface.visibility()
    assert rig.app.selection().get("vertices") == {}
    assert len(skinned_alive.undo_stack().undo_labels) == 1

    skinned_alive.undo()
    assert rig.mesh.visibility()
    assert not list(rig.app.scene().items_with_traits(["mid_surface"]))


# ----------------------------------------------------------------------------------------------------------------------
def test_a_mid_surface_moves_with_the_mesh(rig):
    """
    It is bound as the mesh is, even where the bones have since been moved at rest.

    """
    rig.bones[0].trait("transform").set_matrix(
        matrix=np.eye(4) + np.eye(4, k=3) * 4.0,
        layer_name=rig.bones[0].trait("transform").base_layer,
    )
    rig.app.tool("match_sides").match()
    surface, = rig.app.tool("mid_surface").create()
    posed = np.array(rig.mesh.trait("mesh").get_deformed_positions())
    wanted = (posed + posed[opposite_of(np.arange(192))])[:96] / 2
    np.testing.assert_allclose(surface.trait("mesh").get_deformed_positions(), wanted, atol=1e-5)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("is_saved", [False, True])
def test_copying_back(rig, tmp_path, is_saved):
    """
    Both sides take exactly the weights painted between them, also after the scene was
    saved and opened again. Nothing has to be selected.

    Args:
        rig: The rig.
        tmp_path: A folder to save in.
        is_saved: Whether to save it and open it again.

    """
    app = rig.app
    surface, = app.tool("mid_surface").create()
    skinning = skinned_alive.library("skinning")
    amounts = np.random.default_rng(2).random(96)
    skinning.skins_on_mesh(mesh=surface)[0].set_weights(np.column_stack([amounts, 1.0 - amounts]))
    app.selection().clear()
    if is_saved:
        path = str(tmp_path / "scene.sa")
        assert app.save(path)
        assert app.open(path)
    mesh = next(
        item
        for item in app.scene().items_with_traits(["mesh"])
        if item.name() == "sleeve"
    )
    skinned_alive.undo_stack().clear()
    assert check_undo(app.tool("mid_surface").copy_back, mesh) == 1
    weights = skinning.skins_on_mesh(mesh=mesh)[0].weights_array()[:, 0]
    np.testing.assert_allclose(weights[:96], amounts, atol=1e-6)
    np.testing.assert_allclose(weights[96:], amounts[opposite_of(np.arange(96, 192))], atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_copying_back_includes_the_rim(app):
    """
    The vertices within the rim take what is at the edge beside them.

    """
    positions, faces = sleeve(profile=profile_of(rim=((1.08, 0.0), (1.02, 0.0))))
    mesh = add_mesh(app, positions, faces)
    skin = skinned_alive.library("skinning").add_skin(mesh=mesh)
    bones = [app.scene().add_item("bone") for _ in range(2)]
    for bone in bones:
        skin.add_bone(bone)
    skin.set_weights([[1.0, 0.0]] * len(positions))
    app.selection().select("vertices", {mesh: np.arange(len(positions))})
    surface, = app.tool("mid_surface").create()
    amounts = np.array(surface.get_vertex_positions())[:, 1] / HEIGHT
    skinned_alive.library("skinning").skins_on_mesh(mesh=surface)[0].set_weights(
        np.column_stack([amounts, 1.0 - amounts]),
    )
    app.tool("mid_surface").copy_back()
    np.testing.assert_allclose(skin.weights_array()[:, 0], positions[:, 1] / HEIGHT, atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_what_can_not_be_copied_back(rig):
    """
    It says so without a mid surface, when it is not clear which, and when the vertices are
    not the ones it remembers.

    """
    tool = rig.app.tool("mid_surface")
    tool.copy_back()
    first, = tool.create()
    rig.app.selection().select("vertices", {rig.mesh: np.arange(192)})
    second, = tool.create()
    assert second.name() == "sleeve_mid2"
    rig.app.selection().clear()
    rig.messages.clear()
    tool.copy_back()
    assert rig.messages[-1].kind == KINDS.REFUSAL

    rig.app.selection().select_items(items=[second])
    tool.copy_back()
    assert rig.messages[-1].kind == KINDS.SUCCESS
    rig.mesh.add_vertex([0.0, 0.0, 0.0])
    tool.copy_back()
    assert rig.messages[-1].kind == KINDS.REFUSAL
    rig.mesh.delete()
    tool.copy_back()
    assert rig.messages[-1].kind == KINDS.REFUSAL


# ----------------------------------------------------------------------------------------------------------------------
def test_swapping(rig):
    """
    One of the two is shown at a time.

    """
    tool = rig.app.tool("mid_surface")
    surface, = tool.create()
    for is_mid_shown in (False, True):
        tool.swap()
        assert surface.visibility() is is_mid_shown
        assert rig.mesh.visibility() is not is_mid_shown


# ----------------------------------------------------------------------------------------------------------------------
def test_a_mesh_with_no_skin(rig):
    """
    A mid surface can be made of one, and has no skin either.

    """
    mesh = add_mesh(rig.app, *sleeve(profile=profile_of()), name="plain")
    rig.app.selection().select("vertices", {mesh: np.arange(192)})
    surface, = rig.app.tool("mid_surface").create()
    assert surface.name() == "plain_mid"
    assert not skinned_alive.library("skinning").skins_on_mesh(mesh=surface)
    rig.app.tool("mid_surface").copy_back()
    assert rig.messages[-1].kind == KINDS.REFUSAL


# -- Showing the depth
# ----------------------------------------------------------------------------------------------------------------------
def test_the_depth_is_shown_while_it_is_dragged(rig):
    """
    A line goes in from each selected polygon. It ends at the other side, and one which
    finds nothing goes as far as was looked and has another colour.

    """
    viewport = rig.app.add_viewport(canvas=offscreen.RenderCanvas(size=(200, 200), pixel_ratio=1))
    already = list(viewport.interaction_drawn.children)
    button = skinned_alive.library("thickness").depth_setting(
        application=rig.app,
        colour=rig.app.tool("match_sides").ui().palette().text().color(),
    )

    def lines():
        """
        Reads the lines which are drawn.

        Returns:
            How long each is, and its colour.

        """
        line, = [child for child in viewport.interaction_drawn.children if child not in already]
        ends = line.geometry.positions.data.reshape(-1, 2, 3)
        return np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1), line.geometry.colors.data[::2]

    button.drag_started.emit(2.0)
    lengths, colours = lines()

    # -- The faces of the two sides are first and the rims are the last of each half
    is_rim = np.isin(np.arange(192) // 16, (5, 11))
    np.testing.assert_allclose(lengths[~is_rim], 0.1 * np.cos(np.pi / 16), atol=1e-5)
    np.testing.assert_allclose(lengths[is_rim], 0.2 * np.cos(np.pi / 16), atol=1e-5)
    assert len(np.unique(colours[~is_rim], axis=0)) == len(np.unique(colours[is_rim], axis=0)) == 1
    assert not np.array_equal(colours[0], colours[-1])

    button.value_changed.emit(0.5)
    lengths, shorter = lines()
    np.testing.assert_allclose(lengths, 0.05 * np.cos(np.pi / 16), atol=1e-5)
    np.testing.assert_array_equal(shorter, np.repeat(colours[-1:], 192, axis=0))
    viewport.canvas.draw()

    button.drag_finished.emit(0.5)
    assert list(viewport.interaction_drawn.children) == already
    button.deleteLater()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("identifier, count", [("match_sides", 3), ("mid_surface", 5)])
def test_the_buttons(rig, identifier, count):
    """
    Each tool has its buttons and its help.

    Args:
        rig: The rig.
        identifier: The tool.
        count: How many buttons it has.

    """
    widget = rig.app.tool(identifier).ui()
    assert widget.property(PAGE) == identifier
    assert len(widget.widgets()) == count
    widget.widgets()[0].click()
    assert rig.messages[-1].kind == KINDS.SUCCESS
    widget.deleteLater()

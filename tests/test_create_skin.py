"""
Create Skin: its three methods, and how a solve is used, cancelled and replaced.
"""
import copy
import importlib
import threading

import numpy as np
import pytest
from Qt import QtWidgets

import skinned_alive
from skinned_alive import preferences
from skinned_alive.testing import add_to_stack, check_undo
from skinned_alive.ui.widgets import library

FOLDER = "skinned_alive.extensions.tools.plugins.create_skin"
KINDS = skinned_alive.MessageKind


# ----------------------------------------------------------------------------------------------------------------------
def box(low, high, steps=(1, 1, 1)):
    """
    Makes the faces of a box, facing outwards.

    Args:
        low: Its lowest corner.
        high: Its highest.
        steps: How many quads there are along each axis.

    Returns:
        The points and the faces. Each side has points of its own.

    """
    low, high = np.array(low, dtype=float), np.array(high, dtype=float)
    points, faces = [], []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        for side in (0, 1):
            start = len(points)
            for i in range(steps[u] + 1):
                for j in range(steps[v] + 1):
                    point = np.zeros(3)
                    point[axis] = side
                    point[u], point[v] = i / steps[u], j / steps[v]
                    points.append((low + point * (high - low)).tolist())
            row = steps[v] + 1
            for i in range(steps[u]):
                for j in range(steps[v]):
                    corner = start + i * row + j
                    face = [corner, corner + row, corner + row + 1, corner + 1]
                    faces.append(face if side else face[::-1])
    return points, faces


# ----------------------------------------------------------------------------------------------------------------------
class Scene:
    """
    Two legs which nearly touch, joined at the top, with a hip and a bone in each.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, app, scale=1.0):
        """
        Builds the scene.

        Args:
            app: The app.
            scale: How large everything is.

        """
        self.app = app
        self.scene = app.scene()
        self.scale = scale
        self.tool = app.tool("create_skin")
        self.messages = []
        app.message_sent.connect(self.messages.append)
        with skinned_alive.undo_suspended():
            self.hip = self.bone("hip", (0, 9, 0))
            self.legs = [self.bone("leg_l", (1.2, 8, 0), self.hip), self.bone("leg_r", (-1.2, 8, 0), self.hip)]
            self.feet = [self.bone(f"foot_{index}", (x, 0.5, 0), leg)
                         for index, (x, leg) in enumerate(zip((1.2, -1.2), self.legs))]
            points, faces = [], []
            for low, high in (
                ((0.2, 0, -1), (2.2, 8.5, 1)),
                ((-2.2, 0, -1), (-0.2, 8.5, 1)),
                ((-2.2, 7.5, -1), (2.2, 10, 1)),
            ):
                more_points, more_faces = box(low, high, steps=(2, 6, 2))
                faces += [[corner + len(points) for corner in face] for face in more_faces]
                points += more_points
            self.points = np.array(points) * scale
            self.mesh = self.scene.add_item("mesh")
            self.mesh.set_name("trousers")
            self.mesh.set_faces(self.points.tolist(), faces)
        self.bones = [self.hip, *self.legs, *self.feet]
        skinned_alive.undo_stack().clear()

    # ------------------------------------------------------------------------------------------------------------------
    def bone(self, name, position, parent=None):
        """
        Adds a bone.

        Args:
            name: Its name.
            position: Where it is in the world.
            parent: Its parent.

        Returns:
            The bone.

        """
        bone = self.scene.add_item("bone")
        bone.set_name(name)
        if parent is not None:
            bone.set_parent(parent)
        matrix = np.eye(4)
        matrix[:3, 3] = np.array(position) * self.scale
        skinned_alive.library("transforms").set_rest_matrix(bone, matrix)
        return bone

    # ------------------------------------------------------------------------------------------------------------------
    def choose(self, **values):
        """
        Stores settings.

        Args:
            **values: The settings by name.

        """
        for name, value in values.items():
            preferences.set_preference(f"internal.create_skin.{name}", value)

    # ------------------------------------------------------------------------------------------------------------------
    def solve(self, mesh=None):
        """
        Solves a mesh, and waits for it.

        Args:
            mesh: The mesh, or None for the trousers.

        Returns:
            The weights of every bone.

        """
        assert self.tool.solve(mesh or self.mesh), self.messages[-1]
        self.tool.wait()
        return self.rows(mesh)

    # ------------------------------------------------------------------------------------------------------------------
    def rows(self, mesh=None):
        """
        Gives the weights which move a mesh.

        Args:
            mesh: The mesh, or None for the trousers.

        Returns:
            One row per vertex.

        """
        mesh = mesh or self.mesh
        skin, = skinned_alive.library("skinning").skins_on_mesh(mesh)
        return skin.weights_for(np.arange(mesh.trait("mesh").vertex_count()), self.bones, resolved=True)

    # ------------------------------------------------------------------------------------------------------------------
    def said(self, kind):
        """
        Gives the last thing said, which must be of a kind.

        Args:
            kind: The kind.

        Returns:
            The text.

        """
        assert self.messages[-1].kind is kind, self.messages[-1]
        return self.messages[-1].text


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def scene(app):
    """
    Gives the scene, with a quick resolution.

    Args:
        app: The app.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    result = Scene(app=app)
    result.choose(resolution=64)
    return result


# -- The methods
# ----------------------------------------------------------------------------------------------------------------------
def test_legs_which_nearly_touch(scene):
    """
    Linear distance bleeds from one leg to the other, and voxels do not. Every vertex ends
    up with weight which adds up to one, and few enough bones.

    """
    preferences.set_preference("skin.influences.max", 3)
    low = scene.points[:, 1] < 3
    right_of_left = low & (scene.points[:, 0] > 0)
    bleeds = {}
    for method in ("linear_distance", "geodesic_voxel"):
        scene.choose(method=method)
        rows = scene.solve()
        np.testing.assert_allclose(rows.sum(axis=1), 1.0, atol=1e-5)
        assert (np.count_nonzero(rows, axis=1) <= 3).all()
        bleeds[method] = rows[right_of_left][:, [2, 4]].sum(axis=1).max()
        scene.said(KINDS.SUCCESS)
    assert bleeds["linear_distance"] > 0.15
    assert bleeds["geodesic_voxel"] < 0.02


# ----------------------------------------------------------------------------------------------------------------------
def test_linear_distance_is_the_formula(scene):
    """
    One over the distance to the nearest part of each bone, to the power of the falloff.

    """
    scene.choose(method="linear_distance", falloff=3.0)
    scene.app.selection().select_items([scene.legs[0], scene.feet[1]])
    rows = scene.solve()
    x, y, z = scene.points.T
    to_leg = np.sqrt((x - 1.2) ** 2 + (y - np.clip(y, 0.5, 8)) ** 2 + z ** 2)
    to_foot = np.sqrt((x + 1.2) ** 2 + (y - 0.5) ** 2 + z ** 2)
    expected = to_leg ** -3.0 / (to_leg ** -3.0 + to_foot ** -3.0)
    np.testing.assert_allclose(rows[:, 1], expected, atol=1e-5)
    assert not rows[:, [0, 2, 3]].any()


# ----------------------------------------------------------------------------------------------------------------------
def test_scale_makes_little_difference(app):
    """
    A hundred times larger gives nearly the same voxel weights.

    Args:
        app: The app.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    results = []
    for scale in (1.0, 100.0):
        app.new()
        scene = Scene(app=app, scale=scale)
        scene.choose(resolution=64)
        results.append(scene.solve())
    np.testing.assert_allclose(results[0], results[1], atol=0.03)


# ----------------------------------------------------------------------------------------------------------------------
def test_the_grid():
    """
    A box is full, whichever way its faces go round as long as they agree, a hollow stays
    empty, and an open top still counts as inside.

    """
    voxels = importlib.import_module(f"{FOLDER}.voxels")
    triangulated = lambda faces: [[face[0], face[i], face[i + 1]] for face in faces for i in (1, 2)]
    points, faces = box((0, 0, 0), (4, 4, 4))
    inner_points, inner_faces = box((1, 1, 1), (3, 3, 3))
    inner = [[corner + len(points) for corner in face[::-1]] for face in inner_faces]
    top = [face for face in faces if all(points[corner][1] == 4 for corner in face)]
    assert len(top) == 1

    def state_at(faces, *position):
        """
        Fills a grid and looks at one place.

        Args:
            faces: The faces.
            *position: The place.

        Returns:
            The state of its cell.

        """
        grid = voxels.build_grid(np.array([*points, *inner_points]), np.array(triangulated(faces)), 40, lambda x: None)
        states = grid.states
        assert not any(
            np.take(states, side, axis=axis).any()
            for axis in range(3)
            for side in (0, -1)
        )
        return states.reshape(-1)[grid.cells_at(np.array([position], dtype=float))[0]]

    assert state_at(faces, 2, 2, 2) == voxels.INSIDE
    assert state_at(faces, 0, 2, 2) == voxels.SURFACE
    assert state_at([*faces, *inner], 2, 2, 2) == voxels.EMPTY
    assert state_at([*faces, *inner], 0.5, 2, 2) == voxels.INSIDE
    assert state_at([face for face in faces if face not in top], 2, 2, 2) == voxels.INSIDE


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("slopes", [(0.1, 0.0), (1.0, 0.0), (1.0, 1.0), (0.37, -0.81)])
def test_a_sheet_stays_in_one_piece(slopes):
    """
    A flat sheet at an angle has cells which step sideways, and distances still go across
    all of it.

    Args:
        slopes: How much it rises along x and y.

    """
    voxels = importlib.import_module(f"{FOLDER}.voxels")
    corners = np.array([[-4.0, -4.0], [4.0, -4.0], [4.0, 4.0], [-4.0, 4.0]])
    points = np.column_stack([corners, corners @ slopes])
    grid = voxels.build_grid(points, np.array([[0, 1, 2], [0, 2, 3]]), 64, lambda done: None)
    line = np.array([[points[0], points[0]]])
    assert np.isfinite(voxels.distances_inside(grid, points, [line], lambda done: None)).all()


# ----------------------------------------------------------------------------------------------------------------------
def test_faces_wound_the_wrong_way(scene):
    """
    The normals say which way is out, and a mirrored scale does not turn it inside out.

    """
    points, faces = box((0, 0, 0), (4, 4, 4))
    tool = importlib.import_module(f"{FOLDER}.tool")
    with skinned_alive.undo_suspended():
        mesh = scene.scene.add_item("mesh")
        mesh.set_faces(points, faces)
        mesh.trait("mesh").compute_normals()
        normals = mesh.trait("mesh").get_mesh_data()
    expected = {tuple(sorted(row)) for row in tool._outward_triangles(mesh).tolist()}
    flipped = copy.deepcopy(normals)
    flipped.corner_normals = -flipped.corner_normals
    with skinned_alive.undo_suspended():
        mesh.set_mesh_data(flipped)
    assert {tuple(sorted(row)) for row in tool._outward_triangles(mesh).tolist()} == expected
    volumes = []
    for data, scale in ((normals, 1), (flipped, 1), (normals, -1)):
        with skinned_alive.undo_suspended():
            mesh.set_mesh_data(data)
            mesh.set_scale([scale, 1, 1])
        corners = skinned_alive.library("skinning").rest_positions(mesh)[tool._outward_triangles(mesh)]
        volumes.append(np.linalg.det(corners).sum())
    assert volumes[0] > 0 and volumes[1] < 0 and volumes[2] > 0


# ----------------------------------------------------------------------------------------------------------------------
def test_a_part_no_bone_reaches(scene):
    """
    A loose vertex goes to its nearest bone, and is counted.

    """
    with skinned_alive.undo_suspended():
        points = [*scene.points.tolist(), [-1.2, 0.5, 1.5]]
        faces = scene.mesh.trait("mesh").get_mesh_data()
        size = np.asarray(faces.face_vertex_indices).reshape(-1, 4).tolist()
        scene.mesh.set_faces(points, size)
    rows = scene.solve()
    assert rows[-1].max() == pytest.approx(1.0) and rows[-1, [2, 4]].sum() == pytest.approx(1.0)
    assert "1 vertices which no bone reached" in scene.said(KINDS.PARTIAL)


# ----------------------------------------------------------------------------------------------------------------------
def test_copy_from_a_mesh(scene):
    """
    The same shape gives the same weights, and past the max distance the nearest vertex's.

    """
    scene.choose(method="linear_distance")
    expected = scene.solve()
    with skinned_alive.undo_suspended():
        other = scene.scene.add_item("mesh")
        other.set_name("copy")
        other.set_mesh_data(scene.mesh.trait("mesh").get_mesh_data())
    scene.choose(method="copy_from_mesh")
    assert not scene.tool.solve(other)
    assert "Choose a mesh" in scene.said(KINDS.REFUSAL)
    scene.tool.set_source(other)
    assert not scene.tool.solve(other)
    scene.tool.set_source(scene.mesh)

    # -- Higher up the boxes overlap, so a point is on more than one surface
    low = scene.points[:, 1] < 7
    np.testing.assert_allclose(scene.solve(other)[low], expected[low], atol=1e-5)
    with skinned_alive.undo_suspended():
        other.set_position([0, 0, 0.3])
    scene.choose(max_distance=0.1)
    scene.solve(other)
    assert "past the max distance" in scene.said(KINDS.PARTIAL)


# -- Using a solve
# ----------------------------------------------------------------------------------------------------------------------
def test_a_new_skin_is_one_step(scene):
    """
    It is bound where it is at rest, and the pose is as it was afterwards, which the mesh now
    follows.

    """
    with skinned_alive.undo_suspended():
        scene.hip.add_layer("pose")
        scene.hip.set_euler_rotation([0, 0, 40], layer_name="pose")
        scene.mesh.set_position([0, 0, 0.1])
    before = scene.mesh.trait("mesh").get_deformed_data().positions.copy()
    assert check_undo(lambda: scene.solve(), scene.mesh, scene.hip) == 1
    scene.said(KINDS.SUCCESS)
    assert scene.hip.trait("transform").get_layer_alpha("pose") == 1.0
    assert not np.allclose(scene.mesh.trait("mesh").get_deformed_data().positions, before, atol=0.1)
    with skinned_alive.undo_suspended():
        scene.hip.set_layer_alpha("pose", 0.0)
    np.testing.assert_allclose(scene.mesh.trait("mesh").get_deformed_data().positions, before, atol=1e-5)
    names = {item.name() for item in scene.scene.all_items()}
    assert {"trousers_deformers", "trousers_skin"} <= names


# ----------------------------------------------------------------------------------------------------------------------
def test_binding_again(scene):
    """
    The base weights are replaced and the layers above emptied. A lock anywhere refuses it.

    """
    scene.choose(method="linear_distance")
    first = scene.solve()
    skin, = skinned_alive.library("skinning").skins_on_mesh(scene.mesh)
    with skinned_alive.undo_suspended():
        for name, kind in (("fix", "override"), ("extra", "transparent")):
            skin.add_layer(name, kind)
            skin.edit_weights([0, 1], [scene.hip], [[1.0], [0.5]], layer_name=name)
        scene.hip.set_position([0, 11, 0])
    scene.choose(falloff=5.0)
    assert check_undo(lambda: scene.solve(), skin.item()) == 1
    assert not np.allclose(scene.rows(), first)
    assert not skin.weights_array("fix").any() and not skin.weights_array("extra").any()
    np.testing.assert_allclose(scene.mesh.trait("mesh").get_deformed_data().positions, scene.points, atol=1e-5)
    for lock in (
        lambda locked: skin.set_bone_locked(scene.hip, locked),
        lambda locked: skin.set_vertices_locked([4], locked),
        lambda locked: skin.set_cells_locked([4], scene.hip, locked),
    ):
        lock(True)
        assert not scene.tool.solve(scene.mesh)
        assert "Unlock" in scene.said(KINDS.REFUSAL)
        lock(False)
    assert scene.tool.problem(scene.mesh) == ""


# ----------------------------------------------------------------------------------------------------------------------
def test_solve_again(scene):
    """
    It leaves one step and what is selected, uses the bones selected now, and is refused
    once anything else has been done. Saving is not doing something.

    """
    scene.choose(method="linear_distance")
    scene.tool.solve_again()
    assert "Create a skin first" in scene.said(KINDS.REFUSAL)
    scene.solve()
    scene.app.selection().select("vertices", {scene.mesh: [1, 2]})
    scene.app.selection().select_items([scene.legs[0]])
    skinned_alive.undo_stack().mark_clean()
    assert scene.tool.solve_again()
    scene.tool.wait()
    assert len(skinned_alive.undo_stack().undo_labels) == 1
    np.testing.assert_allclose(scene.rows()[:, 1], 1.0)
    assert scene.app.selection().items("bones") == [scene.legs[0]]
    assert scene.app.selection().get("vertices")[scene.mesh].tolist() == [1, 2]
    assert scene.app.selection().last_item() is scene.legs[0]
    scene.app.selection().clear()
    skinned_alive.undo()
    assert scene.tool.can_solve_again()
    scene.hip.set_name("other")
    assert not scene.tool.can_solve_again()
    skinned_alive.undo()
    skinned_alive.undo()
    assert not skinned_alive.library("skinning").skins_on_mesh(scene.mesh)
    assert not scene.tool.solve_again()


# ----------------------------------------------------------------------------------------------------------------------
def test_alpha_keeps_the_slow_part(scene, monkeypatch):
    """
    Changing alpha solves again at once, without measuring again. A higher one takes less
    from distant bones.

    """
    scene.choose(alpha=0.0)
    first = scene.solve()
    voxels = importlib.import_module(f"{FOLDER}.voxels")
    monkeypatch.setattr(voxels, "build_grid", None)
    monkeypatch.setattr(voxels, "distances_inside", None)
    scene.tool.follow_alpha()
    assert not scene.tool.is_solving()
    scene.choose(alpha=1.0)
    scene.tool.follow_alpha()
    assert scene.tool.is_solving()
    scene.tool.wait()
    assert scene.rows().max(axis=1).mean() > first.max(axis=1).mean() + 0.02
    assert len(skinned_alive.undo_stack().undo_labels) == 1


# ----------------------------------------------------------------------------------------------------------------------
def test_alpha_is_measured_against_the_diagonal():
    """
    The far weight of one vertex on a 40 x 10 x 10 beam, from the table in the spec.

    """
    solve = importlib.import_module(f"{FOLDER}.solve")
    shape = solve.Shape(
        positions=np.array([[0.0, 0.0, 0.0], [40.0, 10.0, 10.0]]),
        triangles=np.zeros((0, 3), dtype=np.int64),
        segments=[np.zeros((1, 2, 3)), np.ones((1, 2, 3))],
        limit=4,
    )
    distances = np.array([[0.31, 0.31 * 8.0 ** 0.5]] * 2) * shape.diagonal()
    cache = solve.VoxelCache(shape=shape, resolution=64, grid=None, distances=distances)
    for alpha, expected in ((0.0, 0.111), (0.3, 0.078), (0.7, 0.039), (0.95, 0.019), (1.0, 0.015)):
        rows = solve.geodesic_voxel(shape, 64, alpha, cache, lambda done: None).rows
        assert rows[0, 1] == pytest.approx(expected, abs=0.002)


# ----------------------------------------------------------------------------------------------------------------------
def test_selecting_while_solving(scene):
    """
    It is not a change to the scene, so the solve is still used.

    """
    assert scene.tool.solve(scene.mesh)
    scene.app.selection().select_items([scene.hip])
    scene.tool.wait()
    assert skinned_alive.library("skinning").skins_on_mesh(scene.mesh)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("change", ["cancel", "edit", "new scene", "error"])
def test_a_solve_which_is_not_used(scene, monkeypatch, change):
    """
    Cancelling, changing the scene meanwhile and a failure all leave the mesh as it was.

    Args:
        scene: The scene.
        monkeypatch: Replaces the solve.
        change: What happens while it is solving.

    """
    solve = importlib.import_module(f"{FOLDER}.solve")
    real, may_go_on = solve.linear_distance, threading.Event()

    def slow(*args):
        """
        Waits until the test has done something.

        Args:
            *args: What the solve is given.

        Returns:
            What the solve gives.

        """
        may_go_on.wait(10)
        if change == "error":
            raise RuntimeError("no")
        return real(*args)

    monkeypatch.setattr(solve, "linear_distance", slow)
    scene.choose(method="linear_distance")
    assert scene.tool.solve(scene.mesh)
    assert not scene.tool.solve(scene.mesh)
    assert "already" in scene.said(KINDS.REFUSAL)
    if change == "cancel":
        scene.tool.cancel()
        assert not scene.tool.is_solving()
    elif change == "edit":
        scene.hip.set_name("other")
    elif change == "new scene":
        scene.app.new()
    may_go_on.set()
    scene.tool.wait()
    assert not scene.tool.is_solving() and not scene.tool.can_solve_again()
    assert not scene.scene.all_with_trait("skin")
    expected = {"edit": "changed while", "error": "failed"}.get(change)
    if expected:
        assert expected in scene.said(KINDS.REFUSAL)


# ----------------------------------------------------------------------------------------------------------------------
def test_refusals(scene):
    """
    No bones, no vertices, no faces and no size.

    """
    with skinned_alive.undo_suspended():
        empty = scene.scene.add_item("mesh")
        loose = scene.scene.add_item("mesh")
        loose.set_faces([[0, 0, 0], [1, 0, 0]], [])
        dot = scene.scene.add_item("mesh")
        dot.set_faces([[1, 1, 1]] * 3, [[0, 1, 2]])
    for mesh, expected in ((None, "no mesh"), (empty, "no vertices"), (loose, "no faces"), (dot, "no size")):
        assert expected in scene.tool.problem(mesh)
    scene.choose(method="linear_distance")
    scene.solve(loose)
    scene.app.new()
    with skinned_alive.undo_suspended():
        mesh = scene.app.scene().add_item("mesh")
        mesh.set_faces([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    assert "no bones" in scene.tool.problem(mesh)


# -- Voxels and the window
# ----------------------------------------------------------------------------------------------------------------------
def test_show_voxels(scene, tmp_path):
    """
    They are made when they are first shown, follow the last solve, and are drawn in every
    viewport until they are hidden. The bind pose is shown with them, without being a
    change or getting into a file.

    """
    offscreen = pytest.importorskip("rendercanvas.offscreen")
    viewport = scene.app.add_viewport(canvas=offscreen.RenderCanvas(size=(120, 120), pixel_ratio=1))
    viewport.navigation.frame(middle=[0, 5, 0], radius=6.0, view_direction=(0.0, 0.0, -1.0))
    viewport.sync()
    before = np.asarray(viewport.canvas.draw()).copy()
    outline = list(viewport.interaction_drawn.children)
    voxels = lambda: [child for child in viewport.interaction_drawn.children if child not in outline]
    with skinned_alive.undo_suspended():
        scene.hip.add_layer("pose")
        scene.hip.set_euler_rotation([0, 0, 40], layer_name="pose")
    alpha = lambda: scene.hip.trait("transform").get_layer_alpha("pose")
    scene.tool.toggle_voxels()
    assert alpha() == 0.0
    assert scene.tool.shows_voxels()
    scene.tool.wait()
    points, = voxels()
    assert not scene.scene.all_with_trait("skin") and not skinned_alive.undo_stack().can_undo
    after = np.asarray(viewport.canvas.draw())
    assert np.count_nonzero((before != after).any(axis=2)) > 500
    scene.solve()
    assert voxels()[0] is not points and alpha() == 0.0 and scene.tool.can_solve_again()
    path = tmp_path / "voxels.sa"
    assert scene.app.save(str(path)) and alpha() == 0.0
    assert '"alpha": 0.0' not in path.read_text(encoding="utf-8")
    scene.tool.toggle_voxels()
    assert not voxels() and not scene.tool.shows_voxels() and alpha() == 1.0
    assert scene.tool.can_solve_again()
    scene.tool.toggle_voxels()
    scene.tool.wait()
    scene.app.new()
    assert not voxels() and not scene.tool.shows_voxels()


# ----------------------------------------------------------------------------------------------------------------------
def test_only_so_many_points_are_drawn(monkeypatch):
    """
    Every nth cell is drawn when there are too many.

    """
    drawing = importlib.import_module(f"{FOLDER}.drawing")
    voxels = importlib.import_module(f"{FOLDER}.voxels")
    grid = voxels.VoxelGrid(np.zeros(3), 1.0, np.array([20, 20, 20]))
    grid.states[1:-1, 1:-1, 1:-1] = voxels.INSIDE
    monkeypatch.setattr(drawing, "MOST_POINTS", 1000)
    positions, colours = drawing.points_of(grid)
    assert 900 < len(positions) <= 1000 and len(colours) == len(positions)


# ----------------------------------------------------------------------------------------------------------------------
def test_the_window(scene):
    """
    It shows the settings of the method, says what is wrong, and its buttons solve.

    """
    scene.tool.show_window()
    window = scene.tool._window
    shown = lambda: {name for name, (_, widget) in window.settings.items() if window.form.isRowVisible(widget)}
    assert window.mesh() is scene.mesh and window.create_button.isEnabled()
    assert shown() == {"resolution", "alpha"} and window.joints_label.text() == "Every bone (5)"
    window.method_box.setCurrentIndex(window.method_box.findData("copy_from_mesh"))
    assert shown() == {"source", "max_distance", "skip_back_faces"}
    assert window.problem_label.text() and not window.create_button.isEnabled()
    window.method_box.setCurrentIndex(window.method_box.findData("geodesic_voxel"))
    window.settings["resolution"][1].setValue(48)
    assert preferences.get_preference("internal.create_skin.resolution") == 48
    scene.app.selection().select_items(scene.legs)
    assert window.joints_label.text() == "2 selected"
    window.create_button.click()
    assert scene.tool.is_solving() and not window.create_button.isEnabled()
    assert window.cancel_button.isVisibleTo(window)
    scene.tool.wait()
    assert window.again_button.isEnabled() and not window.cancel_button.isVisibleTo(window)
    window.settings["alpha"][1].setValue(0.2)
    assert scene.tool.is_solving()
    scene.tool.wait()
    assert skinned_alive.undo_stack().undo_labels.count("Create skin") == 1
    window.again_button.click()
    window.close()
    assert not scene.tool.is_solving()


# ----------------------------------------------------------------------------------------------------------------------
def test_every_button_has_a_name_and_an_icon(app):
    """
    Its buttons can all be told apart.

    Args:
        app: The app.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    container = app.tool("create_skin").ui()
    for widget in container.widgets():
        assert widget.accessibleName() and widget.toolTip()
        if isinstance(widget, library.ColourButton):
            assert not widget.icon().isNull()

"""
The surface sampling library, Copy Weights To Target Vertices, Mirror Weights and Weight
Files.
"""
import json

import numpy as np
import pytest
from Qt import QtWidgets

import skinned_alive
from skinned_alive import preferences
from skinned_alive.testing import add_to_stack, check_undo
from skinned_alive.ui.widgets import library

KINDS = skinned_alive.MessageKind


# ----------------------------------------------------------------------------------------------------------------------
class Scene:
    """
    Left, centre and right bones, and grids skinned to them which run along x.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, app):
        """
        Builds the scene.

        Args:
            app: The app.

        """
        self.app = app
        self.scene = app.scene()
        self.messages = []
        app.message_sent.connect(self.messages.append)
        self.centre = self.bone("spine", 0)
        self.left = self.bone("arm_l", 2)
        self.right = self.bone("arm_r", -2)
        self.bones = [self.centre, self.left, self.right]

    # ------------------------------------------------------------------------------------------------------------------
    def bone(self, name, x):
        """
        Adds a bone.

        Args:
            name: Its name.
            x: Where it is.

        Returns:
            The bone.

        """
        with skinned_alive.undo_suspended():
            bone = self.scene.add_item("bone")
            bone.set_name(name)
            bone.set_position([x, 0, 0])
        return bone

    # ------------------------------------------------------------------------------------------------------------------
    def grid(self, name, xs, weights_of=None, z=0.0, rows=3):
        """
        Adds a grid which faces +z, skinned unless no weights are given.

        Args:
            name: Its name.
            xs: Where its columns of vertices are.
            weights_of: Given an array of x, gives the weights of the three bones.
            z: Where it is in z.
            rows: How many rows of vertices there are.

        Returns:
            The mesh and the skin trait, which is None without weights.

        """
        xs = np.asarray(xs, dtype=float)
        count = len(xs)
        points = np.array([[x, row, z] for row in range(rows) for x in xs], dtype=float)
        corners = [(row * count + column) for row in range(rows - 1) for column in range(count - 1)]
        faces = [[corner, corner + 1, corner + count + 1, corner + count] for corner in corners]
        with skinned_alive.undo_suspended():
            mesh = self.scene.add_item("mesh")
            mesh.set_name(name)
            mesh.set_faces(points.tolist(), faces)
            if weights_of is None:
                return mesh, None
            item = self.scene.add_item("skin")
            add_to_stack(mesh=mesh, deformer=item)
            for bone in self.bones:
                item.add_bone(bone)
            item.set_weights(weights_of(points[:, 0]).tolist())
        return mesh, item.trait("skin")

    # ------------------------------------------------------------------------------------------------------------------
    def rows(self, skin, layer_name=None, resolved=False):
        """
        Gives the weights of the three bones.

        Args:
            skin: The skin trait.
            layer_name: The layer, or None for the active one.
            resolved: Whether to combine the layers.

        Returns:
            One row per vertex.

        """
        count = skin.item().trait("deformer").mesh().trait("mesh").vertex_count()
        return skin.weights_for(np.arange(count), self.bones, layer_name=layer_name, resolved=resolved)

    # ------------------------------------------------------------------------------------------------------------------
    def select(self, mesh, vertices):
        """
        Selects vertices.

        Args:
            mesh: The mesh.
            vertices: The vertex ids, or None for all.

        """
        if vertices is None:
            vertices = range(mesh.trait("mesh").vertex_count())
        self.app.selection().select("vertices", {mesh: list(vertices)})

    # ------------------------------------------------------------------------------------------------------------------
    def pose(self):
        """
        Turns a bone on a layer.

        """
        with skinned_alive.undo_suspended():
            for bone in self.bones:
                bone.add_layer("pose")
                bone.set_euler_rotation([0, 0, 70], layer_name="pose")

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
def from_left(x):
    """
    Weights which go from the centre to the left bone.

    Args:
        x: Where the vertices are.

    Returns:
        One row per vertex.

    """
    share = np.clip(x / 4.0, 0.0, 1.0)
    return np.column_stack([1.0 - share, share, np.zeros(len(x))])


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def scene(app):
    """
    Gives the scene.

    Args:
        app: The app.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    result = Scene(app=app)
    skinned_alive.undo_stack().clear()
    return result


# -- Sampling
# ----------------------------------------------------------------------------------------------------------------------
def test_the_closest_point_is_the_closest():
    """
    Against trying many points of each triangle, for points in every region of it.

    """
    sampling = skinned_alive.library("surface_sampling")
    random = np.random.default_rng(3)
    steps = np.array([(a, b) for a in np.linspace(0, 1, 41) for b in np.linspace(0, 1, 41) if a + b <= 1.0 + 1e-9])
    dense = np.column_stack([1.0 - steps.sum(axis=1), steps])
    for _ in range(40):
        corners, points = random.normal(size=(3, 3)), random.normal(size=(50, 3)) * 2.0
        samples = sampling.sample(sampling.source(corners, [[0, 1, 2]]), points)
        nearest = np.linalg.norm(points[:, np.newaxis] - dense @ corners, axis=2).min(axis=1)
        assert (samples.distances <= nearest + 1e-9).all()
        assert (samples.distances >= nearest - 0.15).all()
        matched = np.einsum("pk,pkc->pc", samples.factors, corners[samples.vertices])
        np.testing.assert_allclose(np.linalg.norm(points - matched, axis=1), samples.distances, atol=1e-9)
        assert (samples.factors >= 0.0).all()


# ----------------------------------------------------------------------------------------------------------------------
def test_long_thin_triangles():
    """
    The triangle a point is on is found although many others have nearer centres.

    """
    sampling = skinned_alive.library("surface_sampling")
    small = np.array([[x, y, 1.0] for x in np.linspace(-0.2, 0.2, 5) for y in np.linspace(-0.2, 0.2, 5)])
    faces = [[row * 5 + column, row * 5 + column + 1, row * 5 + column + 5] for row in range(4) for column in range(4)]
    long = [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [100.0, 1.0, 0.0]]
    source = sampling.source([*small, *long], [*faces, [25, 26, 27]])
    samples = sampling.sample(source, [[0.5, 0.001, 0.0]])
    assert samples.vertices[0].tolist() == [25, 26, 27]
    assert samples.distances[0] < 1e-9


# ----------------------------------------------------------------------------------------------------------------------
def test_back_faces():
    """
    What faces away is left out while there is something else, unless the point is on it.

    """
    sampling = skinned_alive.library("surface_sampling")
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=float)
    source = sampling.source(points, [[0, 2, 1], [3, 4, 5]])
    up = np.array([[0.0, 0.0, 1.0]])
    for method, expected in (("surface", 3), ("point_cloud", 3)):
        samples = sampling.sample(source, [[0.2, 0.2, 0.3]], up, method=method)
        assert (samples.vertices[0][samples.factors[0] > 0.0] >= expected).all(), method
        assert sampling.sample(source, [[0.2, 0.2, 0.3]], method=method).vertices.min() == 0
    assert sampling.sample(source, [[0.2, 0.2, 0.0]], up).vertices.max() == 2
    only_back = sampling.source(points[:3], [[0, 2, 1]])
    assert sampling.sample(only_back, [[0.2, 0.2, 0.3]], up).distances[0] == pytest.approx(0.3)


# ----------------------------------------------------------------------------------------------------------------------
def test_odd_shapes():
    """
    No triangles, a triangle with no area, and no points all give something sensible.

    """
    sampling = skinned_alive.library("surface_sampling")
    points = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    for method in sampling.METHODS:
        samples = sampling.sample(sampling.source(points, []), [[1.9, 1, 0]], np.zeros((1, 3)), method=method)
        assert samples.factors.sum() == pytest.approx(1.0)
        assert not len(sampling.sample(sampling.source(points, [[0, 1, 2]]), np.zeros((0, 3)), method=method).vertices)
    flat = sampling.sample(sampling.source(points, [[0, 1, 2]]), [[1.5, 1, 0]])
    assert flat.distances[0] == pytest.approx(1.0) and np.isfinite(flat.factors).all()


# ----------------------------------------------------------------------------------------------------------------------
def test_blocks_give_the_same(monkeypatch):
    """
    Working in blocks changes nothing.

    """
    sampling = skinned_alive.library("surface_sampling")
    random = np.random.default_rng(1)
    source = sampling.source(random.normal(size=(60, 3)), random.integers(0, 60, size=(80, 3)))
    points, rows = random.normal(size=(9000, 3)), random.random((60, 4))
    whole = sampling.sample(source, points)
    parts = [
        sampling.sample(source, part).blended(rows)
        for part in np.array_split(points, 7)
    ]
    np.testing.assert_allclose(whole.blended(rows), np.concatenate(parts))


# -- Copy Weights To Target Vertices
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["surface", "point_cloud", "closest_vertex"])
def test_copy_from_the_same_shape(scene, method):
    """
    Every method gives the same weights, posed or not, and only to the selected vertices.

    Args:
        scene: The scene.
        method: The method.

    """
    preferences.set_preference("internal.copy_weights_to_target_vertices.method", method)
    source, source_skin = scene.grid("body", range(5), from_left)
    target, skin = scene.grid("shirt", range(5), lambda x: np.tile([0.0, 0.0, 1.0], (len(x), 1)))
    scene.pose()
    scene.select(target, range(10))
    tool = scene.app.tool("copy_weights_to_target_vertices")
    assert tool.sources() == [source]
    assert check_undo(lambda: tool.copy_from(source), skin.item()) == 1
    np.testing.assert_allclose(scene.rows(skin)[:10], scene.rows(source_skin)[:10], atol=1e-6)
    np.testing.assert_allclose(scene.rows(skin)[10:], [[0, 0, 1]] * 5)
    assert "Copied body onto 10 vertices" in scene.said(KINDS.SUCCESS)


# ----------------------------------------------------------------------------------------------------------------------
def test_copy_between_vertices(scene):
    """
    Half way along an edge is half of each end, from however far away. The layers of the
    source are combined, and the active layer is the one written.

    """
    source, source_skin = scene.grid("body", [0, 4], from_left)
    target, skin = scene.grid("shirt", [2, 400], from_left, z=30.0)
    with skinned_alive.undo_suspended():
        source_skin.add_layer("fix", "override")
        source_skin.edit_weights([1, 3, 5], [scene.right], [[1.0]] * 3, layer_name="fix")
        skin.add_layer("new", "override")
        skin.set_active_layer("new")
        source.set_visibility(False)
    before = scene.rows(skin, layer_name="base")
    scene.select(target, None)
    tool = scene.app.tool("copy_weights_to_target_vertices")
    menu = tool.source_menu()
    assert [action.text() for action in menu.actions()] == ["body (hidden)"]
    menu.actions()[0].trigger()
    np.testing.assert_allclose(scene.rows(skin)[0], [0.5, 0, 0.5], atol=1e-6)
    np.testing.assert_allclose(scene.rows(skin)[1], [0, 0, 1], atol=1e-6)
    np.testing.assert_allclose(scene.rows(skin, layer_name="base"), before)


# ----------------------------------------------------------------------------------------------------------------------
def test_copy_refuses_and_leaves_alone(scene):
    """
    Nothing selected and a source with no weights are refused, and a vertex which finds no
    weight keeps its own.

    """
    source, source_skin = scene.grid("body", range(5), lambda x: np.zeros((len(x), 3)))
    target, skin = scene.grid("shirt", range(5), from_left)
    tool = scene.app.tool("copy_weights_to_target_vertices")
    tool.copy_from(source)
    scene.said(KINDS.REFUSAL)
    menu = tool.source_menu()
    assert not menu.actions()[0].isEnabled()
    scene.select(target, None)
    tool.copy_from(source)
    assert "no weights" in scene.said(KINDS.REFUSAL)
    with skinned_alive.undo_suspended():
        source_skin.edit_weights([0], [scene.right], [[1.0]])
    before = scene.rows(skin)
    tool.copy_from(source)
    np.testing.assert_allclose(scene.rows(skin)[0], [0, 0, 1])
    np.testing.assert_allclose(scene.rows(skin)[1:], before[1:])
    assert "14 left alone" in scene.said(KINDS.PARTIAL)


# -- Mirror Weights
# ----------------------------------------------------------------------------------------------------------------------
def test_mirror_is_exact(scene):
    """
    A symmetrical mesh gets exactly the counterpart's weights, whatever the pose, and
    doing it again changes nothing. The middle and the giving side stay.

    """
    _, skin = scene.grid("body", range(-4, 5), from_left)
    scene.pose()
    before = scene.rows(skin).reshape(3, 9, 3)
    tool = scene.app.tool("mirror_weights")
    assert check_undo(tool.mirror_all, skin.item()) == 1
    after = scene.rows(skin).reshape(3, 9, 3)
    np.testing.assert_allclose(after[:, 4:], before[:, 4:])
    np.testing.assert_allclose(after[:, :4], before[:, :4:-1][:, :, [0, 2, 1]], atol=1e-6)
    assert "Mirrored onto 12 vertices" in scene.said(KINDS.SUCCESS)
    tool.mirror_all()
    np.testing.assert_allclose(scene.rows(skin).reshape(3, 9, 3), after, atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("columns", [[7], [1]])
def test_mirror_selected(scene, columns):
    """
    Selecting either side writes the receiving one, and nothing else.

    Args:
        scene: The scene.
        columns: Which columns are selected.

    """
    mesh, skin = scene.grid("body", range(-4, 5), from_left)
    before = scene.rows(skin)
    scene.select(mesh, columns)
    scene.app.tool("mirror_weights").mirror_selected()
    after = scene.rows(skin)
    np.testing.assert_allclose(after[1], [0.25, 0.0, 0.75], atol=1e-6)
    np.testing.assert_allclose(np.delete(after, 1, axis=0), np.delete(before, 1, axis=0))


# ----------------------------------------------------------------------------------------------------------------------
def test_mirror_reads_the_active_layer(scene):
    """
    Only the active layer is read and written. A transparent layer is copied as it is,
    even where it has nothing.

    """
    _, skin = scene.grid("body", [-2, -1, 0, 1, 2], from_left, rows=2)
    with skinned_alive.undo_suspended():
        skin.add_layer("fix", "transparent")
        skin.set_active_layer("fix")
        skin.edit_weights([4, 0, 1], [scene.left], [[0.3], [0.2], [0.9]])
    base = scene.rows(skin, layer_name="base")
    scene.app.tool("mirror_weights").mirror_all()
    np.testing.assert_allclose(scene.rows(skin, layer_name="base"), base)
    np.testing.assert_allclose(scene.rows(skin)[:2], [[0, 0, 0.3], [0, 0, 0]], atol=1e-6)
    with skinned_alive.undo_suspended():
        skin.add_layer("empty", "override")
        skin.set_active_layer("empty")
        skin.edit_weights([4], [scene.left], [[1.0]])
    scene.app.tool("mirror_weights").mirror_all()
    np.testing.assert_allclose(scene.rows(skin)[:2], [[0, 0, 1], [0, 0, 0]], atol=1e-6)
    assert "left alone" in scene.said(KINDS.PARTIAL)


# ----------------------------------------------------------------------------------------------------------------------
def test_mirror_the_other_way_and_a_missing_bone(scene):
    """
    Negative to positive goes the other way, and a bone with no counterpart keeps its
    weight and is named.

    """
    _, skin = scene.grid("body", range(-4, 5), lambda x: from_left(-x)[:, [0, 2, 1]])
    preferences.set_preference("internal.mirror_weights.direction", "negative")
    tool = scene.app.tool("mirror_weights")
    tool.mirror_all()
    np.testing.assert_allclose(scene.rows(skin)[8], [0, 1, 0], atol=1e-6)
    scene.left.set_name("other")
    tool.mirror_all()
    np.testing.assert_allclose(scene.rows(skin)[8], [0, 0, 1], atol=1e-6)
    assert "arm_l" in scene.said(KINDS.PARTIAL)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("space", ["mesh", "object"])
def test_mirror_spaces(scene, space):
    """
    The plane goes through the mesh, or through what was set, turned and scaled.

    Args:
        scene: The scene.
        space: Where the plane is.

    """
    mesh, skin = scene.grid("body", range(-4, 5), from_left)
    tool = scene.app.tool("mirror_weights")
    preferences.set_preference("internal.mirror_weights.space", space)
    if space == "object":
        tool.mirror_all()
        assert "Set a mirror object" in scene.said(KINDS.REFUSAL)
    with skinned_alive.undo_suspended():
        guide = scene.scene.add_item("transform")
        for item in (mesh, guide):
            item.set_position([10, 3, 1])
            item.set_euler_rotation([20, 130, 5])
            item.set_scale([2, 2, 2] if item is mesh else [3, 1, 1])
    scene.app.selection().select_items([guide])
    tool.set_object()
    scene.app.selection().clear()
    tool.mirror_all()
    np.testing.assert_allclose(scene.rows(skin)[0], [0, 0, 1], atol=1e-6)
    if space == "object":
        guide.delete()
        tool.mirror_all()
        assert "deleted" in scene.said(KINDS.REFUSAL)


# ----------------------------------------------------------------------------------------------------------------------
def test_mirror_refuses(scene):
    """
    A mesh on one side has nothing to write, nor has one which only crosses the plane.

    """
    tool = scene.app.tool("mirror_weights")
    tool.mirror_all()
    scene.said(KINDS.REFUSAL)
    scene.grid("side", range(1, 5), from_left)
    scene.grid("crossing", [-2, 2], from_left)
    tool.mirror_all()
    scene.said(KINDS.REFUSAL)
    tool.mirror_selected()
    assert "Select" in scene.said(KINDS.REFUSAL)


# -- Weight Files
# ----------------------------------------------------------------------------------------------------------------------
def test_save_and_load(scene, tmp_path):
    """
    The same weights come back on a new layer, by row, although the mesh was reshaped. An
    undo takes the layer away.

    """
    mesh, skin = scene.grid("body", range(5), from_left)
    with skinned_alive.undo_suspended():
        skin.add_layer("fix", "override")
        skin.edit_weights([0, 1], [scene.right, scene.centre], [[0.4, 0.6]] * 2, layer_name="fix")
    saved = scene.rows(skin, resolved=True)
    tool = scene.app.tool("weight_files")
    path = str(tmp_path / "backup.weights")
    assert tool.save(path=path)
    assert [entry.name for entry in tmp_path.iterdir()] == ["backup.weights"]
    with skinned_alive.undo_suspended():
        skin.edit_weights(range(15), [scene.right], [[1.0]] * 15, layer_name="fix")
        mesh.set_vertex_position(3, [50, 50, 50])
        mesh.set_position([9, 9, 9])
    assert check_undo(lambda: tool.load(path=path), skin.item()) == 1
    assert skin.layers() == ["base", "fix", "backup"] and skin.active_layer() == "backup"
    np.testing.assert_allclose(scene.rows(skin, resolved=True), saved, atol=1e-6)
    tool.load(path=path)
    assert skin.active_layer() == "backup_2"


# ----------------------------------------------------------------------------------------------------------------------
def test_load_onto_a_changed_mesh(scene, tmp_path):
    """
    With an edge loop added it goes by position, and by number when forced.

    """
    mesh, _ = scene.grid("body", [0, 2, 4], from_left)
    tool = scene.app.tool("weight_files")
    path = str(tmp_path / "file.weights")
    tool.save(path=path)
    mesh.delete()
    _, skin = scene.grid("body", [0, 1, 2, 3, 4], lambda x: np.tile([0.0, 0.0, 1.0], (len(x), 1)))
    tool.load(path=path)
    np.testing.assert_allclose(scene.rows(skin), from_left(np.tile(np.arange(5.0), 3)), atol=1e-6)
    preferences.set_preference("internal.weight_files.method", "vertex_id")
    tool.load(path=path)
    np.testing.assert_allclose(scene.rows(skin)[:3], from_left(np.array([0.0, 2.0, 4.0])), atol=1e-6)
    assert not scene.rows(skin)[9:].any()
    np.testing.assert_allclose(scene.rows(skin, resolved=True)[9:], from_left(np.array([4.0, 0, 1, 2, 3, 4])), atol=1e-6)
    assert "6 vertices left out" in scene.said(KINDS.PARTIAL)


# ----------------------------------------------------------------------------------------------------------------------
def test_load_with_locks_and_missing_bones(scene, tmp_path):
    """
    A locked bone keeps the weight it had, and a bone which is gone is named with the
    others filling in for it.

    """
    _, skin = scene.grid("body", range(5), lambda x: np.tile([0.2, 0.3, 0.5], (len(x), 1)))
    tool = scene.app.tool("weight_files")
    path = str(tmp_path / "file.weights")
    tool.save(path=path)
    with skinned_alive.undo_suspended():
        skin.edit_weights(range(15), scene.bones, [[0.6, 0.4, 0.0]] * 15)
        skin.set_bone_locked(scene.centre, True)
        skin.set_vertices_locked([14], True)
    tool.load(path=path)
    resolved = scene.rows(skin, resolved=True)
    np.testing.assert_allclose(resolved[0], [0.6, 0.15, 0.25], atol=1e-6)
    np.testing.assert_allclose(resolved[14], [0.6, 0.4, 0.0], atol=1e-6)
    assert "15 held back" in scene.said(KINDS.PARTIAL)
    with skinned_alive.undo_suspended():
        skin.set_bone_locked(scene.centre, False)
    scene.right.set_name("renamed")
    tool.load(path=path)
    np.testing.assert_allclose(scene.rows(skin, resolved=True)[0], [0.4, 0.6, 0.0], atol=1e-6)
    assert "without arm_r" in scene.said(KINDS.PARTIAL)


# ----------------------------------------------------------------------------------------------------------------------
def test_a_damaged_file_changes_nothing(scene, tmp_path):
    """
    Every kind of damage is refused before anything changes.

    """
    _, skin = scene.grid("body", range(5), from_left)
    tool = scene.app.tool("weight_files")
    path = tmp_path / "file.weights"
    tool.save(path=str(path))
    good = path.read_text(encoding="utf-8")

    def damage(change):
        """
        Writes the file with something changed.

        Args:
            change: Given the first mesh and the whole file, changes them.

        """
        data = json.loads(good)
        change(data["meshes"][0], data)
        path.write_text(json.dumps(data), encoding="utf-8")

    damages = [
        lambda mesh, data: data.update(format="other"),
        lambda mesh, data: data.update(version=99),
        lambda mesh, data: data.pop("meshes"),
        lambda mesh, data: mesh["weights"].pop(),
        lambda mesh, data: mesh["positions"].pop(),
        lambda mesh, data: mesh["weights"][0].append([99, 0.5]),
        lambda mesh, data: mesh["weights"][0].append([0.5, 0.5]),
        lambda mesh, data: mesh["weights"][0].append([0, -1.0]),
        lambda mesh, data: mesh["triangles"].append([0, 1, 15]),
        lambda mesh, data: mesh.update(bones="ab"),
        lambda mesh, data: mesh.update(name="someone"),
        lambda mesh, data: mesh.update(bones=["no", "nothing"]),
    ]
    for index, change in enumerate(damages):
        damage(change)
        assert not tool.load(path=str(path)), index
        scene.said(KINDS.REFUSAL)
        assert skin.layers() == ["base"]
    for text in ("", good[: len(good) // 2], "[1, 2]"):
        path.write_text(text, encoding="utf-8")
        assert not tool.load(path=str(path))
    assert not tool.load(path=str(tmp_path / "nothing.weights"))


# ----------------------------------------------------------------------------------------------------------------------
def test_what_can_be_saved(scene, tmp_path, monkeypatch):
    """
    Every mesh needs a name, and a failed save leaves the old file and nothing
    else.

    """
    tool = scene.app.tool("weight_files")
    path = tmp_path / "file.weights"
    assert not tool.save(path=str(path))
    first, _ = scene.grid("body", range(5), from_left)
    scene.grid("", range(5), from_left)
    assert not tool.save(path=str(path))
    assert "has no name" in scene.said(KINDS.REFUSAL)
    scene.select(first, [0])
    assert tool.meshes_to_save() == [first] and tool.save(path=str(path))
    before = path.read_text(encoding="utf-8")

    def fail(*args):
        """
        Fails as a full disk would.

        Args:
            *args: Not used.

        """
        raise OSError(28, "No space left")

    monkeypatch.setattr("os.replace", fail)
    assert not tool.save(path=str(path))
    assert "No space left" in scene.said(KINDS.REFUSAL)
    assert path.read_text(encoding="utf-8") == before and len(list(tmp_path.iterdir())) == 1


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("identifier", ["copy_weights_to_target_vertices", "mirror_weights", "weight_files"])
def test_every_button_has_a_name_and_an_icon(app, identifier):
    """
    A tool gives a widget whose buttons can all be told apart.

    Args:
        app: The app.
        identifier: The tool.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    container = app.tool(identifier).ui()
    for widget in container.widgets():
        assert widget.accessibleName() and widget.toolTip()
        if isinstance(widget, library.ColourButton):
            assert not widget.icon().isNull()

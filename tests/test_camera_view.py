"""
Tests where the camera is when a scene is made or opened: where it was saved, or
else seeing everything, or else at the usual place in an empty scene.
"""
import json

import numpy as np
import pytest

gfx = pytest.importorskip("pygfx")
offscreen = pytest.importorskip("rendercanvas.offscreen")

import skinned_alive


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def viewport(app):
    """
    Gives a viewport on the scene of the app, which has nothing in it.

    """
    return app.add_viewport(canvas=offscreen.RenderCanvas(size=(160, 100)))


# ----------------------------------------------------------------------------------------------------------------------
def add_bones(app):
    """
    Adds a bone at x=100 and one at x=200.

    Args:
        app: The App.

    """
    for x in (100, 200):
        app.scene().add_item("bone").set_position([x, 0, 0])


# ----------------------------------------------------------------------------------------------------------------------
def assert_at_start(viewport):
    """
    Checks the camera looks down at the origin from three metres away.

    Args:
        viewport: The viewport.

    """
    navigation = viewport.navigation
    position = np.asarray(viewport.camera.world.position)
    assert navigation.centre() == pytest.approx([0, 0, 0], abs=1e-3)
    assert np.linalg.norm(position) == pytest.approx(300.0, abs=1e-2)
    assert (position > 50.0).all()
    assert not navigation.is_orthographic()


# ----------------------------------------------------------------------------------------------------------------------
def assert_sees_bones(viewport):
    """
    Checks the camera frames the two bones.

    Args:
        viewport: The viewport.

    """
    assert viewport.navigation.centre()[0] == pytest.approx(150.0, abs=5.0)
    points = np.array([[100, 0, 0, 1], [200, 0, 0, 1]]) @ viewport.camera.camera_matrix.T
    assert (np.abs(points[:, :2] / points[:, 3:]) <= 1.0).all() and (points[:, 3] > 0).all()


# ----------------------------------------------------------------------------------------------------------------------
def assert_same_view(view, expected):
    """
    Checks two views are the same.

    Args:
        view: The view.
        expected: What it should be.

    """
    view, expected = view.serialise(), expected.serialise()
    for key, value in expected.items():
        assert view[key] == pytest.approx(value, rel=1e-5, abs=1e-5), key


# -- Without a saved camera
# ----------------------------------------------------------------------------------------------------------------------
def test_an_empty_scene_starts_three_metres_away(viewport):
    """
    A viewport on an empty scene looks at the origin.

    """
    assert_at_start(viewport)


# ----------------------------------------------------------------------------------------------------------------------
def test_a_new_scene_goes_back_to_the_start(app, viewport):
    """
    Nothing is kept of the last scene. The transform layers a new scene has, and what
    is hidden, can not be seen, so they do not count.

    """
    viewport.navigation.frame(middle=[50, 60, 70], radius=5.0)
    viewport.navigation.look_along([1, 0, 0])
    app.new()
    assert_at_start(viewport)

    app.scene().add_item("bone").trait("default").set_visibility(False)
    viewport.reset_view()
    assert_at_start(viewport)


# ----------------------------------------------------------------------------------------------------------------------
def test_a_viewport_added_to_a_full_scene_sees_it(app):
    """
    What is already in the scene is framed.

    """
    add_bones(app)
    assert_sees_bones(app.add_viewport(canvas=offscreen.RenderCanvas(size=(160, 100))))


# ----------------------------------------------------------------------------------------------------------------------
def test_a_file_without_a_camera_is_seen_whole(app, tmp_path):
    """
    A file saved with no viewport has no camera, as one from before it was saved.

    """
    add_bones(app)
    path = tmp_path / "scene.sa"
    assert app.save(str(path))
    assert "camera" not in json.loads(path.read_text())

    app.new()
    viewport = app.add_viewport(canvas=offscreen.RenderCanvas(size=(160, 100)))
    assert app.open(str(path))
    assert_sees_bones(viewport)


# -- With one
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("orthographic", [False, True])
def test_the_camera_is_saved(app, viewport, tmp_path, orthographic):
    """
    Opening a file looks from where it was saved, and orbits round the same point,
    whatever the camera did in between. Moving it is not an unsaved change.

    """
    add_bones(app)
    navigation = viewport.navigation
    navigation.frame(middle=[10, 20, 30], radius=40.0, view_direction=(0.3, -0.5, -1.0))
    if orthographic:
        navigation.look_along([0, 1, 0])
    # -- Zooming in orthographic changes the size of the view but not the distance
    navigation.controller.zoom((0.5, 0.5), (0, 0, 160, 100))
    saved, centre = navigation.view(), navigation.centre()

    path = str(tmp_path / "scene.sa")
    assert app.save(path)
    navigation.orbit(across=50, down=20)
    navigation.set_orthographic(not orthographic)
    assert not app.is_dirty()

    app.new()
    assert app.open(path)
    assert not app.is_dirty()
    assert_same_view(navigation.view(), saved)
    assert navigation.centre() == pytest.approx(centre, abs=1e-3)

    # -- Another viewport sees the same, and so does the scene once it is drawn
    other = app.add_viewport(canvas=offscreen.RenderCanvas(size=(160, 100)))
    assert_same_view(other.navigation.view(), saved)
    viewport.canvas.draw()
    assert_same_view(navigation.view(), saved)


# ----------------------------------------------------------------------------------------------------------------------
def test_the_camera_is_kept_without_a_viewport(app, viewport, tmp_path):
    """
    A script which opens and saves a file leaves its camera alone.

    """
    viewport.navigation.frame(middle=[10, 20, 30], radius=40.0)
    first, second = tmp_path / "first.sa", tmp_path / "second.sa"
    assert app.save(str(first))
    app.remove_viewport(viewport)

    assert app.open(str(first)) and app.save(str(second))
    assert json.loads(second.read_text())["camera"] == json.loads(first.read_text())["camera"]


# ----------------------------------------------------------------------------------------------------------------------
def test_merging_leaves_the_camera(app, viewport, tmp_path):
    """
    Neither the viewport nor the scene takes the camera of a file which is merged.

    """
    add_bones(app)
    path = str(tmp_path / "scene.sa")
    assert app.save(path)

    app.new()
    viewport.navigation.frame(middle=[1, 2, 3], radius=4.0)
    before = viewport.navigation.view()
    assert app.open(path, merge=True)
    assert_same_view(viewport.navigation.view(), before)
    assert app.scene().camera_view() is None


# ----------------------------------------------------------------------------------------------------------------------
def test_saving_some_items_leaves_the_camera_out(app, viewport, tmp_path):
    """
    A file of only some items is seen whole when it is opened.

    """
    add_bones(app)
    path = tmp_path / "part.sa"
    assert app.save(str(path), save_only=app.scene().items_with_traits("bone"))
    assert "camera" not in json.loads(path.read_text())


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "change",
    [
        {"position": [0, 0]},
        {"position": [0, 0, float("nan")]},
        {"position": "abc"},
        {"rotation": [0, 0, 0, 0]},
        {"distance": 0},
        {"view_size": [10, -1]},
        {"depth": None},
        None,
    ],
)
def test_a_camera_which_can_not_be_used(app, viewport, tmp_path, change):
    """
    The file still opens and is seen whole, with a message.

    """
    add_bones(app)
    path = tmp_path / "scene.sa"
    assert app.save(str(path))
    data = json.loads(path.read_text())
    data["camera"] = {**data["camera"], **change} if change else [1, 2]
    path.write_text(json.dumps(data))

    messages = []
    app.translator_messages.connect(messages.extend)
    assert app.open(str(path))
    assert any("camera" in message for message in messages)
    assert_sees_bones(viewport)

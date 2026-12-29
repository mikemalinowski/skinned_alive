"""
Tests the tool which moves the camera to everything or to the selection, by where
things then are on the screen.
"""
import numpy as np
import pytest

gfx = pytest.importorskip("pygfx")
offscreen = pytest.importorskip("rendercanvas.offscreen")

import skinned_alive


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def viewport(app):
    """
    Gives a viewport on the scene of the app, which looks along an angle of its
    own.

    """
    viewport = app.add_viewport(canvas=offscreen.RenderCanvas(size=(160, 100)))
    viewport.camera.show_object((0, 0, 0, 1), view_dir=(0.3, -0.5, -1.0), up=(0, 1, 0))
    return viewport


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def items(app):
    """
    Gives a square mesh of ten units round x=100, moved there by its transform, a
    bone at x=200 and one which is hidden at x=5000.

    """
    scene = app.scene()
    mesh = scene.add_item("mesh")
    mesh.set_name("square")
    mesh.set_faces([[-5, -5, 0], [5, -5, 0], [5, 5, 0], [-5, 5, 0]], [[0, 1, 2, 3]])
    mesh.set_position([100, 0, 0])

    bone = scene.add_item("bone")
    bone.set_name("bone")
    bone.set_position([200, 0, 0])

    hidden = scene.add_item("bone")
    hidden.set_name("hidden")
    hidden.set_position([5000, 0, 0])
    hidden.trait("default").set_visibility(False)
    return {"mesh": mesh, "bone": bone, "hidden": hidden}


# ----------------------------------------------------------------------------------------------------------------------
def target(viewport):
    """
    Gives what the camera orbits round.

    Args:
        viewport: The viewport.

    Returns:
        The world position.

    """
    # -- pygfx gives it from the camera, unless a target was set by hand
    return np.asarray(viewport.camera.world.position) + viewport.controller.target


# ----------------------------------------------------------------------------------------------------------------------
def direction(viewport):
    """
    Gives the way the camera looks.

    Args:
        viewport: The viewport.

    Returns:
        A world space direction.

    """
    return np.asarray(viewport.camera.world.forward)


# ----------------------------------------------------------------------------------------------------------------------
def in_view(viewport, *points):
    """
    Says whether points are on the screen.

    Args:
        viewport: The viewport.
        *points: Their world positions.

    Returns:
        True if all of them are.

    """
    corners = np.array([[*point, 1.0] for point in points]) @ viewport.camera.camera_matrix.T
    return bool((np.abs(corners[:, :2] / corners[:, 3:]) <= 1.0).all() and (corners[:, 3] > 0).all())


# ----------------------------------------------------------------------------------------------------------------------
def test_focus_on_everything(app, viewport, items):
    """
    The key shows all that is drawn from the same angle. Neither what is hidden
    nor the origin, where there is nothing, is counted.

    """
    before = direction(viewport)
    assert app.handle_key("a")
    assert in_view(viewport, [95, -5, 0], [95, 5, 0], [200, 0, 0])
    assert direction(viewport) == pytest.approx(before, abs=1e-5)
    assert target(viewport)[0] == pytest.approx(147.5, abs=1.0)


# ----------------------------------------------------------------------------------------------------------------------
def test_focus_on_an_item(app, viewport, items):
    """
    A mesh is fitted to the view, and a bone is looked at from a distance which
    suits the scene.

    """
    before = direction(viewport)
    app.selection().select_items([items["mesh"]])
    assert app.handle_key("f")
    assert target(viewport) == pytest.approx([100, 0, 0], abs=0.01)
    assert in_view(viewport, [95, -5, 0], [105, 5, 0])
    assert not in_view(viewport, [200, 0, 0])

    app.selection().select_items([items["bone"]])
    app.handle_key("f")
    assert target(viewport) == pytest.approx([200, 0, 0], abs=0.01)
    distance = np.linalg.norm(np.asarray(viewport.camera.world.position) - [200, 0, 0])
    assert 10.0 < distance < 100.0
    assert direction(viewport) == pytest.approx(before, abs=1e-5)

    app.selection().select_items([items["mesh"], items["bone"]])
    app.handle_key("f")
    assert in_view(viewport, [95, -5, 0], [200, 0, 0])


# ----------------------------------------------------------------------------------------------------------------------
def test_focus_on_vertices(app, viewport, items):
    """
    The vertices are used when they were selected last, and otherwise the items
    which were.

    """
    app.selection().select("bones", [items["bone"]])
    app.selection().select("vertices", {items["mesh"]: [1, 2]})
    app.handle_key("f")
    assert target(viewport) == pytest.approx([105, 0, 0], abs=0.01)

    app.selection().select("vertices", {items["mesh"]: [3]})
    app.handle_key("f")
    assert target(viewport) == pytest.approx([95, 5, 0], abs=0.01)

    app.selection().clear("bones")
    app.selection().select("bones", [items["bone"]])
    app.handle_key("f")
    assert target(viewport) == pytest.approx([200, 0, 0], abs=0.01)


# ----------------------------------------------------------------------------------------------------------------------
def test_vertices_are_where_the_skin_puts_them(app, viewport, items):
    """
    A mesh which is deformed is looked at where it is drawn, and selecting its
    skin does the same.

    """
    scene = app.scene()
    skin = scene.add_item("skin")
    stack = scene.add_item("deformer_stack")
    items["mesh"].add_child(stack)
    stack.add_deformer(skin)
    skin.add_bone(items["bone"])
    skin.set_weights([[1.0]] * 4)
    items["bone"].set_position([200, 50, 0])

    app.selection().select("vertices", {items["mesh"]: [0, 2]})
    app.handle_key("f")
    assert target(viewport) == pytest.approx([100, 50, 0], abs=0.01)

    app.selection().clear()
    viewport.frame_points([[0, 0, 0]])
    app.selection().select_items([skin])
    app.handle_key("f")
    assert target(viewport) == pytest.approx([100, 50, 0], abs=0.01)


# ----------------------------------------------------------------------------------------------------------------------
def test_with_nothing_to_look_at(app, viewport, items):
    """
    With nothing selected everything is shown. The camera stays where it is for
    something which is nowhere, and in an empty scene, which starts at the origin.

    """
    app.handle_key("f")
    everything = target(viewport)
    assert everything[0] == pytest.approx(147.5, abs=1.0)

    app.selection().select_items([app.scene().add_item("material")])
    app.handle_key("f")
    assert target(viewport) == pytest.approx(everything)

    app.new()
    viewport.navigation.frame(middle=[1, 2, 3], radius=5.0)
    app.handle_key("f")
    app.handle_key("a")
    assert target(viewport) == pytest.approx([1, 2, 3], abs=1e-3)


# ----------------------------------------------------------------------------------------------------------------------
def test_without_a_viewport(app):
    """
    The keys do nothing without a viewport, and do not fail.

    """
    assert app.active_viewport() is None
    assert app.handle_key("a")
    assert app.handle_key("f")


# ----------------------------------------------------------------------------------------------------------------------
def test_the_buttons(app, viewport, items):
    """
    The tool gives a button for everything and one for the selection, each of
    which says its key.

    """
    QtWidgets = pytest.importorskip("Qt.QtWidgets")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    app.selection().select_items([items["bone"]])
    widget = app.tool("view_focus").ui()
    all_button, selection_button = widget.widgets()
    for button, key, wanted in ((selection_button, "f", 200.0), (all_button, "a", 147.5)):
        assert f"({key.upper()})" in button.toolTip() or f"({key})" in button.toolTip()
        assert not button.icon().isNull()
        button.click()
        assert target(viewport)[0] == pytest.approx(wanted, abs=1.0)
    widget.deleteLater()

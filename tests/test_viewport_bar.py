"""
Tests for the bar over the viewport, and for the widgets drawables give it.
"""
import numpy as np
import pytest
from Qt import QtCore, QtTest, QtWidgets
from rendercanvas.offscreen import RenderCanvas

import skinned_alive
from skinned_alive import preferences
from skinned_alive import resources
from skinned_alive.extensions.drawables.base import DrawableFactory
from skinned_alive.testing import add_to_stack
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme
from skinned_alive.ui.widgets.viewport_bar import SETTINGS_PREFERENCE, ViewportBar

STUDIO_DRAWABLES = """
from Qt import QtWidgets

import skinned_alive


class HeightSurface(skinned_alive.Drawable):
    identifier = "mesh.height"
    label = "Height"
    slot = "mesh.surface"
    default = False
    required_drawables = ["mesh"]


class BrokenDraw(skinned_alive.Drawable):
    identifier = "broken"
    slot = None
    required_traits = ["mesh"]

    @classmethod
    def ui(cls, viewport):
        raise RuntimeError("broken on purpose")
"""


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def qt_application():
    """
    Gives the QApplication, which widgets need.

    """
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def viewport(app):
    """
    Gives a viewport of the app, which draws into memory.

    """
    return app.add_viewport(canvas=RenderCanvas(size=(200, 200)))


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def bar(viewport, qt_application):
    """
    Gives a bar for the viewport, whose scene is empty, with no settings remembered.

    """
    preferences.set_preference(preference_id=SETTINGS_PREFERENCE, value={})
    widget = ViewportBar(viewport=viewport)
    widget.show()
    yield widget
    widget.close()
    widget.deleteLater()
    process(qt_application)


# ----------------------------------------------------------------------------------------------------------------------
def process(qt_application):
    """
    Lets Qt run its timers, and deletes the widgets which are waiting for it.

    Args:
        qt_application: The QApplication.

    """
    qt_application.processEvents()
    qt_application.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    qt_application.processEvents()


# ----------------------------------------------------------------------------------------------------------------------
def add_mesh(app, name="mesh"):
    """
    Adds a square which faces the camera.

    Args:
        app: The App.
        name: The name of the item.

    Returns:
        The mesh item.

    """
    item = app.scene().add_item("mesh")
    item.set_name(name)
    item.set_faces(
        [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
        [
            [0, 1, 2, 3],
        ],
    )
    return item


# ----------------------------------------------------------------------------------------------------------------------
def drag(button, pixels):
    """
    Drags a button to the right with the left mouse button.

    Args:
        button: The button.
        pixels: How far to drag it, or to the left when negative.

    """
    start = button.rect().center()
    end = start + QtCore.QPoint(pixels, 0)
    QtTest.QTest.mousePress(button, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, start)
    QtTest.QTest.mouseMove(button, end)
    QtTest.QTest.mouseRelease(button, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, end)


# ----------------------------------------------------------------------------------------------------------------------
def test_only_what_could_be_drawn_is_shown(app, viewport, bar, qt_application):
    """
    An empty scene has an empty bar. Things show up with the first item they are
    for, and go with the last. A bone is not a transform to the bar.

    """
    def shown():
        """
        Lets the bar catch up with the scene.

        Returns:
            The identifiers of the drawables with a widget.

        """
        viewport.sync()
        process(qt_application)
        return list(bar.widgets())

    assert shown() == []

    bone = app.scene().add_item(["bone"])
    assert shown() == ["bone"]

    add_mesh(app)
    assert shown() == ["mesh", "mesh.polygon_edges", "mesh.vertices", "bone"]
    assert [len(container.widgets()) for container in bar.containers()] == [3, 2, 1]

    app.scene().add_item(["transform"])
    assert shown()[-1] == "transform"

    # -- Hidden is not gone, but deleted is
    bone.set_visibility(False)
    assert "bone" in shown()
    bone.delete()
    assert "bone" not in shown()

    app.new()
    assert shown() == []


# ----------------------------------------------------------------------------------------------------------------------
def test_a_button_stays_when_it_switches_its_drawable_off(app, viewport, bar, qt_application):
    """
    Switching vertices off leaves no drawable for them, but the same button is
    still there to switch them on.

    """
    mesh = add_mesh(app)
    viewport.sync()
    process(qt_application)
    button = bar.widgets()["mesh.vertices"]

    QtTest.QTest.mouseClick(button, QtCore.Qt.LeftButton)
    viewport.sync()
    process(qt_application)
    assert viewport.drawable(item=mesh, identifier="mesh.vertices") is None
    assert bar.widgets()["mesh.vertices"] is button
    assert "off" in button.toolTip()

    QtTest.QTest.mouseClick(button, QtCore.Qt.LeftButton)
    viewport.sync()
    assert viewport.drawable(item=mesh, identifier="mesh.vertices") is not None


# ----------------------------------------------------------------------------------------------------------------------
def test_the_button_for_vertices_over_the_limit(app, viewport, bar, qt_application):
    """
    It is next to that of the vertices once a mesh has a skin, and switches the marks
    on and off.

    """
    mesh, bone, skin = add_mesh(app), app.scene().add_item(["bone"]), app.scene().add_item("skin")
    add_to_stack(mesh=mesh, deformer=skin)
    skin.trait("skin").add_bone(bone)
    skin.trait("skin").set_weights([[1.0]] * 4)
    viewport.sync()
    process(qt_application)

    shown = list(bar.widgets())
    assert shown.index("mesh.bones_per_vertex") == shown.index("mesh.vertices") + 1
    button = bar.widgets()["mesh.bones_per_vertex"]
    assert not button.isChecked()
    for state in (True, False):
        QtTest.QTest.mouseClick(button, QtCore.Qt.LeftButton)
        viewport.sync()
        process(qt_application)
        assert button.isChecked() is state
        assert (viewport.drawable(item=mesh, identifier="mesh.bones_per_vertex") is not None) is state


# ----------------------------------------------------------------------------------------------------------------------
def test_the_grid_button(app, viewport, bar, qt_application):
    """
    It is there in an empty scene, shows and hides the grid, and is remembered. The
    preferences of the grid do not bring back a hidden one.

    """
    grid = viewport.ground_grid
    assert bar.grid_button.isVisible()
    assert bar.grid_button.isChecked() and grid.visible

    QtTest.QTest.mouseClick(bar.grid_button, QtCore.Qt.LeftButton)
    assert not bar.grid_button.isChecked() and not grid.visible
    preferences.set_preference("viewport.grid.opacity", 0.5)
    assert not grid.visible

    # -- It stays at the end when there is something to draw
    add_mesh(app)
    viewport.sync()
    process(qt_application)
    assert all(bar.grid_button.parentWidget().x() > container.x() for container in bar.containers())

    bar.save()
    other = app.add_viewport(canvas=RenderCanvas(size=(200, 200)))
    other_bar = ViewportBar(viewport=other)
    assert not other.ground_grid.visible
    assert not other_bar.grid_button.isChecked()
    other_bar.deleteLater()

    QtTest.QTest.mouseClick(bar.grid_button, QtCore.Qt.LeftButton)
    assert bar.grid_button.isChecked() and grid.visible
    process(qt_application)


# ----------------------------------------------------------------------------------------------------------------------
def test_dragging_sets_the_opacity(app, viewport, bar, qt_application):
    """
    A drag changes the opacity of what is drawn, and switches on what was off.

    """
    mesh = add_mesh(app)
    viewport.sync()
    process(qt_application)
    button = bar.widgets()["mesh.polygon_edges"]
    assert not button.is_on()

    drag(button, pixels=-40)
    viewport.sync()
    assert button.is_on()
    edges = viewport.drawable(item=mesh, identifier="mesh.polygon_edges")
    assert edges.material.opacity == pytest.approx(0.6)

    # -- One made later is drawn the same way
    other = add_mesh(app, name="other")
    viewport.sync()
    edges = viewport.drawable(item=other, identifier="mesh.polygon_edges")
    assert edges.material.opacity == pytest.approx(0.6)


# ----------------------------------------------------------------------------------------------------------------------
def test_bones_and_transforms_are_separate(app, viewport, bar, qt_application):
    """
    Bones and other transforms are switched and faded on their own.

    """
    bone = app.scene().add_item(["bone"])
    transform = app.scene().add_item(["transform"])
    viewport.sync()
    process(qt_application)

    bar.widgets()["bone"].opacity_button.set_value(0.5)
    bar.widgets()["transform"].click_event()
    viewport.sync()
    bone_draw = viewport.drawable(item=bone, identifier="bone")
    axes = viewport.drawable(item=transform, identifier="transform").axes
    assert (bone_draw.holder.visible, bone_draw.draw_style.ball.material.opacity) == (True, 0.5)
    assert (axes.visible, axes.material.opacity) == (False, 1.0)

    bar.widgets()["bone"].opacity_button.click_event()
    bar.widgets()["transform"].click_event()
    viewport.sync()
    assert not bone_draw.holder.visible
    assert axes.visible


# ----------------------------------------------------------------------------------------------------------------------
def test_opacity_changes_the_picture_and_not_picking(app, viewport):
    """
    Half opaque points are drawn fainter, and a click still finds them.

    """
    preferences.set_preference("viewport.vertices.colour", [0, 1, 0, 1])
    add_mesh(app)
    settings = viewport.display_settings
    settings.set(key="mesh.surface", value=None)
    viewport.frame_all()

    def greenest():
        """
        Draws a frame.

        Returns:
            How green the greenest pixel is.

        """
        image = np.asarray(viewport.canvas.draw()).astype(int)
        return int((image[..., 1] - image[..., 0]).max())

    def picked():
        """
        Looks for the points in the last frame.

        Returns:
            True if a pick anywhere found one.

        """
        found = (
            viewport.renderer.get_pick_info((x, y))["world_object"]
            for x in range(0, 200, 4)
            for y in range(0, 200, 4)
        )
        return any(
            viewport.drawable_for_world_object(world_object).identifier == "mesh.vertices"
            for world_object in found
            if viewport.drawable_for_world_object(world_object) is not None
        )

    full = greenest()
    assert picked()
    settings.set(key="mesh.vertices.opacity", value=0.5)
    half = greenest()
    assert 0 < half < full
    assert picked()

    settings.set(key="mesh.vertices", value=False)
    assert greenest() < half
    assert not picked()


# ----------------------------------------------------------------------------------------------------------------------
def test_the_surface_buttons(app, viewport, bar, qt_application, tmp_path, monkeypatch):
    """
    A mesh can be shown with and without its textures. A plugin which fills the
    slot has a button without a change to the mesh, and one whose widget fails is
    left out. The buttons have a border of their own, beside the one of the mesh.

    """
    add_mesh(app)
    viewport.sync()
    process(qt_application)
    assert bar.widgets()["mesh"].labels() == ["mesh.shaded", "mesh.shaded_textured", "mesh.wireframe"]

    (tmp_path / "studio_drawables.py").write_text(STUDIO_DRAWABLES, encoding="utf-8")
    monkeypatch.setenv(skinned_alive.constants.PLUGIN_ENVVAR, str(tmp_path))
    monkeypatch.setattr(DrawableFactory, "instance", None)
    viewport.refresh()
    viewport.sync()
    process(qt_application)

    assert "broken" not in bar.widgets()
    surfaces = bar.widgets()["mesh"]
    assert surfaces.labels() == ["mesh.shaded", "mesh.shaded_textured", "mesh.wireframe", "mesh.height"]
    assert bar.containers()[0] is surfaces
    assert surfaces not in bar.containers()[1].widgets()
    assert bar.widgets()["mesh.vertices"] in bar.containers()[1].widgets()

    def checked():
        """
        Gives the buttons which are checked.

        Returns:
            The identifiers of their surfaces.

        """
        return [
            label
            for label in surfaces.labels()
            if surfaces.widget_by_label(label).isChecked()
        ]

    assert checked() == ["mesh.shaded"]
    button = surfaces.widget_by_label("mesh.height")
    assert button.toolTip().startswith("Height")
    button.click()
    assert viewport.display_settings.get(key="mesh.surface") == "mesh.height"
    assert checked() == ["mesh.height"]

    # -- There is always one, so a click on it again changes nothing
    button.click()
    assert checked() == ["mesh.height"]

    # -- However it is changed, the buttons keep up
    viewport.display_settings.set(key="mesh.surface", value="mesh.shaded")
    assert checked() == ["mesh.shaded"]
    viewport.display_settings.set(key="mesh.surface", value=None)
    assert checked() == []
    assert viewport.display_settings.get(key="mesh.surface") is None

    # -- Filling the bar again leaves nothing of the old one behind
    viewport.display_settings.set(key="mesh.surface", value="mesh.height")
    bar.refresh()
    process(qt_application)
    assert bar.widgets()["mesh"] is not surfaces
    assert len(bar.containers()) == 2
    assert bar.widgets()["mesh"].widget_by_label("mesh.height").isChecked()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_surface_which_can_not_be_used_is_not_forgotten(app, viewport, bar, qt_application):
    """
    With no skin left the buttons are gone and meshes are shaded, but bone colours
    are still what was asked for, so they come back with the skin.

    """
    viewport.display_settings.set(key="mesh.surface", value="mesh.bone_colours")
    add_mesh(app)
    viewport.sync()
    process(qt_application)
    assert viewport.active_drawable(slot="mesh.surface") == "mesh.shaded"
    assert viewport.display_settings.get(key="mesh.surface") == "mesh.bone_colours"


# ----------------------------------------------------------------------------------------------------------------------
def test_settings_are_remembered(app, viewport, bar, qt_application):
    """
    The next bar starts with the settings of the last. What was set for one item,
    or can not be saved, is left out.

    """
    mesh = add_mesh(app)
    settings = viewport.display_settings
    settings.set(key="bone.opacity", value=0.25)
    settings.set(key="mesh.edges", value="mesh.polygon_edges")
    settings.set(key="mesh.surface", value=None, item=mesh)
    settings.set(key="focused", value=mesh)

    # -- It waits for a pause, so a drag is saved once
    assert preferences.get_preference(preference_id=SETTINGS_PREFERENCE) == {}
    QtTest.QTest.qWait(ViewportBar.SAVE_DELAY + 200)
    expected = {"bone.opacity": 0.25, "mesh.edges": "mesh.polygon_edges"}
    assert preferences.get_preference(preference_id=SETTINGS_PREFERENCE) == expected

    other = app.add_viewport(canvas=RenderCanvas(size=(200, 200)))
    other_bar = ViewportBar(viewport=other)
    assert other.display_settings.values() == expected
    other_bar.deleteLater()
    process(qt_application)


# ----------------------------------------------------------------------------------------------------------------------
def test_the_bar_lets_go_of_the_viewport(app, viewport, qt_application):
    """
    Nothing of a bar is left on the signals of the viewport once it is deleted.

    """
    add_mesh(app)
    app.scene().add_item(["bone"])
    viewport.sync()
    signals = (viewport.display_settings.changed, viewport.available_drawables_changed)
    before = [len(signal._callables) for signal in signals]

    bar = ViewportBar(viewport=viewport)
    for _ in range(3):
        bar.refresh()
        process(qt_application)
    assert len(bar.widgets()) == 4
    assert len(signals[0]._callables) == before[0] + 8

    bar.deleteLater()
    process(qt_application)
    assert [len(signal._callables) for signal in signals] == before


# ----------------------------------------------------------------------------------------------------------------------
def test_the_window_opens_in_the_mode_it_was_closed_in(qt_application):
    """
    The surface, the projection and the domain are those of the last window. A domain
    which is gone gives the first one.

    """
    first = skinned_alive.SkinnedAliveWidget()
    assert not first.viewport.navigation.is_orthographic()
    domains = list(first.domain_bar.buttons())
    assert first.domain_bar.active() == domains[0]
    first.viewport.display_settings.set(key="mesh.surface", value="mesh.wireframe")
    first.viewport.navigation.set_orthographic(True)
    first.domain_bar.set_active(identifier=domains[-1])
    first.save_layout()

    second = skinned_alive.SkinnedAliveWidget()
    assert second.viewport.display_settings.get(key="mesh.surface") == "mesh.wireframe"
    assert second.viewport.navigation.is_orthographic()
    assert second.domain_bar.active() == domains[-1]
    second.viewport.navigation.set_orthographic(False)
    second.save_layout()

    preferences.set_preference("ui.domain", "gone")
    third = skinned_alive.SkinnedAliveWidget()
    assert not third.viewport.navigation.is_orthographic()
    assert third.domain_bar.active() == domains[0]
    for widget in (first, second, third):
        widget.close()
        widget.deleteLater()
    process(qt_application)


# ----------------------------------------------------------------------------------------------------------------------
def test_the_window_has_the_bar(qt_application):
    """
    The bar is in the top row of the window, for its viewport.

    """
    widget = skinned_alive.SkinnedAliveWidget()
    assert widget.viewport_bar.parentWidget() is widget.top_row
    assert not widget.top_row.findChildren(library.OpacityButton)

    widget.app.scene().add_item(["bone"])
    widget.viewport.sync()
    process(qt_application)
    assert list(widget.viewport_bar.widgets()) == ["bone"]
    widget.app.close()
    widget.deleteLater()
    process(qt_application)


# ----------------------------------------------------------------------------------------------------------------------
def test_buttons_have_a_body(qt_application):
    """
    A button which can be dragged is a little lighter than what is behind it, even
    while it is off, and an alpha is not filled until the mouse is on it.

    """
    blue = theme.VIEWPORT_CONTENT
    opacity = library.OpacityButton(label="Bones", icon_path=resources.icon("bone"), colour=blue)
    opacity.set_on(False)
    alpha = library.AlphaButton(value=1.0, colour=blue)

    for button in (opacity, alpha):
        assert button.grab().toImage().pixelColor(4, button.height() // 2) == theme.BUTTON
        button.deleteLater()

    assert theme.PANEL.lightness() < theme.BUTTON.lightness() < theme.PANEL.lightness() + 20

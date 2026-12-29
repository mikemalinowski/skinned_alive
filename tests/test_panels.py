"""
The panels which come with the application, each against a small scene. The
panels are used through their widgets, as a user would.
"""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from Qt import QtCore, QtGui, QtTest, QtWidgets

import skinned_alive
from skinned_alive.extensions.panels.base import panel_factory
from skinned_alive.testing import add_to_stack, check_undo
from skinned_alive.ui.widgets import library


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def qt_application():
    """
    Gives the QApplication, creating one if there is none.

    """
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ----------------------------------------------------------------------------------------------------------------------
def process_events():
    """
    Lets Qt do what is waiting, deleting widgets included.

    """
    for _ in range(3):
        QtWidgets.QApplication.processEvents()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def layers(app):
    """
    Gives a transform stack in the scene of the app, with the layers "pose" and
    "fix" and an alpha of 0.5 on "pose". A bone has a layer of its own, "Layer 1".

    """
    scene = app.scene()
    with skinned_alive.undo_suspended():
        stack = scene.add_item("transform_stack")
        stack.add_layer("pose")
        stack.add_layer("fix")
        stack.set_layer_alpha("pose", 0.5)
        stack.set_active_layer("pose")
        bone = scene.add_item("bone")
        bone.set_position([2.0, 0.0, 0.0], layer_name="pose")
        bone.add_layer("Layer 1")
    skinned_alive.undo_stack().clear()
    return stack


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def create_panel(app, qt_application):
    """
    Gives a function which opens a panel on the scene of the app.

    """
    panels = []

    def create(identifier):
        """
        Makes and shows a panel.

        Args:
            identifier: The identifier of the panel.

        Returns:
            The panel.

        """
        panel = panel_factory().request(identifier)(application=app)
        panel.resize(290, 300)
        panel.show()
        process_events()
        panels.append(panel)
        return panel

    yield create
    for panel in panels:
        panel.deleteLater()
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def panel(layers, create_panel):
    """
    Gives a Transform Layers panel showing the stack above.

    """
    return create_panel("transform_layers")


# ----------------------------------------------------------------------------------------------------------------------
def shown(panel):
    """
    Gives what a Transform Layers panel shows, once it is up to date.

    Args:
        panel: The panel.

    Returns:
        The names from the top, the active one, and the alphas by name.

    """
    process_events()
    rows = panel._list.rows()
    return rows, panel._list.active(), {
        name: round(panel._list.row_widgets(name)[0].value(), 3)
        for name in rows[:-1]
    }


# ----------------------------------------------------------------------------------------------------------------------
def drag(button, pixels, finish=True):
    """
    Drags a button to the right.

    Args:
        button: The DragButton.
        pixels: How far, where one pixel is 0.01. Negative goes left.
        finish: False to leave the mouse button down.

    """
    start = QtCore.QPointF(10.0, 9.0)
    QtTest.QTest.mousePress(button, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, start.toPoint())
    for amount in (0.5, 0.8, 1.0):
        position = start + QtCore.QPointF(pixels * amount, 0.0)
        QtWidgets.QApplication.sendEvent(
            button,
            QtGui.QMouseEvent(
                QtCore.QEvent.MouseMove,
                position,
                button.mapToGlobal(position),
                QtCore.Qt.NoButton,
                QtCore.Qt.LeftButton,
                QtCore.Qt.NoModifier,
            ),
        )
        process_events()
    if finish:
        QtTest.QTest.mouseRelease(button, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, position.toPoint())


# -- Transform Layers: what it shows
# ----------------------------------------------------------------------------------------------------------------------
def test_transform_layers_shows_the_stack(panel, layers):
    """
    The highest layer is at the top, and the base layer at the bottom under
    another label. Changes made by a script show, as do undoing them.

    """
    before = (["fix", "pose", "base"], "pose", {"fix": 1.0, "pose": 0.5})
    assert shown(panel) == before
    assert panel._list._row("base")._label == "Bind Transform"

    with skinned_alive.undo_chunk("From a script"):
        layers.add_layer("top")
        layers.rename_layer("fix", "tidy")
        layers.set_layer_index("tidy", 0)
        layers.set_layer_alpha("pose", 0.25)
        layers.set_active_layer(None)
    assert shown(panel) == (["top", "pose", "tidy", "base"], "base", {"top": 1.0, "pose": 0.25, "tidy": 1.0})

    skinned_alive.undo()
    assert shown(panel) == before


# ----------------------------------------------------------------------------------------------------------------------
def test_transform_layers_with_no_stack(app, create_panel):
    """
    It offers to create one, as one step, and follows the stack being removed.

    """
    panel = create_panel("transform_layers")
    assert panel._pages.currentIndex() == 0

    panel._create_button.click()
    assert skinned_alive.undo_stack().undo_labels == ["Create transform stack"]
    assert shown(panel) == (["base"], "base", {})

    for action, page in (
        (skinned_alive.undo, 0),
        (skinned_alive.redo, 1),
        (lambda: app.scene().remove_item(app.scene().items_with_traits("transform_stack")[0]), 0),
    ):
        action()
        process_events()
        assert panel._pages.currentIndex() == page


# ----------------------------------------------------------------------------------------------------------------------
def test_transform_layers_follows_the_scene(app, panel, layers, tmp_path):
    """
    A new scene is shown, one opened from a file too, and nothing from the scene
    before is listened to. A file which is merged shows its layers.

    """
    path = str(tmp_path / "layers.sa")
    assert app.save(path)
    count = len(panel._connections)

    app.new()
    process_events()
    assert shown(panel) == (["Offset", "base"], "Offset", {"Offset": 1.0})
    layers.add_layer("old")
    process_events()
    assert panel._list.rows() == ["Offset", "base"]

    expected = (["fix", "pose", "Offset", "base"], "Offset", {"fix": 1.0, "pose": 0.5, "Offset": 1.0})
    assert app.open(path, merge=True)
    assert shown(panel) == expected

    # -- Opened, it is as it was saved
    assert app.open(path)
    assert shown(panel) == (["fix", "pose", "base"], "pose", {"fix": 1.0, "pose": 0.5})
    assert len(panel._connections) == count


# ----------------------------------------------------------------------------------------------------------------------
def test_a_closed_panel_lets_go_of_the_scene(app, layers, qt_application):
    """
    Nothing is left connected once the panel is gone.

    """
    signals = [
        app.scene_changed,
        app.scene().item_added,
        app.scene().item_removed,
    ]
    counts = [
        len(signal._callables)
        for signal in signals
    ]
    panel = panel_factory().request("transform_layers")(application=app)
    assert [len(signal._callables) for signal in signals] == [count + 1 for count in counts]

    panel.deleteLater()
    process_events()
    assert [len(signal._callables) for signal in signals] == counts
    layers.add_layer("later")
    app.scene().add_item("bone")
    app.new()


# -- Transform Layers: what can be done
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (
            lambda panel: panel._list._add_button.click(),
            (["Layer 2", "fix", "pose", "base"], "Layer 2", {"Layer 2": 1.0, "fix": 1.0, "pose": 0.5}),
        ),
        (
            lambda panel: panel._list._remove_button.click(),
            (["fix", "base"], "base", {"fix": 1.0}),
        ),
        (
            lambda panel: panel._list.renamed.emit("pose", "arm"),
            (["fix", "arm", "base"], "arm", {"fix": 1.0, "arm": 0.5}),
        ),
        (
            lambda panel: panel._list._up_button.click(),
            (["pose", "fix", "base"], "pose", {"fix": 1.0, "pose": 0.5}),
        ),
        (
            lambda panel: panel._list.moved.emit("fix", 1),
            (["pose", "fix", "base"], "pose", {"fix": 1.0, "pose": 0.5}),
        ),
        (
            lambda panel: panel._list.activated.emit("fix"),
            (["fix", "pose", "base"], "fix", {"fix": 1.0, "pose": 0.5}),
        ),
        (
            lambda panel: panel._list.activated.emit("base"),
            (["fix", "pose", "base"], "base", {"fix": 1.0, "pose": 0.5}),
        ),
        (
            lambda panel: drag(panel._alpha_button("pose"), pixels=30),
            (["fix", "pose", "base"], "pose", {"fix": 1.0, "pose": 0.8}),
        ),
        (
            lambda panel: panel._alpha_button("pose").click_event(),
            (["fix", "pose", "base"], "pose", {"fix": 1.0, "pose": 0.0}),
        ),
    ],
    ids=["add", "remove", "rename", "up", "drag down", "active", "base active", "alpha", "mute"],
)
def test_transform_layers_changes(app, panel, layers, change, expected):
    """
    Everything which can be done is one undo step, and undoing and redoing it
    puts back the stack, the transforms and what is shown.

    """
    before = shown(panel)
    items = app.scene().all_items()
    assert check_undo(lambda: change(panel), *items) == 1
    assert shown(panel) == expected

    skinned_alive.undo()
    assert shown(panel) == before


# ----------------------------------------------------------------------------------------------------------------------
def right_click(panel, name):
    """
    Right-clicks a layer of a Transform Layers panel.

    Args:
        panel: The panel.
        name: The name of the layer.

    Returns:
        The entries of the menu which opens, by what they say.

    """
    row = panel._list._row(name)
    place = QtCore.QPoint(40, 10)
    event = QtGui.QContextMenuEvent(QtGui.QContextMenuEvent.Mouse, place, row.mapToGlobal(place))
    QtWidgets.QApplication.sendEvent(row, event)
    return {
        action.text(): action
        for menu in panel.window().findChildren(library.ContextMenu)
        for action in menu.actions()
    }


# ----------------------------------------------------------------------------------------------------------------------
def test_resetting_a_transform_layer(app, panel, layers):
    """
    Every transform goes back to the identity on that layer and on no other, as one undo
    step. The base layer has no menu.

    """
    first = app.scene().items_with_traits("bone")[0]
    with skinned_alive.undo_suspended():
        second = app.scene().add_item("transform")
        for item in (first, second):
            for layer_name in ("base", "pose", "fix"):
                item.set_position([1.0, 2.0, 3.0], layer_name=layer_name)
                item.set_euler_rotation([10.0, 20.0, 30.0], layer_name=layer_name)
                item.set_scale([2.0, 2.0, 2.0], layer_name=layer_name)
    identity = skinned_alive.lib.Matrix4()
    kept = first.matrix("base")
    assert right_click(panel, name="base") == {}
    with pytest.raises(KeyError):
        layers.reset_layer("base")

    # -- One which is not active
    actions = right_click(panel, name="fix")
    assert list(actions) == ["Reset Transforms"]
    assert check_undo(actions["Reset Transforms"].trigger, first, second) == 1
    for item in (first, second):
        assert item.matrix("fix").is_close(identity)
        assert item.matrix("pose").is_close(kept)
        assert item.matrix("base").is_close(kept)
    assert not panel._message.isVisible()


# ----------------------------------------------------------------------------------------------------------------------
def test_resetting_leaves_what_is_driven(app, panel, layers):
    """
    A value which something drives stays, the others are reset, and the panel says so.

    """
    bone = app.scene().items_with_traits("bone")[0]
    with skinned_alive.undo_suspended():
        driver = app.scene().add_item("transform")
        driver.set_position([5.0, 0.0, 0.0], layer_name="base")
        bone.set_scale([2.0, 2.0, 2.0], layer_name="pose")
        driver.trait("transform").parameter("position").connect(
            connect_to=bone.trait("transform").parameter("layer.pose.position"),
        )
    panel._on_reset(name="pose")
    assert list(bone.get_position("pose")) == [5.0, 0.0, 0.0]
    assert list(bone.get_scale("pose")) == [1.0, 1.0, 1.0]
    assert "drives" in panel._message.text()
    assert panel._message.isVisible()


# ----------------------------------------------------------------------------------------------------------------------
def test_adding_a_layer_lets_it_be_named(panel, layers):
    """
    The name of the new row can be typed at once.

    """
    panel._list._add_button.click()
    row = panel._list._row("Layer 2")
    assert row.is_editing()

    # -- The field fills the space for the name, once the row has its place
    process_events()
    assert row._editor.width() > 120
    assert row._editor.geometry().right() < row.widgets()[0].x()

    QtTest.QTest.keyClicks(row._editor, "Lid")
    QtTest.QTest.keyClick(row._editor, QtCore.Qt.Key_Return)
    assert layers.layers() == ["pose", "fix", "Lid"]
    assert shown(panel)[1] == "Lid"


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["fix", "base", "Layer 1"])
def test_a_refused_name(panel, layers, name):
    """
    The panel says why, the layer keeps its name, and the next change takes the
    message away.

    """
    panel._list.renamed.emit("pose", name)
    assert name in panel._message.text()
    assert not panel._message.isHidden()
    assert shown(panel)[0] == ["fix", "pose", "base"]
    assert not skinned_alive.undo_stack().can_undo

    panel._list.activated.emit("fix")
    assert panel._message.isHidden()


# ----------------------------------------------------------------------------------------------------------------------
def test_dragging_an_alpha(panel, layers):
    """
    The scene follows during the drag, with nothing recorded until its end. A
    drag back to where it began records nothing.

    """
    button = panel._alpha_button("pose")
    drag(button, pixels=20, finish=False)
    assert layers.get_layer_alpha("pose") == pytest.approx(0.7)
    assert panel._alpha_button("pose") is button
    assert not skinned_alive.undo_stack().can_undo

    drag(button, pixels=-20, finish=True)
    assert layers.get_layer_alpha("pose") == pytest.approx(0.5)


# ----------------------------------------------------------------------------------------------------------------------
def test_removing_a_layer_during_a_drag(panel, layers):
    """
    A script can remove the layer whose alpha is being dragged.

    """
    button = panel._alpha_button("pose")
    drag(button, pixels=20, finish=False)
    layers.remove_layer("pose")
    button.previewed.emit(0.9)
    button.committed.emit(0.5, 0.9)
    assert shown(panel)[0] == ["fix", "base"]


# ----------------------------------------------------------------------------------------------------------------------
def test_muting_a_layer(panel, layers):
    """
    A click brings back the alpha from before it was muted, also after the
    layer was renamed, or was muted by dragging it to 0.

    """
    panel._alpha_button("pose").click_event()
    assert layers.get_layer_alpha("pose") == 0.0
    panel._list.renamed.emit("pose", "arm")
    panel._alpha_button("arm").click_event()
    assert layers.get_layer_alpha("arm") == 0.5

    drag(panel._alpha_button("arm"), pixels=-90)
    assert layers.get_layer_alpha("arm") == 0.0
    process_events()
    panel._alpha_button("arm").click_event()
    assert layers.get_layer_alpha("arm") == 0.5


# ----------------------------------------------------------------------------------------------------------------------
def test_an_alpha_which_is_driven(panel, layers):
    """
    It is shown but can not be changed, as setting it would raise.

    """
    trait = layers.trait("transform_stack")
    trait.parameter("layer.fix.alpha").connect(connect_to=trait.parameter("layer.pose.alpha"))
    layers.set_layer_alpha("fix", 0.3)
    assert shown(panel)[2] == {"fix": 0.3, "pose": 0.3}
    assert not panel._alpha_button("pose").isEnabled()
    assert panel._alpha_button("fix").isEnabled()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def skins(app):
    """
    Gives two skins in the scene of the app, on the meshes "body" and "head" of
    four vertices each. The bones are "root", with "arm" and "Hand" below it, and
    "spare", which no skin uses.

    On the body, root moves every vertex. On the head, root moves the first two
    and arm the others. The body has the layers "fix" and "polish", and the head
    only "fix". Nothing is selected.

    """
    scene = app.scene()
    with skinned_alive.undo_suspended():
        bones = {}
        for name, parent in (("root", None), ("arm", "root"), ("Hand", "root"), ("spare", None)):
            bones[name] = scene.add_item("bone")
            bones[name].set_name(name)
            if parent:
                bones[parent].add_child(bones[name])

        made = []
        for name, weights in (
            ("body", [[1.0, 0.0]] * 4),
            ("head", [[1.0, 0.0]] * 2 + [[0.0, 1.0]] * 2),
        ):
            mesh = scene.add_item("mesh")
            mesh.set_name(name)
            for index in range(4):
                mesh.add_vertex(position=[float(index), 0.0, 0.0])
            item = scene.add_item("skin")
            item.set_name(f"{name}_skin")
            add_to_stack(mesh=mesh, deformer=item)
            item.add_bone(bones["root"])
            item.add_bone(bones["arm"])
            item.set_weights(weights)
            item.add_layer("fix", "override")
            made.append(item.trait("skin"))
        made[0].add_layer("polish", "transparent")
    skinned_alive.undo_stack().clear()
    return made


# ----------------------------------------------------------------------------------------------------------------------
def mesh_of(skin):
    """
    Gives the mesh of a skin.

    Args:
        skin: The skin trait.

    Returns:
        The mesh item.

    """
    return skin.item().trait("deformer").mesh()


# ----------------------------------------------------------------------------------------------------------------------
def bone_named(app, name):
    """
    Finds a bone in the scene of the app.

    Args:
        app: The app.
        name: The name of the bone.

    Returns:
        The bone.

    """
    return next(
        bone
        for bone in app.scene().all_with_trait("bone")
        if bone.name() == name
    )


# ----------------------------------------------------------------------------------------------------------------------
def shown_bones(panel):
    """
    Gives what a Bone List shows, once it is up to date.

    Args:
        panel: The panel.

    Returns:
        The (name, count) of each row, from the top.

    """
    panel._refresh()
    process_events()
    return [
        (row.name, row.count)
        for row in panel._model.rows()
    ]


# ----------------------------------------------------------------------------------------------------------------------
def click_bone(panel, name, column, modifiers=QtCore.Qt.NoModifier):
    """
    Clicks a cell of a Bone List.

    Args:
        panel: The panel.
        name: The name of the bone.
        column: The column.
        modifiers: The keys held.

    """
    row = [row.name for row in panel._model.rows()].index(name)
    rect = panel._view.visualRect(panel._model.index(row, column))
    QtTest.QTest.mouseClick(
        panel._view.viewport(),
        QtCore.Qt.LeftButton,
        modifiers,
        rect.center(),
    )
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
def lock_of(panel, name):
    """
    Gives how a Bone List shows the lock of a bone.

    Args:
        panel: The panel.
        name: The name of the bone.

    Returns:
        The check state.

    """
    return next(
        row.lock
        for row in panel._model.rows()
        if row.name == name
    )


# ----------------------------------------------------------------------------------------------------------------------
def test_bone_list_counts_what_is_selected(app, skins, create_panel):
    """
    The counts are of the selected vertices over both skins, or of every vertex
    of the scene when none are selected. Selecting a bone changes neither.

    """
    panel = create_panel("bone_list")
    assert shown_bones(panel) == [("root", 6), ("arm", 2), ("Hand", 0), ("spare", 0)]
    assert panel.subtitle() == "2 skins"

    app.selection().select("vertices", {mesh_of(skins[0]): [0], mesh_of(skins[1]): [1, 2, 3]})
    process_events()
    assert [(row.name, row.count) for row in panel._model.rows()][:2] == [("root", 2), ("arm", 2)]

    app.selection().select("vertices", {mesh_of(skins[1]): [2]})
    process_events()
    assert [(row.name, row.count) for row in panel._model.rows()][:2] == [("root", 0), ("arm", 1)]
    assert panel.subtitle() == "1 skin"

    app.selection().select("bones", [bone_named(app, "root")])
    assert shown_bones(panel)[:2] == [("root", 0), ("arm", 1)]


# ----------------------------------------------------------------------------------------------------------------------
def test_bone_list_follows_the_scene(app, skins, create_panel):
    """
    The list follows weights, names, parents, and bones coming and going, as
    well as another scene being opened.

    """
    panel = create_panel("bone_list")

    skins[0].edit_weights(
        vertices=[0, 1, 2, 3],
        bones=[bone_named(app, "spare")],
        weights=[[1.0]] * 4,
    )
    QtTest.QTest.qWait(250)
    assert [(row.name, row.count) for row in panel._model.rows()][-1] == ("spare", 4)

    bone_named(app, "Hand").set_name("hand")
    bone_named(app, "hand").add_child(bone_named(app, "spare"))
    process_events()
    assert [row.name for row in panel._model.rows()] == ["root", "arm", "hand", "spare"]

    bone_named(app, "arm").delete()
    process_events()
    assert "arm" not in [row.name for row in panel._model.rows()]

    skinned_alive.undo()
    process_events()
    assert "arm" in [row.name for row in panel._model.rows()]

    app.new()
    process_events()
    assert panel._model.rows() == []
    assert panel.subtitle() == "no skins"


# ----------------------------------------------------------------------------------------------------------------------
def test_bone_list_sorting_hiding_and_searching(skins, create_panel):
    """
    The buttons sort and hide, the search narrows it down, and the first two are
    remembered.

    """
    panel = create_panel("bone_list")

    def click(button):
        """
        Clicks one of the buttons.

        Args:
            button: The button.

        Returns:
            The names shown after it.

        """
        QtTest.QTest.mouseClick(button, QtCore.Qt.LeftButton)
        return [name for name, _ in shown_bones(panel)]

    assert click(panel._sort_button) == ["arm", "Hand", "root", "spare"]
    assert click(panel._sort_button) == ["root", "arm", "Hand", "spare"]
    assert panel._hidden_label.isHidden()
    assert click(panel._zero_button) == ["root", "arm"]
    assert panel._hidden_label.text() == "2 bones with no influence hidden"

    another = create_panel("bone_list")
    another.restore_state(panel.state())
    assert [name for name, _ in shown_bones(another)] == ["root", "arm"]
    another.restore_state({"sort": "colour"})
    assert another.state() == panel.state()

    assert click(panel._zero_button) == ["root", "arm", "Hand", "spare"]
    panel._search_field.setText("HA")
    QtTest.QTest.qWait(300)
    assert shown_bones(panel) == [("Hand", 0)]


# ----------------------------------------------------------------------------------------------------------------------
def test_bone_list_searches_for_every_word(skins, create_panel):
    """
    A bone is listed if its name has every word, in any order. Whether case matters is a
    button, which is remembered.

    """
    panel = create_panel("bone_list")

    def found(search, shown_by=panel):
        """
        Searches the list.

        Args:
            search: What to type.
            shown_by: The panel.

        Returns:
            The names shown.

        """
        shown_by._search_field.setText(search)
        shown_by._search_field.returnPressed.emit()
        return [name for name, _ in shown_bones(shown_by)]

    assert found("a") == ["arm", "Hand", "spare"]
    assert found("ND   ha") == ["Hand"]
    assert found("a r") == ["arm", "spare"]
    assert found("ha arm") == []

    QtTest.QTest.mouseClick(panel._case_button, QtCore.Qt.LeftButton)
    assert found("nd Ha") == ["Hand"]
    assert found("nd ha") == []
    another = create_panel("bone_list")
    another.restore_state(panel.state())
    assert found("ha", shown_by=another) == []
    QtTest.QTest.mouseClick(panel._case_button, QtCore.Qt.LeftButton)
    assert [name for name, _ in shown_bones(panel)] == ["Hand"]


# ----------------------------------------------------------------------------------------------------------------------
def test_bone_list_colours_names_by_influence(skins, create_panel):
    """
    The flame button colours the names along the heat ramp, as much as it is dragged
    to. It is off at first, and what it is set to is remembered.

    """
    panel = create_panel("bone_list")

    def colour_of(name, column=1, shown_by=panel):
        """
        Gives the colour of a cell.

        Args:
            name: The name of the bone.
            column: The column.
            shown_by: The panel.

        Returns:
            Its red, green and blue.

        """
        row = [row.name for row in shown_by._model.rows()].index(name)
        return shown_by._model.index(row, column).data(QtCore.Qt.ForegroundRole).getRgb()[:3]

    usual, dim = colour_of("root"), colour_of("spare")
    influence = {row.name: row.influence for row in panel._model.rows()}
    assert influence["root"] == 1.0 and 0.0 < influence["arm"] < 1.0 and influence["spare"] == 0.0

    QtTest.QTest.mouseClick(panel._heat_button, QtCore.Qt.LeftButton)
    hot = colour_of("root")
    assert hot[0] > 200 and max(hot[1:]) < 90
    assert colour_of("arm") not in (usual, hot)
    assert colour_of("spare") == dim
    assert colour_of("root", column=2) == usual

    # -- Every colour can be read, though the ramp starts at navy
    assert min(map(panel._luminance, panel._heat_colours())) >= 0.2

    panel._heat_button.set_value(0.5)
    assert colour_of("root") == pytest.approx([(a + b) / 2 for a, b in zip(usual, hot)], abs=2)

    another = create_panel("bone_list")
    another.restore_state(panel.state())
    assert colour_of("root", shown_by=another) == colour_of("root")

    skinned_alive.preferences.set_preference(preference_id="skin.heat_ramp.colour_4", value=[0.0, 1.0, 0.0, 1.0])
    panel._heat_button.set_value(1.0)
    assert colour_of("root") == (0, 255, 0)
    QtTest.QTest.mouseClick(panel._heat_button, QtCore.Qt.LeftButton)
    assert colour_of("root") == usual


# ----------------------------------------------------------------------------------------------------------------------
def test_bone_list_lock_reaches_every_skin(app, skins, create_panel):
    """
    Clicking a lock locks the bone on every skin in one step, also when only one
    is in scope, and does not select it. Locked on some of them shows dimmed, and
    a click locks the rest.

    """
    panel = create_panel("bone_list")
    root = bone_named(app, "root")
    items = [skin.item() for skin in skins]

    app.selection().select("vertices", {mesh_of(skins[0]): [0]})
    process_events()
    assert check_undo(lambda: click_bone(panel, "root", column=0), *items) == 1
    assert [skin.is_bone_locked(root) for skin in skins] == [True, True]
    assert lock_of(panel, "root") == QtCore.Qt.Checked
    assert app.selection().items("bones") == []

    app.selection().clear("vertices")
    skins[1].set_bone_locked(root, False)
    process_events()
    assert lock_of(panel, "root") == QtCore.Qt.PartiallyChecked

    click_bone(panel, "root", column=0)
    assert [skin.is_bone_locked(root) for skin in skins] == [True, True]
    click_bone(panel, "root", column=0)
    assert [skin.is_bone_locked(root) for skin in skins] == [False, False]
    assert lock_of(panel, "root") == QtCore.Qt.Unchecked

    # -- One which no skin uses can be locked before it is
    click_bone(panel, "spare", column=0)
    assert skins[0].is_bone_locked(bone_named(app, "spare"))


# ----------------------------------------------------------------------------------------------------------------------
def test_bone_list_selection_goes_both_ways(app, skins, create_panel):
    """
    Clicking rows selects the bones, the one clicked last being the last, and
    selecting bones elsewhere marks their rows. It survives being sorted.

    """
    panel = create_panel("bone_list")

    def marked():
        """
        Gives the names of the rows which are marked.

        Returns:
            The names, sorted.

        """
        rows = panel._model.rows()
        return sorted(
            rows[index.row()].name
            for index in panel._view.selectionModel().selectedRows()
        )

    assert check_undo(lambda: click_bone(panel, "arm", column=1)) == 1
    assert app.selection().items("bones") == [bone_named(app, "arm")]

    click_bone(panel, "root", column=1, modifiers=QtCore.Qt.ControlModifier)
    assert app.selection().last_item() is bone_named(app, "root")
    assert marked() == ["arm", "root"]

    app.selection().select("bones", [bone_named(app, "Hand")])
    assert marked() == ["Hand"]

    QtTest.QTest.mouseClick(panel._sort_button, QtCore.Qt.LeftButton)
    process_events()
    assert marked() == ["Hand"]
    assert app.selection().items("bones") == [bone_named(app, "Hand")]


# ----------------------------------------------------------------------------------------------------------------------
def test_bone_list_keeps_its_place(app, skins, create_panel):
    """
    A long list stays where it was scrolled to when a bone is added.

    """
    scene = app.scene()
    for _ in range(100):
        scene.add_item("bone")
    panel = create_panel("bone_list")
    panel._view.verticalScrollBar().setValue(40)

    scene.add_item("bone")
    process_events()
    assert len(panel._model.rows()) == 105
    assert panel._view.verticalScrollBar().value() == 40


# ----------------------------------------------------------------------------------------------------------------------
def layers_of(panel):
    """
    Gives what a Skin Layers panel shows, once it is up to date.

    Args:
        panel: The panel.

    Returns:
        {title: (layer names from the top, active layer)}.

    """
    process_events()
    return {
        group.title(): (group.layers_widget._list.rows(), group.layers_widget._list.active())
        for group in panel.groups()
    }


# ----------------------------------------------------------------------------------------------------------------------
def click_layer(panel, group, name, modifiers=QtCore.Qt.NoModifier):
    """
    Clicks the row of a layer.

    Args:
        panel: The Skin Layers panel.
        group: Which group it is in, from the top.
        name: The name of the layer.
        modifiers: The keys held.

    """
    row = panel.groups()[group].layers_widget._list._row(name)
    QtTest.QTest.mouseClick(row, QtCore.Qt.LeftButton, modifiers, QtCore.QPoint(60, 13))
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
def test_skin_layers_shows_the_skins_in_scope(app, skins, create_panel):
    """
    There is a group for each skin of the selected vertices, or for every skin
    when none are selected. The groups which stay are the same widgets.

    """
    panel = create_panel("skin_layers")
    assert layers_of(panel) == {
        "body": (["polish", "fix", "base"], "base"),
        "head": (["fix", "base"], "base"),
    }
    assert panel.subtitle() == "2 skins"
    head_group = panel.groups()[1]

    app.selection().select("vertices", {mesh_of(skins[1]): [0]})
    assert list(layers_of(panel)) == ["head"]
    assert panel.groups() == [head_group]
    assert panel.subtitle() == "1 skin"

    app.selection().clear("vertices")
    mesh_of(skins[0]).set_name("torso")
    assert list(layers_of(panel)) == ["torso", "head"]

    add_to_stack(mesh=mesh_of(skins[1]), deformer=skins[0].item())
    assert list(layers_of(panel)) == ["head \u00b7 body_skin", "head \u00b7 head_skin"]

    app.new()
    process_events()
    assert panel.groups() == []
    assert not panel._empty_label.isHidden()


# ----------------------------------------------------------------------------------------------------------------------
def test_ctrl_click_activates_by_name_on_every_skin(skins, create_panel):
    """
    A click makes a layer active on its own skin, which is then "mixed". With
    ctrl it is active on every skin shown which has one of that name, in one
    step, also when it was active already.

    """
    panel = create_panel("skin_layers")
    header_widget = panel.header_widgets()[0]
    items = [skin.item() for skin in skins]
    assert header_widget.isHidden()

    click_layer(panel, group=0, name="fix")
    assert [skin.active_layer() for skin in skins] == ["fix", "base"]
    assert panel.is_mixed()
    assert not header_widget.isHidden()

    assert check_undo(
        lambda: click_layer(panel, group=0, name="fix", modifiers=QtCore.Qt.ControlModifier),
        *items,
    ) == 1
    assert [skin.active_layer() for skin in skins] == ["fix", "fix"]
    assert not panel.is_mixed()
    assert header_widget.isHidden()

    # -- The head has no layer of this name, so it stays on its own
    click_layer(panel, group=0, name="polish", modifiers=QtCore.Qt.ControlModifier)
    assert [skin.active_layer() for skin in skins] == ["polish", "fix"]

    assert check_undo(
        lambda: click_layer(panel, group=1, name="base", modifiers=QtCore.Qt.ControlModifier),
        *items,
    ) == 1
    assert [skin.active_layer() for skin in skins] == ["base", "base"]


# ----------------------------------------------------------------------------------------------------------------------
def test_skin_layers_can_be_edited(skins, create_panel):
    """
    Layers can be added, named, moved, given an alpha and removed, each in one
    step, and only on the skin of that group.

    """
    panel = create_panel("skin_layers")
    skin = skins[0]
    widget = panel.groups()[0].layers_widget
    actions = {
        action.data(): action
        for action in widget._type_menu.actions()
    }
    assert sorted(actions) == skin.layer_types()

    assert check_undo(lambda: widget._type_menu.triggered.emit(actions["transparent"]), skin.item()) == 1
    assert skin.layers() == ["base", "fix", "polish", "Layer 1"]
    assert skin.active_layer() == "Layer 1"
    assert skin.get_layer_type("Layer 1") == "transparent"

    row = widget._list._row("Layer 1")
    row.edit_name()
    row._editor.setText("paint")
    QtTest.QTest.keyClick(row._editor, QtCore.Qt.Key_Return)
    process_events()
    assert skin.layers()[-1] == "paint"

    assert check_undo(lambda: widget._list._down_button.click(), skin.item()) == 1
    assert skin.layers() == ["base", "fix", "paint", "polish"]
    assert layers_of(panel)["body"] == (["polish", "paint", "fix", "base"], "paint")

    button = widget._alpha_button("paint")
    assert check_undo(lambda: drag(button=button, pixels=-40), skin.item()) == 1
    assert skin.get_layer_alpha("paint") == pytest.approx(0.6, abs=0.02)

    assert check_undo(lambda: widget._list._remove_button.click(), skin.item()) == 1
    assert skin.layers() == ["base", "fix", "polish"]
    assert skins[1].layers() == ["base", "fix"]


# ----------------------------------------------------------------------------------------------------------------------
def add_popup(panel):
    """
    Opens the popup of a Skin Layers panel which adds a layer everywhere.

    Args:
        panel: The panel.

    Returns:
        The popup.

    """
    panel._add_button.click()
    return next(
        widget
        for widget in panel.findChildren(QtWidgets.QFrame)
        if hasattr(widget, "add_requested") and widget.isVisible()
    )


# ----------------------------------------------------------------------------------------------------------------------
def test_adding_a_layer_to_every_skin_shown(app, skins, create_panel):
    """
    The popup needs a name, and says how many meshes would get the layer. They
    all get it and have it active, in one step. One which has it is left alone.

    """
    panel = create_panel("skin_layers")
    items = [skin.item() for skin in skins]
    popup = add_popup(panel)
    assert not popup._add_button.isEnabled()
    popup._name_field.setText("fix")
    assert not popup._add_button.isEnabled()
    popup._name_field.setText("polish")
    assert "1 mesh" in popup._note.text()
    popup._name_field.setText(" wrinkles ")
    assert "2 meshes" in popup._note.text()

    buttons = {
        button.property("layer_type"): button
        for button in popup._type_group.buttons()
    }
    assert sorted(buttons) == skins[0].layer_types()
    buttons["transparent"].click()
    assert check_undo(lambda: QtTest.QTest.keyClick(popup._name_field, QtCore.Qt.Key_Return), *items) == 1
    assert [skin.layers()[-1] for skin in skins] == ["wrinkles", "wrinkles"]
    assert [skin.active_layer() for skin in skins] == ["wrinkles", "wrinkles"]
    assert skins[1].get_layer_type("wrinkles") == "transparent"

    # -- Only the skins shown
    app.selection().select("vertices", {mesh_of(skins[1]): [0]})
    process_events()
    popup = add_popup(panel)
    popup._name_field.setText("polish")
    popup._add_button.click()
    assert skins[1].active_layer() == "polish"
    assert skins[0].active_layer() == "wrinkles"


# ----------------------------------------------------------------------------------------------------------------------
def test_removing_a_layer_from_every_skin_shown(skins, create_panel):
    """
    The menu has each name once, without the base layer. Choosing one removes it
    from every skin in one step.

    """
    panel = create_panel("skin_layers")
    skins[0].rename_layer("polish", "a & b")
    panel._remove_menu.aboutToShow.emit()
    actions = panel._remove_menu.actions()
    assert [action.text() for action in actions] == ["a && b\t1 mesh", "fix\t2 meshes"]

    items = [skin.item() for skin in skins]
    assert check_undo(lambda: panel._remove_menu.triggered.emit(actions[1]), *items) == 1
    assert [skin.layers() for skin in skins] == [["base", "a & b"], ["base"]]

    panel._remove_menu.triggered.emit(actions[0])
    process_events()
    assert not panel._remove_button.isEnabled()
    assert panel._add_button.isEnabled()


# ----------------------------------------------------------------------------------------------------------------------
def test_skin_groups_can_be_collapsed(app, skins, create_panel):
    """
    Clicking the heading hides the layers and shows which is active. This is
    remembered while the skin is out of scope. Adding a layer expands it.

    """
    panel = create_panel("skin_layers")
    header = panel.groups()[0].header
    QtTest.QTest.mouseClick(header, QtCore.Qt.LeftButton, pos=QtCore.QPoint(60, 12))
    assert panel.groups()[0].is_collapsed()
    assert panel.groups()[0].layers_widget.isHidden()
    assert not header._active_label.isHidden()
    skins[0].set_active_layer("fix")
    process_events()
    assert header._active_label.text() == "fix"

    app.selection().select("vertices", {mesh_of(skins[1]): [0]})
    process_events()
    app.selection().clear("vertices")
    process_events()
    assert [group.is_collapsed() for group in panel.groups()] == [True, False]

    group = panel.groups()[0]
    header = group.header
    QtTest.QTest.mouseClick(group.layers_widget._list._add_button, QtCore.Qt.LeftButton)
    group.layers_widget._type_menu.close()
    assert not group.is_collapsed()
    QtTest.QTest.mouseClick(header, QtCore.Qt.LeftButton, pos=QtCore.QPoint(60, 12))
    assert group.is_collapsed()


# ----------------------------------------------------------------------------------------------------------------------
def test_skin_layers_says_why_a_name_is_refused(skins, create_panel):
    """
    A name which is taken changes nothing, and the reason is shown.

    """
    panel = create_panel("skin_layers")
    widget = panel.groups()[0].layers_widget
    widget._list.renamed.emit("polish", "fix")

    assert skins[0].layers() == ["base", "fix", "polish"]
    assert "fix" in widget._message.text()
    assert not widget._message.isHidden()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "identifier",
    [
        "bone_list",
        "skin_layers",
        "explorer",
        "traits",
        "weight_editor",
    ],
)
def test_the_skin_panels_let_go_when_closed(app, skins, qt_application, identifier):
    """
    Once closed, a panel is connected to nothing, however often what it shows
    has changed.

    """
    def connection_count():
        """
        Counts what is connected to everything the panels listen to.

        Returns:
            The number of connections.

        """
        scene = app.scene()
        signals = [app.scene_changed, scene.item_added, scene.item_removed, scene.selection().changed]
        for item in scene.all_items():
            for trait in item.traits():
                signals += [
                    value
                    for value in vars(trait).values()
                    if hasattr(value, "_callables")
                ]
        return sum(len(signal._callables) for signal in signals)

    before = connection_count()
    panel = panel_factory().request(identifier)(application=app)
    panel.show()
    process_events()
    while_open = connection_count()
    assert while_open > before

    app.selection().select("vertices", {mesh_of(skins[0]): [0]})
    process_events()
    app.selection().clear("vertices")
    process_events()
    assert connection_count() == while_open

    panel.deleteLater()
    process_events()
    assert connection_count() == before

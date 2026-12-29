"""
The Weight Editor panel on a real App and scene, offscreen: what the table shows,
that edits are single undo steps, that it follows the selection and changes from
elsewhere, and that its locks are those of the skins.
"""
import itertools
import os

import numpy as np
import pytest
from Qt import QtCore, QtWidgets

import skinned_alive
from skinned_alive.extensions.panels.base import panel_factory
from skinned_alive.extensions.panels.plugins.weight_editor.weight_table import Operation
from skinned_alive.testing import add_to_stack, check_undo


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def qt_application():
    """
    Gives the QApplication, creating one with the offscreen platform if
    there is none.

    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from Qt import QtWidgets

    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ----------------------------------------------------------------------------------------------------------------------
# -- Names must be unique among every named item still alive, so each test's
# -- items get a number: "Knee" becomes "Knee_3"
_numbers = itertools.count()


# ----------------------------------------------------------------------------------------------------------------------
def add(scene, trait, name):
    """
    Adds a named item without recording it, its name numbered.

    Args:
        scene: The scene to add it to.
        trait: The trait to create the item with.
        name: The name, before its number is added.

    Returns:
        The item.

    """
    with skinned_alive.undo_suspended():
        item = scene.add_item(trait)
        assert item.set_name(f"{name}_{next(_numbers)}")
    return item


# ----------------------------------------------------------------------------------------------------------------------
def base_names(labels):
    """
    Gives labels with their numbers taken off, sorted.

    Args:
        labels: The numbered labels.

    Returns:
        The labels without their numbers, sorted.

    """
    return sorted(
        label.rsplit("_", 1)[0]
        for label in labels
    )


# ----------------------------------------------------------------------------------------------------------------------
def quad(scene, name):
    """
    Adds a four vertex mesh.

    Args:
        scene: The scene to add it to.
        name: The name, before its number is added.

    Returns:
        The mesh item.

    """
    mesh = add(scene, "mesh", name)
    with skinned_alive.undo_suspended():
        mesh.set_faces([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]])
    return mesh


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def scene_items(app):
    """
    Two quads: Body skinned to Hip and Knee, Foot skinned to Knee and Ankle.
    Ankle is a child of Knee, a child of Hip. Building it is not recorded.

    """
    scene = app.scene()
    hip = add(scene, "bone", "Hip")
    knee = add(scene, "bone", "Knee")
    ankle = add(scene, "bone", "Ankle")
    body = quad(scene, "Body")
    foot = quad(scene, "Foot")

    body_skin = add(scene, "skin", "BodySkin")
    foot_skin = add(scene, "skin", "FootSkin")
    with skinned_alive.undo_suspended():
        hip.add_child(knee)
        knee.add_child(ankle)

        add_to_stack(mesh=body, deformer=body_skin)
        body_skin.add_bone(hip)
        body_skin.add_bone(knee)
        body_skin.set_weights([[1, 0], [0.5, 0.5], [0.5, 0.5], [0, 1]])

        add_to_stack(mesh=foot, deformer=foot_skin)
        foot_skin.add_bone(knee)
        foot_skin.add_bone(ankle)
        foot_skin.set_weights([[1, 0], [1, 0], [0, 1], [0, 1]])

    skinned_alive.undo_stack().clear()
    return {
        "hip": hip,
        "knee": knee,
        "ankle": ankle,
        "body": body,
        "foot": foot,
        "body_skin": body_skin,
        "foot_skin": foot_skin,
    }


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def host(app, qt_application):
    """
    Gives the panel host of the whole interface.

    """
    widget = skinned_alive.SkinnedAliveWidget(app=app)
    yield widget.panel_host
    widget.deleteLater()
    process_events()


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
def panel(app, qt_application, scene_items):
    """
    Opens the Weight Editor with every column shown, in hierarchy order.

    """
    panel = panel_factory().request("weight_editor")(application=app)
    panel.restore_state({"hide_zero": False, "flat": False})
    panel.show()
    process_events()
    yield panel
    panel.deleteLater()
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
def column(panel, label):
    """
    Gives the data column of a bone.

    Args:
        panel: The Weight Editor.
        label: The name of the bone, without its number.

    Returns:
        The index of its column.

    """
    return [
        name.rsplit("_", 1)[0]
        for name in panel._table.data().column_labels
    ].index(label)


# ----------------------------------------------------------------------------------------------------------------------
def set_weight(panel, row, label, amount):
    """
    Sets one weight, as typing it would.

    Args:
        panel: The Weight Editor.
        row: The row.
        label: The name of the bone, without its number.
        amount: The weight.

    """
    panel._table.select_cells(rows=[row], data_columns=[column(panel, label)])
    panel._table.apply(amount=amount, operation=Operation.SET)


# ----------------------------------------------------------------------------------------------------------------------
def test_it_opens_from_the_menu_and_docks(host, scene_items):
    """
    It is listed in Window > Panels, floats at first at a size of its own, can be
    docked, and remembers its switches while closed.

    """
    menu = QtWidgets.QMenu()
    host.populate_menu(menu)
    panels_menu = menu.actions()[-1].menu().actions()[0].menu()
    assert panels_menu.title() == "Panels"
    action, = [
        action
        for action in panels_menu.actions()
        if action.text() == "Weight Editor"
    ]
    action.trigger()
    panel, = host.panels(identifier="weight_editor")
    dock = host._dock(panel=panel)
    assert dock.isFloating()
    assert dock.size() == panel.floating_size

    dock.setFloating(False)
    assert host._window.dockWidgetArea(dock) == QtCore.Qt.BottomDockWidgetArea

    panel._table._heat_button.click()
    host.close(panel)
    process_events()
    panel = host.open(identifier="weight_editor")
    assert panel.state()["heatmap"]

    # -- The heatmap has the colours of the preferences, and follows them
    table = panel._table
    table.set_view_state({"heat_alpha": 1.0})
    assert table.cell_colour(1.0).getRgb()[:3] == (217, 13, 13)
    skinned_alive.preferences.set_preference(preference_id="skin.heat_ramp.colour_4", value=[0.0, 1.0, 0.0, 1.0])
    assert table.cell_colour(1.0).getRgb()[:3] == (0, 255, 0)


# ----------------------------------------------------------------------------------------------------------------------
def test_the_tool_is_gone(app):
    """
    The Weight Editor is only a panel.

    """
    assert "weight_editor" not in [tool.identifier for tool in app.tools()]


# ----------------------------------------------------------------------------------------------------------------------
def test_shows_every_vertex_with_the_union_of_bones(panel):
    """
    With nothing selected it shows every vertex of every skin, with the bones of
    them all. Cells for bones a skin does not have are not available.

    """
    data = panel._table.data()
    assert data.row_count() == 8
    assert base_names(data.column_labels) == ["Ankle", "Hip", "Knee"]
    assert [group[1:] for group in data.row_groups] == [(0, 4), (4, 8)]
    assert data.row_groups[0][0].startswith("Body_")
    assert data.row_groups[0][0].endswith("  (base)")

    assert not data.available[:4, column(panel, "Ankle")].any()
    assert not data.available[4:, column(panel, "Hip")].any()
    assert data.values[1, column(panel, "Hip")] == pytest.approx(0.5)
    assert data.values[6, column(panel, "Ankle")] == pytest.approx(1.0)
    assert data.column_parents[column(panel, "Knee")] == column(panel, "Hip")
    assert "Nothing selected" in panel._table._status_label.text()


# ----------------------------------------------------------------------------------------------------------------------
def test_every_skin_of_a_mesh_is_shown(app, panel, scene_items):
    """
    A mesh with two skins has rows for both, which say which skin they are of.

    """
    second = add(app.scene(), "skin", "Second")
    with skinned_alive.undo_suspended():
        add_to_stack(mesh=scene_items["body"], deformer=second)
        second.add_bone(scene_items["ankle"])
    app.selection().select("vertices", {scene_items["body"]: [2]})
    process_events()

    labels = [group[0] for group in panel._table.data().row_groups]
    assert len(labels) == 2
    assert "BodySkin" in labels[0]
    assert "Second" in labels[1]


# ----------------------------------------------------------------------------------------------------------------------
def test_an_edit_is_one_undo_step(panel, scene_items):
    """
    An edit of several rows is one undo step, and the table follows the undo.

    """
    skin = scene_items["body_skin"].trait("skin")
    before = skin.weights_array()

    panel._table.select_cells(rows=[1, 2], data_columns=[column(panel, "Hip")] * 2)
    panel._table.apply(amount=0.8, operation=Operation.SET)
    assert skin.weights_array()[1:3] == pytest.approx(np.array([[0.8, 0.2]] * 2))

    stack = skinned_alive.undo_stack()
    skinned_alive.undo()
    assert np.array_equal(skin.weights_array(), before)
    assert not stack.can_undo

    process_events()
    assert panel._table.values()[1, column(panel, "Hip")] == pytest.approx(0.5)


# ----------------------------------------------------------------------------------------------------------------------
def test_a_cancelled_drag_records_nothing(panel, scene_items):
    """
    A drag changes the skin as it goes, and cancelling it puts back exactly what
    was there.

    """
    skin = scene_items["body_skin"].trait("skin")
    before = skin.weights_array()

    panel._table.select_cells(rows=[0], data_columns=[column(panel, "Knee")])
    panel._table.begin_edit(operation=Operation.ADD)
    panel._table.preview_edit(amount=0.5)
    assert skin.weights_array()[0] == pytest.approx([0.5, 0.5])

    panel._table.cancel_edit()
    assert np.array_equal(skin.weights_array(), before)
    assert not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_dragging_to_one_and_back(panel, scene_items):
    """
    A cell which was dragged all the way up can come down again, and the other
    bones get back what they had.

    """
    skin = scene_items["body_skin"].trait("skin")
    panel._table.select_cells(rows=[1], data_columns=[column(panel, "Hip")])
    panel._table.begin_edit(operation=Operation.ADD)
    for amount, wanted in ((0.6, [1.0, 0.0]), (0.2, [0.7, 0.3]), (-0.1, [0.4, 0.6])):
        panel._table.preview_edit(amount=amount)
        panel._table._throttle.stop()
        panel._table._apply_pending()
        assert skin.weights_array()[1] == pytest.approx(wanted)
    panel._table.finish_edit()

    skinned_alive.undo()
    assert skin.weights_array()[1] == pytest.approx([0.5, 0.5])
    assert not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_a_transparent_layer_keeps_its_total(app, panel, scene_items):
    """
    On a layer whose total means something an edit does not fill the row up to
    one, while the rows of another skin still are.

    """
    skin = scene_items["body_skin"].trait("skin")
    with skinned_alive.undo_suspended():
        skin.add_layer("fix", "transparent")
        skin.set_active_layer("fix")
    process_events()
    assert panel._table.data().row_groups[0][0].endswith("  (fix)")

    knee = column(panel, "Knee")
    panel._table.select_cells(rows=[0, 5], data_columns=[knee, knee])
    panel._table.apply(amount=0.3, operation=Operation.SET)
    assert skin.weights_array()[0] == pytest.approx([0.0, 0.3])

    # -- Foot has all of its weight on Knee, with nothing to give the rest to
    foot = scene_items["foot_skin"].trait("skin")
    assert foot.weights_array()[1].sum() == pytest.approx(1.0)
    assert panel._table.model().limited.tolist() == [False] * 5 + [True] + [False] * 2


# ----------------------------------------------------------------------------------------------------------------------
def test_outside_changes_refresh_the_table(panel, scene_items):
    """
    Weights changed elsewhere are shown, and the selected cells stay selected.

    """
    panel._table.select_cells(rows=[3], data_columns=[column(panel, "Knee")])
    scene_items["body_skin"].set_weights([[0, 1]] * 4)
    process_events()

    assert panel._table.values()[0, column(panel, "Knee")] == pytest.approx(1.0)
    rows, _ = panel._table.selected_cells()
    assert list(rows) == [3]


# ----------------------------------------------------------------------------------------------------------------------
def test_a_new_name_is_shown(panel, scene_items):
    """
    Renaming a bone changes the label of its column.

    """
    assert scene_items["knee"].set_name("Patella_0")
    process_events()
    assert "Patella_0" in panel._table.data().column_labels


# ----------------------------------------------------------------------------------------------------------------------
def test_follows_the_vertex_selection(app, panel, scene_items):
    """
    Only the selected vertices are shown, with only the bones of their skin.

    """
    app.selection().select("vertices", {scene_items["foot"]: np.array([3, 1])})
    process_events()

    data = panel._table.data()
    assert data.row_labels == ["1", "3"]
    assert base_names(data.column_labels) == ["Ankle", "Knee"]
    assert panel._table._status_label.text() == "2 vertices of 1 skin"


# ----------------------------------------------------------------------------------------------------------------------
def test_follows_another_scene(app, panel, scene_items):
    """
    A new scene has no skins, and the table is empty.

    """
    app.new()
    process_events()
    assert panel._table.data().row_count() == 0
    assert "no skins" in panel._table._status_label.text()


# ----------------------------------------------------------------------------------------------------------------------
def test_the_locks_are_those_of_the_skins(app, panel, scene_items):
    """
    Locking a column locks the bone on every skin and locking a row locks the
    vertex, each as one undo step, and the table follows undo.

    """
    body = scene_items["body_skin"].trait("skin")
    foot = scene_items["foot_skin"].trait("skin")
    knee = column(panel, "Knee")

    check_undo(lambda: panel._table.set_locks(kind="column", indices=[knee], locked=True))
    assert body.is_bone_locked(scene_items["knee"])
    assert foot.is_bone_locked(scene_items["knee"])

    check_undo(lambda: panel._table.set_locks(kind="row", indices=[1, 5], locked=True))
    assert body.locked_vertices().tolist() == [1]
    assert foot.locked_vertices().tolist() == [1]

    skinned_alive.undo()
    process_events()
    assert not panel._table.data().row_locks.any()
    assert panel._table.data().column_locks[knee]
    skinned_alive.undo()
    process_events()
    assert not panel._table.data().column_locks.any()
    assert not body.locked_bones()


# ----------------------------------------------------------------------------------------------------------------------
def test_locks_from_elsewhere_are_shown(panel, scene_items):
    """
    A bone locked on one of the skins which use it locks the cells of that skin
    and not the column.

    """
    knee = column(panel, "Knee")
    scene_items["body_skin"].trait("skin").set_bone_locked(scene_items["knee"], True)
    scene_items["foot_skin"].trait("skin").set_vertices_locked([2], True)
    process_events()

    data = panel._table.data()
    assert not data.column_locks.any()
    assert data.cell_locks[:, knee].tolist() == [True] * 4 + [False] * 4
    assert data.row_locks.tolist() == [False] * 6 + [True, False]


# ----------------------------------------------------------------------------------------------------------------------
def test_an_edit_respects_the_locks(panel, scene_items):
    """
    Locked bones, vertices and single weights are not changed by an edit.

    """
    skin = scene_items["body_skin"].trait("skin")
    before = skin.weights_array()
    hip, knee = column(panel, "Hip"), column(panel, "Knee")

    # -- With Knee locked there is nowhere for the weight of Hip to go
    skin.set_bone_locked(scene_items["knee"], True)
    process_events()
    set_weight(panel, 1, "Hip", 0.9)
    skin.set_bone_locked(scene_items["knee"], False)

    skin.set_vertices_locked([2], True)
    process_events()
    set_weight(panel, 2, "Hip", 0.9)

    panel._table.set_locks(kind="cell", indices=([1], [knee]), locked=True)
    assert skin.locked_cells(scene_items["knee"]).tolist() == [1]
    set_weight(panel, 1, "Hip", 0.9)
    assert np.array_equal(skin.weights_array(), before)

    panel._table.set_locks(kind="cell", indices=([1], [knee]), locked=False)
    set_weight(panel, 1, "Hip", 0.9)
    assert skin.weights_array()[1] == pytest.approx([0.9, 0.1])
    assert hip != knee


# ----------------------------------------------------------------------------------------------------------------------
def test_single_weight_locks_outlast_the_panel(app, panel, scene_items):
    """
    A lock on one weight is there again when the panel is opened again, and is
    of its vertex rather than its row.

    """
    panel._table.set_locks(kind="cell", indices=([3], [column(panel, "Hip")]), locked=True)
    another = panel_factory().request("weight_editor")(application=app)
    app.selection().select("vertices", {scene_items["body"]: [2, 3]})
    process_events()
    assert another._table.data().cell_locks[:, column(another, "Hip")].tolist() == [False, True]
    another.deleteLater()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_skin_without_weights_can_be_edited(app, panel, scene_items):
    """
    A skin which was never given weights is shown as zeros, and an edit gives it
    some as one undo step.

    """
    arm = quad(app.scene(), "Arm")
    skin = add(app.scene(), "skin", "ArmSkin")
    with skinned_alive.undo_suspended():
        add_to_stack(mesh=arm, deformer=skin)
        skin.add_bone(scene_items["hip"])

    app.selection().select("vertices", {arm: [1, 3]})
    skinned_alive.undo_stack().clear()
    process_events()
    assert panel._table.values().tolist() == [[0.0], [0.0]]

    set_weight(panel, 0, "Hip", 1.0)
    assert skin.trait("skin").weights_for(vertices=[0, 1, 3], bones=[scene_items["hip"]]).tolist() == [[0], [1], [0]]

    skinned_alive.undo()
    assert not skin.trait("skin").weights_array().any()
    assert not skinned_alive.undo_stack().can_undo

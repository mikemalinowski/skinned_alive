"""
The Explorer and Traits panels against a small scene, used through their widgets
as a user would.
"""
import os
import random

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from Qt import QtCore, QtTest, QtWidgets

import skinned_alive
from skinned_alive.extensions.panels.base import panel_factory
from skinned_alive.testing import add_to_stack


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
    for _ in range(4):
        QtWidgets.QApplication.processEvents()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def items(app):
    """
    Fills the scene of the app with bones, "root" above "arm" and "leg" and "arm"
    above "hand", a mesh called "body", its deformer "stack" with a skin in it,
    and a texture with no name.

    """
    scene = app.scene()
    with skinned_alive.undo_suspended():
        made = {}
        for name, kind, parent in (
            ("root", "bone", None),
            ("arm", "bone", "root"),
            ("hand", "bone", "arm"),
            ("leg", "bone", "root"),
            ("body", "mesh", None),
            ("body_skin", "skin", None),
        ):
            made[name] = scene.add_item(kind)
            made[name].set_name(name)
            if parent:
                made[parent].add_child(made[name])
        made["stack"] = add_to_stack(mesh=made["body"], deformer=made["body_skin"])
        made["stack"].set_name("stack")
        made["texture"] = scene.add_item("texture")
    skinned_alive.undo_stack().clear()
    return made


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def create_panel(app, items, qt_application):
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
        panel.resize(300, 500)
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
def explorer(create_panel):
    """
    Gives an Explorer.

    """
    return create_panel("explorer")


# ----------------------------------------------------------------------------------------------------------------------
def tree(view, parent=None):
    """
    Gives what a view holds, once it is up to date.

    Args:
        view: The view.
        parent: The index to start from, or None for the top.

    Returns:
        The {label: what is below it} of every row.

    """
    if parent is None:
        process_events()
        parent = QtCore.QModelIndex()
    model = view.model()
    rows = [
        model.index(row, 0, parent)
        for row in range(model.rowCount(parent))
    ]
    return {
        index.data(): tree(view=view, parent=index)
        for index in rows
    }


# ----------------------------------------------------------------------------------------------------------------------
def click(explorer, item, column=0, modifiers=QtCore.Qt.NoModifier):
    """
    Clicks a cell of an Explorer.

    Args:
        explorer: The panel.
        item: The item whose row it is in.
        column: The column.
        modifiers: The keys held.

    """
    process_events()
    index = explorer._index_of(item).siblingAtColumn(column)
    QtTest.QTest.mouseClick(
        explorer._view.viewport(),
        QtCore.Qt.LeftButton,
        modifiers,
        explorer._view.visualRect(index).center(),
    )
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
def highlighted(explorer):
    """
    Gives which rows of an Explorer are selected.

    Args:
        explorer: The panel.

    Returns:
        Their labels.

    """
    process_events()
    return {
        index.data()
        for index in explorer._selected_rows()
    }


# ----------------------------------------------------------------------------------------------------------------------
def drop(explorer, dragged, target):
    """
    Drops items on another, as the view does.

    Args:
        explorer: The panel.
        dragged: The items.
        target: The item, or None for the space below the rows.

    Returns:
        True if it was allowed.

    """
    process_events()
    model = explorer._filter
    mime_data = model.mimeData([
        explorer._index_of(item)
        for item in dragged
    ])
    parent = explorer._index_of(target) if target else QtCore.QModelIndex()
    return model.canDropMimeData(
        mime_data, QtCore.Qt.MoveAction, -1, -1, parent,
    ) and model.dropMimeData(
        mime_data, QtCore.Qt.MoveAction, -1, -1, parent,
    )


# ----------------------------------------------------------------------------------------------------------------------
BRANCH = {"arm": {"hand": {}}, "leg": {}}
SKINNED = {"stack": {"body_skin": {}}}


# ----------------------------------------------------------------------------------------------------------------------
def test_it_shows_the_hierarchy(app, items, explorer, tmp_path):
    """
    Items without a hierarchy are at the top, one with no name says what it is,
    and changes from anywhere show, as does undoing them.

    """
    before = {"root": BRANCH, "body": SKINNED, "texture": {}}
    assert tree(explorer._view) == before

    with skinned_alive.undo_chunk("Changes"):
        items["leg"].set_parent(items["body"])
        items["texture"].set_name("wood")
        items["arm"].delete()
    assert tree(explorer._view) == {"root": {}, "body": {**SKINNED, "leg": {}}, "wood": {}}
    skinned_alive.undo()
    assert tree(explorer._view)["root"] in (BRANCH, dict(reversed(BRANCH.items())))
    assert set(tree(explorer._view)) == set(before)

    path = str(tmp_path / "scene.sa")
    app.save(path)
    app.new()
    assert tree(explorer._view) == {"transform_stack": {}}
    app.open(path)
    assert tree(explorer._view)["root"] == BRANCH


# ----------------------------------------------------------------------------------------------------------------------
def test_a_dropped_item_stays_where_it_is(items, explorer):
    """
    Items do not move in the world when they are dropped on another, or on the
    space below the rows, and undoing it is one step.

    """
    items["leg"].set_position([5.0, 0.0, 0.0])
    items["leg"].set_euler_rotation([0.0, 90.0, 0.0])
    items["arm"].set_position([0.0, 3.0, 1.0])
    dragged = [items["arm"], items["body"]]
    before = [item.world_matrix() for item in dragged]
    local = [item.local_matrix() for item in dragged]
    skinned_alive.undo_stack().clear()

    for target in (items["leg"], None):
        assert drop(explorer, dragged=dragged, target=target)
        assert all(item.parent() is target for item in dragged)
        assert all(item.world_matrix().is_close(matrix) for item, matrix in zip(dragged, before))

    skinned_alive.undo()
    skinned_alive.undo()
    assert not skinned_alive.undo_stack().can_undo
    assert items["arm"].parent() is items["root"]
    assert [item.local_matrix() for item in dragged] == local


# ----------------------------------------------------------------------------------------------------------------------
def test_rows_are_changed_and_not_made_again(app, items, explorer):
    """
    After any changes the rows are those of a new Explorer, and Qt finds nothing
    wrong with how they were changed. Whatever is still there keeps its row, so
    it stays closed or selected.

    """
    # -- Qt.py leaves the tester out
    tester_type = pytest.importorskip("PySide6.QtTest").QAbstractItemModelTester
    tester = tester_type(
        explorer._model,
        tester_type.FailureReportingMode.Fatal,
    )
    resets = []
    explorer._model.modelReset.connect(lambda: resets.append(True))

    scene = app.scene()
    choices = random.Random(7)
    for step in range(150):
        hierarchical = scene.items_with_traits("hierarchical")
        action = choices.choice(("add", "add", "parent", "parent", "parent", "delete", "remove", "undo", "filter"))
        if action == "add" or len(hierarchical) < 3:
            for number in range(choices.randint(1, 3)):
                scene.add_item("bone").set_name(f"{step}_{number}")
        elif action == "parent":
            for item in choices.sample(hierarchical, 2):
                parent = choices.choice([None, *hierarchical])
                if item.can_have_parent(parent):
                    item.set_parent(parent)
        elif action == "delete":
            choices.choice(hierarchical).delete()
        elif action == "remove":
            # -- Without deleting what is below it
            scene.remove_item(choices.choice(hierarchical))
        elif action == "undo" and skinned_alive.undo_stack().can_undo:
            skinned_alive.undo()
        elif action == "filter":
            explorer._filter.set_filter(search=choices.choice(("", "1", "2")), traits=[])

        explorer._refresh()
        fresh = type(explorer._model)()
        fresh.show_scene(scene=scene)
        assert rows_of(explorer._model) == rows_of(fresh)
        assert len(rows_of(fresh)) == len(scene.all_items())

        # -- What passes the filter now is what would in a new one
        fresh_filter = type(explorer._filter)(model=fresh)
        fresh_filter.set_filter(search=explorer._filter._search, traits=[])
        assert rows_of(explorer._filter) == rows_of(fresh_filter)
    assert not resets
    del tester


# ----------------------------------------------------------------------------------------------------------------------
def rows_of(model):
    """
    Lists the rows of a model from the top down.

    Args:
        model: The model.

    Returns:
        The (depth, label) of each.

    """
    rows = []
    waiting = [(0, QtCore.QModelIndex())]
    while waiting:
        depth, parent = waiting.pop()
        if parent.isValid():
            rows.append((depth, parent.data()))
        waiting.extend(
            (depth + 1, model.index(row, 0, parent))
            for row in reversed(range(model.rowCount(parent)))
        )
    return rows


# ----------------------------------------------------------------------------------------------------------------------
def test_rows_start_closed_and_stay_as_they_are(app, items, explorer):
    """
    Rows start closed. One the user opens stays open when others change. All are open
    while searching, and go back afterwards. Selecting something shows it.

    """
    def is_open(name):
        """
        Says whether a row is open.

        Args:
            name: The key of the item.

        Returns:
            True if it is.

        """
        process_events()
        return explorer._view.isExpanded(explorer._index_of(items[name]))

    assert not any(map(is_open, ("root", "arm", "body", "stack")))
    explorer._view.expand(explorer._index_of(items["root"]))
    items["leg"].set_parent(None)
    assert is_open("root") and not is_open("arm")

    search(explorer, "hand")
    assert is_open("arm")
    search(explorer, "")
    assert is_open("root") and not is_open("arm")

    # -- Selected in the viewport, and then once something else has changed
    app.selection().select("bones", [items["hand"]])
    assert is_open("root") and is_open("arm") and not is_open("body")
    items["leg"].set_name("foot")
    assert is_open("root") and is_open("arm") and not is_open("body")

    # -- The user can still close what the selected one is below
    explorer._view.collapse(explorer._index_of(items["arm"]))
    items["leg"].set_name("leg")
    assert not is_open("arm")
    explorer._view.expand(explorer._index_of(items["arm"]))

    # -- One found and clicked while searching is still there to see afterwards
    app.selection().clear()
    search(explorer, "skin")
    click(explorer, items["body_skin"])
    search(explorer, "")
    assert is_open("body") and is_open("stack")

    # -- Shift on the arrow of a row closes and opens what is below it too
    position = explorer._view.visualRect(explorer._index_of(items["root"])).center()
    position.setX(explorer._view.visualRect(explorer._index_of(items["root"])).left() - 6)
    for expected in (False, True):
        QtTest.QTest.mouseClick(
            explorer._view.viewport(), QtCore.Qt.LeftButton, QtCore.Qt.ShiftModifier, position,
        )
        assert (is_open("root"), is_open("arm")) == (expected, expected)


# ----------------------------------------------------------------------------------------------------------------------
def search(explorer, text):
    """
    Searches an Explorer.

    Args:
        explorer: The panel.
        text: What to type.

    """
    explorer._search_field.setText(text)
    explorer._search_field.returnPressed.emit()
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
def test_searching_and_filtering(app, items, explorer):
    """
    What matches is shown with everything above it, which is dimmed. This does not
    change what is selected.

    """
    app.selection().select("bones", [items["leg"]])
    search(explorer, "HAND")
    assert tree(explorer._view) == {"root": {"arm": {"hand": {}}}}
    dim, normal = [
        explorer._index_of(items[name]).data(QtCore.Qt.ForegroundRole)
        for name in ("arm", "hand")
    ]
    assert dim != normal
    assert app.selection().items("bones") == [items["leg"]]

    # -- A name which comes to match, and one which no longer does
    items["body"].set_name("handle")
    items["hand"].set_name("paw")
    assert tree(explorer._view) == {"handle": {}}
    skinned_alive.undo()
    skinned_alive.undo()

    search(explorer, "")
    assert highlighted(explorer) == {"leg"}
    explorer._filter_buttons["skin"].click()
    assert tree(explorer._view) == {"body": SKINNED}
    explorer._filter_buttons["mesh"].click()
    assert tree(explorer._view) == {"body": SKINNED}
    assert explorer.state() == {"filters": ["mesh", "skin"]}

    explorer._filter_buttons["skin"].click()
    explorer.restore_state({"filters": ["texture", "gone"]})
    assert tree(explorer._view) == {"body": {}, "texture": {}}


# ----------------------------------------------------------------------------------------------------------------------
def test_the_buttons_leave_rows_closed(app, items, explorer):
    """
    With buttons left on, rows start closed as they do without, such as when a file is
    imported. That is so for a dimmed row too.

    """
    def open_rows():
        """
        Gives the rows which are open.

        Returns:
            The keys of their items.

        """
        process_events()
        return {
            name
            for name, item in items.items()
            if explorer._view.isExpanded(explorer._index_of(item))
        }

    explorer.restore_state({"filters": ["mesh", "bone", "skin"]})
    assert open_rows() == set()

    with skinned_alive.undo_suspended():
        items["new"] = app.scene().add_item("bone")
        items["below"] = app.scene().add_item("bone")
        items["new"].add_child(items["below"])
    assert open_rows() == set()

    # -- What the user opens and closes is remembered as usual
    explorer._view.expand(explorer._index_of(items["root"]))
    items["below"].set_parent(None)
    assert open_rows() == {"root"}
    explorer._view.collapse(explorer._index_of(items["root"]))
    items["below"].set_parent(items["new"])
    assert open_rows() == set()

    for name in ("mesh", "bone"):
        explorer._filter_buttons[name].click()
    assert tree(explorer._view) == {"body": SKINNED}
    assert open_rows() == set()


# ----------------------------------------------------------------------------------------------------------------------
def test_selection_goes_both_ways(app, items, explorer):
    """
    A click selects in every type which takes the item, as one undo step, and
    leaves the vertices alone. What is selected elsewhere is marked.

    """
    explorer._view.expandAll()
    selection = app.selection()
    items["body"].add_vertex(position=[0.0, 0.0, 0.0])
    selection.select("vertices", {items["body"]: [0]})
    assert highlighted(explorer) == set()
    skinned_alive.undo_stack().clear()

    click(explorer, items["arm"])
    click(explorer, items["body"], modifiers=QtCore.Qt.ControlModifier)
    assert selection.items("bones") == [items["arm"]]
    assert set(selection.items("transforms")) == {items["arm"], items["body"]}
    assert selection.last_item() is items["body"]
    assert highlighted(explorer) == {"arm", "body"}
    assert len(skinned_alive.undo_stack().undo_labels) == 2

    # -- A skin is neither a bone nor a transform
    click(explorer, items["body_skin"])
    assert selection.items("bones") == selection.items("transforms") == []
    assert selection.last_item() is items["body_skin"]
    skinned_alive.undo()
    assert highlighted(explorer) == {"arm", "body"}

    selection.select("bones", [items["leg"], items["hand"]])
    assert highlighted(explorer) == {"leg", "hand"}

    # -- After something else was selected, a click on a row which is marked
    # -- already makes it the last again
    click(explorer, items["hand"])
    selection.select("vertices", {items["body"]: [0]})
    assert selection.last_item() is items["body"]
    click(explorer, items["hand"])
    assert selection.last_item() is items["hand"]

    # -- Clicking the same again is not a step
    steps = len(skinned_alive.undo_stack().undo_labels)
    click(explorer, items["hand"])
    assert len(skinned_alive.undo_stack().undo_labels) == steps


# ----------------------------------------------------------------------------------------------------------------------
def test_the_eye(items, explorer):
    """
    It hides only its own item and does not select it, and something which is
    never drawn has none.

    """
    click(explorer, items["root"], column=1)
    assert not items["root"].visibility() and items["arm"].visibility()
    assert highlighted(explorer) == set()
    eye = explorer._index_of(items["root"]).siblingAtColumn(1)
    assert QtCore.Qt.CheckState(eye.data(QtCore.Qt.CheckStateRole)) == QtCore.Qt.Unchecked
    click(explorer, items["root"], column=1)
    assert items["root"].visibility()

    click(explorer, items["texture"], column=1)
    assert items["texture"].visibility()
    assert explorer._index_of(items["texture"]).siblingAtColumn(1).data(QtCore.Qt.CheckStateRole) is None


# ----------------------------------------------------------------------------------------------------------------------
def test_renaming(items, explorer):
    """
    A double-click renames, and a name which is taken says so until something
    changes.

    """
    index = explorer._index_of(items["arm"])
    explorer._view.edit(index)
    editor = explorer._view.findChild(QtWidgets.QLineEdit)
    editor.setText(" wing ")
    QtTest.QTest.keyClick(editor, QtCore.Qt.Key_Return)
    process_events()
    assert items["arm"].name() == "wing"

    assert not explorer._filter.setData(index, "leg")
    assert "leg" in explorer._message.text() and not explorer._message.isHidden()
    explorer._filter.setData(index, "arm")
    process_events()
    assert explorer._message.isHidden()


# ----------------------------------------------------------------------------------------------------------------------
def test_dragging(items, explorer):
    """
    Items go under what they are dropped on in one step, or have no parent when
    dropped on nothing. Nothing can go under itself, or under or from what has no
    hierarchy. A deformer stack and its deformers stay as they are.

    """
    assert not drop(explorer, [items["root"]], items["hand"])
    assert not drop(explorer, [items["root"]], items["root"])
    assert not drop(explorer, [items["arm"]], items["body_skin"])
    assert not drop(explorer, [items["body_skin"]], items["root"])
    assert not drop(explorer, [items["texture"]], items["root"])
    assert not drop(explorer, [items["arm"]], items["stack"])
    assert not drop(explorer, [items["body_skin"]], None)
    assert not drop(explorer, [items["stack"]], None)
    assert not drop(explorer, [items["arm"], items["body_skin"]], items["body"])
    for name, is_locked in (("arm", False), ("body", False), ("stack", True), ("body_skin", True)):
        flags = explorer._index_of(items[name]).flags()
        assert bool(flags & QtCore.Qt.ItemIsDragEnabled) != is_locked
        assert bool(flags & QtCore.Qt.ItemIsDropEnabled) != is_locked
    assert not skinned_alive.undo_stack().can_undo

    # -- The hand stays on the arm it is dragged with
    assert drop(explorer, [items["arm"], items["hand"], items["leg"]], items["body"])
    assert tree(explorer._view)["body"] == {**SKINNED, **BRANCH}
    skinned_alive.undo()
    assert tree(explorer._view)["root"] == BRANCH
    assert not skinned_alive.undo_stack().can_undo

    assert drop(explorer, [items["arm"]], None)
    assert items["arm"].parent() is None


# ----------------------------------------------------------------------------------------------------------------------
def test_deleting(app, items, explorer):
    """
    The delete key deletes everything selected in one step, a parent and its
    child included.

    """
    app.selection().select("bones", [items["arm"], items["hand"], items["leg"]])
    process_events()
    skinned_alive.undo_stack().clear()
    QtTest.QTest.keyClick(explorer._view, QtCore.Qt.Key_Delete)
    assert tree(explorer._view)["root"] == {}
    skinned_alive.undo()
    assert set(tree(explorer._view)["root"]) == {"arm", "leg"}
    assert not skinned_alive.undo_stack().can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_a_deformer_can_not_be_deleted(app, items, explorer):
    """
    Not by the delete key, which leaves it and says why while deleting whatever
    else is selected, nor from its menu. It goes along with its mesh.

    """
    def delete(*names):
        """
        Selects items and presses the delete key.

        Args:
            *names: The keys of the items.

        """
        app.scene().selection().select_items(items=[items[name] for name in names])
        process_events()
        skinned_alive.undo_stack().clear()
        QtTest.QTest.keyClick(explorer._view, QtCore.Qt.Key_Delete)
        process_events()

    delete("body_skin")
    assert "deformer stack" in explorer._message.text() and not explorer._message.isHidden()
    assert not skinned_alive.undo_stack().can_undo

    delete("leg", "body_skin")
    assert tree(explorer._view) == {"root": {"arm": {"hand": {}}}, "body": SKINNED, "texture": {}}
    assert not explorer._message.isHidden()
    skinned_alive.undo()

    delete("body", "body_skin")
    assert set(tree(explorer._view)) == {"root", "texture"}
    assert explorer._message.isHidden()
    skinned_alive.undo()
    assert tree(explorer._view)["body"] == SKINNED

    for name, expected in (("body_skin", set()), ("stack", {"Delete"}), ("arm", {"Delete", "Unparent"})):
        labels = {
            function["label"]
            for trait in items[name].traits()
            for function in trait.contextual_functions()
        }
        assert labels & {"Delete", "Unparent"} == expected


# ----------------------------------------------------------------------------------------------------------------------
def test_a_trait_adds_to_the_menu(app, items, explorer, monkeypatch):
    """
    What a trait offers is in the menu, with no change to the Explorer.

    """
    calls = []
    trait = items["body"].trait("mesh")
    monkeypatch.setattr(
        type(trait),
        "contextual_functions",
        lambda self: [{"label": "Polish", "callable": lambda: calls.append(self.item())}],
    )
    center = explorer._view.visualRect(explorer._index_of(items["body"])).center()
    explorer._view.customContextMenuRequested.emit(center)
    menu = explorer.findChild(QtWidgets.QMenu)
    action = menu.actions()[0]
    assert action.text() == "Polish"
    action.trigger()
    assert calls == [items["body"]]
    menu.close()

    # -- Below the rows there is nothing to offer
    process_events()
    explorer._view.customContextMenuRequested.emit(QtCore.QPoint(20, 480))
    assert explorer.findChild(QtWidgets.QMenu) is None


# ----------------------------------------------------------------------------------------------------------------------
class NoteTrait(skinned_alive.ItemTrait):
    """
    A trait which shows a label, or fails.
    """
    identifier = "note"
    fails = False

    # ------------------------------------------------------------------------------------------------------------------
    def ui(self):
        """
        Gives a label.

        Returns:
            The label.

        """
        if self.fails:
            raise RuntimeError("broken")
        return QtWidgets.QLabel("a note")


# ----------------------------------------------------------------------------------------------------------------------
def test_traits_follow_the_selection(app, items, create_panel, caplog):
    """
    There is a tab for each trait which has a widget. The one the user chose is
    shown for every item which has it.

    """
    panel = create_panel("traits")
    selection = app.selection()

    def shown():
        """
        Gives what the panel shows, once it is up to date.

        Returns:
            The title, the tabs and the one shown.

        """
        process_events()
        return panel.subtitle(), panel._tabs.keys(), panel._tabs.current()

    assert shown() == ("", [], None)
    assert panel._message.text() == "Nothing is selected"
    selection.select_items([items["body"]])
    assert shown() == ("body", ["mesh", "default"], "mesh")

    selection.select_items([items["body_skin"]])
    assert shown() == ("body_skin", ["skin", "default"], "skin")
    page = panel._tabs._pages["skin"]
    items["body_skin"].set_name("renamed")
    items["body_skin"].bind(NoteTrait(items["body_skin"]))
    assert shown() == ("renamed", ["note", "skin", "default"], "note")
    assert panel._tabs._pages.get("skin") is not page

    QtTest.QTest.mouseClick(panel._tabs._buttons["skin"], QtCore.Qt.LeftButton)
    items["root"].bind(NoteTrait(items["root"]))
    selection.select_items([items["root"]])
    assert shown() == ("root", ["note", "default"], "note")
    selection.select_items([items["body_skin"]])
    assert shown() == ("renamed", ["note", "skin", "default"], "skin")
    assert panel.state() == {"trait": "skin"}

    items["arm"].bind(NoteTrait(items["arm"]))
    items["arm"].trait("note").fails = True
    selection.select_items([items["arm"]])
    assert shown() == ("arm", ["note", "default"], "note")
    assert "note" in caplog.text


# ----------------------------------------------------------------------------------------------------------------------
def test_traits_can_be_locked(app, items, create_panel):
    """
    Locked it stays on its item, until that is deleted or another scene is opened.

    """
    panel, other = create_panel("traits"), create_panel("traits")
    selection = app.selection()
    assert not panel._lock_button.isEnabled()

    selection.select_items([items["body_skin"]])
    process_events()
    QtTest.QTest.mouseClick(panel._lock_button, QtCore.Qt.LeftButton)
    selection.select_items([items["body"]])
    process_events()
    assert (panel.item(), other.item()) == (items["body_skin"], items["body"])

    items["body_skin"].delete()
    process_events()
    assert not panel.is_locked() and panel.item() is None
    assert "body_skin was deleted" in panel._message.text()
    selection.select_items([items["root"]])
    process_events()
    assert panel.item() is items["root"]

    panel.set_locked(True)
    app.new()
    process_events()
    assert not panel.is_locked()
    assert panel._message.text() == "Nothing is selected"


# ----------------------------------------------------------------------------------------------------------------------
def test_unlocking_goes_to_the_selection(app, items, create_panel):
    """
    What was selected while it was locked shows once it is not.

    """
    panel = create_panel("traits")
    app.selection().select_items([items["root"]])
    process_events()
    panel.set_locked(True)
    app.selection().select_items([items["leg"]])
    panel.set_locked(False)
    process_events()
    assert panel.item() is items["leg"]


# ----------------------------------------------------------------------------------------------------------------------
def test_traits_go_back_and_forward(app, items, create_panel):
    """
    The buttons go through the items which were shown, as in a web browser. Selecting
    something else after going back drops what was ahead.

    """
    panel = create_panel("traits")
    back, forward = panel._back_button, panel._forward_button

    def show(name):
        """
        Selects an item.

        Args:
            name: Its name in items.

        """
        app.selection().select_items([items[name]])
        process_events()

    def press(button):
        """
        Clicks a button.

        Args:
            button: The button.

        Returns:
            The item shown afterwards.

        """
        QtTest.QTest.mouseClick(button, QtCore.Qt.LeftButton)
        process_events()
        return panel.item()

    assert not back.isEnabled() and not forward.isEnabled()
    for name in ("root", "arm", "body"):
        show(name)
    assert back.isEnabled() and not forward.isEnabled()

    assert press(back) is items["arm"]
    assert app.selection().last_item() is items["arm"]
    assert press(back) is items["root"]
    assert not back.isEnabled()
    assert press(forward) is items["arm"]
    show("leg")
    assert not forward.isEnabled()
    assert press(back) is items["arm"]

    # -- With nothing selected, back is what was shown last
    app.selection().clear()
    process_events()
    assert panel.item() is None
    assert press(back) is items["arm"]


# ----------------------------------------------------------------------------------------------------------------------
def test_the_history_of_traits_passes_over_deleted_items(app, items, create_panel):
    """
    A deleted item is passed over until it is back. A locked panel goes nowhere, and
    neither does one which shows another scene.

    """
    panel = create_panel("traits")
    for name in ("root", "body", "leg"):
        app.selection().select_items([items[name]])
        process_events()

    items["body"].delete()
    process_events()
    assert panel._history_index_towards(step=-1) == 0
    items["root"].delete()
    process_events()
    assert not panel._back_button.isEnabled()
    skinned_alive.undo()
    skinned_alive.undo()
    process_events()
    app.selection().select_items([items["leg"]])
    process_events()
    assert panel._back_button.isEnabled()

    panel.set_locked(True)
    process_events()
    assert not panel._back_button.isEnabled()
    panel.set_locked(False)
    process_events()
    assert panel._back_button.isEnabled()

    app.new()
    process_events()
    assert not panel._back_button.isEnabled() and not panel._forward_button.isEnabled()


# ----------------------------------------------------------------------------------------------------------------------
def test_from_a_mesh_to_its_material_and_back(app, items, create_panel):
    """
    Clicking a material on the mesh shows its textures, and back is the mesh again.

    """
    material = app.scene().add_item("material")
    material.set_name("cloth")
    items["body"].add_material(material)
    panel = create_panel("traits")
    app.selection().select_items([items["body"]])
    process_events()

    materials = next(
        widget
        for widget in panel.findChildren(QtWidgets.QWidget)
        if type(widget).__name__ == "MeshMaterialsWidget"
    )
    QtTest.QTest.mouseClick(materials._list._rows[0], QtCore.Qt.LeftButton, pos=QtCore.QPoint(40, 10))
    process_events()
    assert panel.item() is material
    assert panel._tabs.keys() == ["material", "default"]
    QtTest.QTest.mouseClick(panel._back_button, QtCore.Qt.LeftButton)
    process_events()
    assert panel.item() is items["body"]

"""
What every item has: its name, whether it is shown, and deleting it along with
everything below it.
"""

import pytest
from Qt import QtCore, QtTest, QtWidgets

import skinned_alive
from skinned_alive import constants
from skinned_alive.extensions.traits.base import trait_factory
from skinned_alive.testing import add_to_stack, check_undo


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def stack():
    """
    Gives the undo stack, empty before and after the test.

    """
    stack = skinned_alive.undo_stack()
    stack.clear()
    yield stack
    stack.clear()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def scene(stack):
    """
    Gives a scene, which must be kept alive while its items are used.

    Args:
        stack: The undo stack.

    """
    return skinned_alive.Scene()


# ----------------------------------------------------------------------------------------------------------------------
def branch(scene, *names):
    """
    Adds a chain of bones, each below the one before. Nothing is recorded.

    Args:
        scene: The scene.
        *names: The name of each bone.

    Returns:
        The bones, topmost first.

    """
    bones = []
    with skinned_alive.undo_suspended():
        for name in names:
            bone = scene.add_item("bone")
            assert bone.set_name(name)
            if bones:
                bones[-1].add_child(bone)
            bones.append(bone)
    return bones


# ----------------------------------------------------------------------------------------------------------------------
def labels(item):
    """
    Gives what an item offers in its menu, from the highest priority trait down.

    Args:
        item: The item.

    Returns:
        The labels.

    """
    return [
        function["label"]
        for trait in reversed(item.traits())
        for function in trait.contextual_functions()
    ]


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("identifier", sorted(trait_factory().identifiers()))
def test_every_item_has_it(scene, identifier):
    """
    Whatever an item is made of, it has the default trait, which comes first and
    is only bound once.

    Args:
        scene: The scene.
        identifier: The trait to make the item with.

    """
    item = scene.add_item(identifier)
    assert item.assigned_traits()[0] == constants.DEFAULT_TRAIT
    assert item.assigned_traits().count(constants.DEFAULT_TRAIT) == 1
    assert item.name() == ""
    assert item.visibility()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("identifier, drawable", [
    ("bone", True),
    ("mesh", True),
    ("texture", False),
    ("material", False),
    ("skin", False),
    ("deformer_stack", False),
    ("transform_stack", False),
])
def test_what_is_never_drawn(scene, identifier, drawable):
    """
    Items which are not something to look at are never drawn, whatever their
    visibility, and do not offer to be hidden.

    Args:
        scene: The scene.
        identifier: The trait to make the item with.
        drawable: Whether it may be drawn.

    """
    item = scene.add_item(identifier)
    assert item.is_drawable() is drawable
    assert ("Hide" in labels(item)) is drawable

    item.set_visibility(False)
    item.set_visibility(True)
    assert item.is_drawable() is drawable


# ----------------------------------------------------------------------------------------------------------------------
def test_names_are_unique_in_a_scene(scene):
    """
    A name which is taken is refused, but another scene can use it and any
    number of items can have none.

    """
    first, second = scene.add_item("bone"), scene.add_item("texture")
    assert first.set_name("Arm")
    assert not second.set_name("Arm")
    assert second.name() == ""

    other_scene = skinned_alive.Scene()
    assert other_scene.add_item("bone").set_name("Arm")

    assert second.set_name("Skin")
    assert second.set_name("")
    assert first.set_name("")


# ----------------------------------------------------------------------------------------------------------------------
def test_the_name_of_a_deleted_item_can_be_used(scene, stack):
    """
    A deleted item does not hold on to its name, and undoing all of it puts
    both names back.

    """
    first, second = branch(scene, "Arm")[0], branch(scene, "Leg")[0]
    first.delete()
    assert second.set_name("Arm")

    stack.undo()
    stack.undo()
    assert (first.name(), second.name()) == ("Arm", "Leg")
    assert scene.find_item(first.guid()) is first


# ----------------------------------------------------------------------------------------------------------------------
def test_each_change_has_its_own_signal(scene):
    """
    Renaming does not sound like hiding, nor the other way around.

    """
    bone = scene.add_item("bone")
    trait = bone.trait(constants.DEFAULT_TRAIT)
    heard = []

    def on_name():
        """
        Records a change of name.

        """
        heard.append("name")

    def on_visibility():
        """
        Records a change of visibility.

        """
        heard.append("visibility")

    trait.name_changed.connect(on_name)
    trait.visibility_changed.connect(on_visibility)

    for _ in range(2):
        bone.set_name("Arm")
        bone.set_visibility(False)
    assert heard == ["name", "visibility"]


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("change", [
    lambda root, middle: middle.set_name("renamed"),
    lambda root, middle: middle.set_visibility(False),
    lambda root, middle: root.set_visibility_below(False),
    lambda root, middle: middle.delete(),
])
def test_undo(scene, stack, change):
    """
    Checks that each change is one step which undoes and redoes.

    Args:
        scene: The scene.
        stack: The undo stack.
        change: Makes the change, given the root and the item below it.

    """
    root, middle, tip = branch(scene, "root", "middle", "tip")
    assert check_undo(lambda: change(root, middle), root) == 1


# ----------------------------------------------------------------------------------------------------------------------
def test_hiding_does_not_change_the_children(scene):
    """
    Hiding an item is only about that item, while hiding all below sets each of
    those and not the item itself.

    """
    root, middle, tip = branch(scene, "root", "middle", "tip")
    root.set_visibility(False)
    assert middle.is_drawable() and tip.is_drawable()

    root.set_visibility(True)
    root.set_visibility_below(False)
    assert root.is_drawable()
    assert not middle.is_drawable() and not tip.is_drawable()

    tip.set_visibility(True)
    assert tip.is_drawable()


# ----------------------------------------------------------------------------------------------------------------------
def test_the_menu(scene):
    """
    What the default trait offers comes last, and each entry does what it says.

    """
    root, middle, tip = branch(scene, "root", "middle", "tip")
    below = ["Select children", "Hide all below", "Show all below"]
    assert labels(root) == [*below, "Rename...", "Hide", "Delete"]
    assert labels(middle) == [*below, "Unparent", "Rename...", "Hide", "Delete"]
    assert labels(tip) == ["Unparent", "Rename...", "Hide", "Delete"]

    functions = {
        function["label"]: function["callable"]
        for trait in root.traits()
        for function in trait.contextual_functions()
    }
    functions["Hide"]()
    functions["Hide all below"]()
    assert not root.visibility() and not tip.visibility()
    assert "Show" in labels(root)

    functions["Show all below"]()
    assert tip.visibility()

    functions["Delete"]()
    assert scene.all_items() == []


# ----------------------------------------------------------------------------------------------------------------------
def test_deleting_deletes_everything_below(scene, stack):
    """
    The whole branch goes and one undo brings it back, with its parent and its
    place among the other children.

    """
    root, arm, hand = branch(scene, "root", "arm", "hand")
    leg, foot = branch(scene, "leg", "foot")
    with skinned_alive.undo_suspended():
        root.add_child(leg)

    arm.delete()
    assert scene.all_items() == [root, leg, foot]
    assert root.children() == [leg]
    assert scene.root_items() == [root]

    stack.undo()
    assert not stack.can_undo
    assert root.children() == [arm, leg]
    assert arm.children() == [hand]
    assert arm.parent() is root and hand.parent() is arm
    assert set(scene.all_items()) == {root, arm, hand, leg, foot}

    stack.redo()
    assert scene.all_items() == [root, leg, foot]


# ----------------------------------------------------------------------------------------------------------------------
def test_deleting_a_parent_and_its_child(scene, stack):
    """
    With both selected the child has gone by the time its turn comes, so it is
    only deleted once.

    """
    root, child = branch(scene, "root", "child")
    heard = []
    child.deleted.connect(heard.append)

    with skinned_alive.undo_chunk("Delete"):
        for item in (root, child):
            item.delete()

    assert heard == [child]
    stack.undo()
    assert set(scene.all_items()) == {root, child}
    assert child.parent() is root


# ----------------------------------------------------------------------------------------------------------------------
def test_deleting_a_long_chain(scene, stack):
    """
    A chain far longer than a character has does not run into the limit on
    nested calls.

    """
    bones = branch(scene, *[
        f"bone_{index}"
        for index in range(300)
    ])
    bones[0].delete()
    assert scene.all_items() == []

    stack.undo()
    assert len(scene.all_items()) == 300
    assert bones[298].children() == [bones[299]]


# ----------------------------------------------------------------------------------------------------------------------
def test_deleting_a_branch_takes_its_bones_out_of_a_skin(scene, stack):
    """
    Each bone of the branch leaves the skin, and undo puts them back in their
    places with their weights.

    """
    root, arm, hand = branch(scene, "root", "arm", "hand")
    with skinned_alive.undo_suspended():
        skin = scene.add_item("skin")
        add_to_stack(mesh=scene.add_item("mesh"), deformer=skin)
        for bone in (root, arm, hand):
            skin.add_bone(bone)
        skin.set_weights([[0.5, 0.25, 0.25]])

    arm.delete()
    assert skin.bones() == [root]
    assert skin.weights() == [[1.0]]

    stack.undo()
    assert skin.bones() == [root, arm, hand]
    assert skin.weights() == [[0.5, 0.25, 0.25]]


# ----------------------------------------------------------------------------------------------------------------------
def skinned_mesh(scene):
    """
    Adds a mesh below a root, with a skin of one bone in its deformer stack.
    Nothing is recorded.

    Args:
        scene: The scene.

    Returns:
        The root, the mesh, its deformer stack, the bone and the skin.

    """
    root, bone = branch(scene, "root", "bone")
    with skinned_alive.undo_suspended():
        mesh = scene.add_item("mesh")
        mesh.set_faces([[0, 0, 0], [1, 0, 0], [1, 1, 0]], [[0, 1, 2]])
        root.add_child(mesh)
        stack_item = scene.add_item("deformer_stack")
        mesh.add_child(stack_item)

        skin = scene.add_item("skin")
        stack_item.add_deformer(skin)
        skin.add_bone(bone)
        skin.set_weights([[1.0]] * 3)
    return root, mesh, stack_item, bone, skin


# ----------------------------------------------------------------------------------------------------------------------
def test_deleting_a_mesh_deletes_its_skins(scene, stack):
    """
    Every skin of the mesh goes with it, and no others do. One undo brings it all
    back still working.

    """
    root, mesh, stack_item, bone, skin = skinned_mesh(scene)
    with skinned_alive.undo_suspended():
        loose_skin, other_skin, other_mesh = (
            scene.add_item(identifier)
            for identifier in ("skin", "skin", "mesh")
        )
        other_stack = add_to_stack(mesh=other_mesh, deformer=other_skin)

    mesh.delete()
    assert set(scene.all_items()) == {root, bone, loose_skin, other_skin, other_mesh, other_stack}

    stack.undo()
    assert not stack.can_undo
    assert len(scene.all_items()) == 9
    assert skin.mesh() is mesh and stack_item.deformers() == [skin]
    bone.set_position([0, 2, 0])
    assert mesh.get_deformed_positions()[0][1] == pytest.approx(2.0)

    # -- It is still listening after the undo
    mesh.delete()
    assert scene.find_item(skin.guid()) is None


# ----------------------------------------------------------------------------------------------------------------------
def test_deleting_a_skin_takes_it_out_of_its_stack(scene, stack):
    """
    The mesh is no longer deformed by it, while the other deformers stay in
    order. One undo puts it back in its place.

    """
    root, mesh, stack_item, bone, skin = skinned_mesh(scene)
    with skinned_alive.undo_suspended():
        second = scene.add_item("deformer")
        stack_item.add_deformer(second)
        bone.set_position([0, 2, 0])
    assert mesh.get_deformed_positions()[0][1] == pytest.approx(2.0)

    # -- This leaves the skin deleted
    assert check_undo(skin.delete, root, skin) == 1
    assert stack_item.deformers() == [second]
    assert mesh.get_deformed_positions()[0][1] == pytest.approx(0.0)

    stack.undo()
    assert stack_item.deformers() == [skin, second]
    assert mesh.get_deformed_positions()[0][1] == pytest.approx(2.0)


# ----------------------------------------------------------------------------------------------------------------------
def test_removing_a_skin_from_its_stack_deletes_it(scene, stack):
    """
    It is of no use anywhere else. One undo puts it back.

    """
    root, mesh, stack_item, bone, skin = skinned_mesh(scene)
    stack_item.remove_deformer(skin)
    assert stack_item.deformers() == []
    assert scene.find_item(skin.guid()) is None
    stack.undo()
    assert not stack.can_undo
    assert stack_item.deformers() == [skin]


# ----------------------------------------------------------------------------------------------------------------------
def test_deleting_above_a_mesh_deletes_its_skins(scene, stack):
    """
    A skin goes however its mesh is deleted, here along with its bones.

    """
    root, mesh, stack_item, bone, skin = skinned_mesh(scene)
    before = skin.trait("skin").serialise()

    root.delete()
    assert scene.all_items() == []

    stack.undo()
    assert not stack.can_undo
    assert set(scene.all_items()) == {root, mesh, stack_item, bone, skin}
    assert skin.trait("skin").serialise() == before


# ----------------------------------------------------------------------------------------------------------------------
def test_a_skin_only_follows_the_mesh_it_is_on(scene, stack):
    """
    Deleting a mesh the skin was on before leaves the skin alone, until an undo
    puts it back on that mesh.

    """
    root, mesh, stack_item, bone, skin = skinned_mesh(scene)
    with skinned_alive.undo_suspended():
        other_mesh = scene.add_item("mesh")
        other_mesh.add_child(scene.add_item("deformer_stack"))

    add_to_stack(mesh=other_mesh, deformer=skin)
    mesh.delete()
    assert scene.find_item(skin.guid()) is skin

    stack.undo()
    stack.undo()
    assert skin.mesh() is mesh
    other_mesh.delete()
    assert scene.find_item(skin.guid()) is skin
    mesh.delete()
    assert scene.find_item(skin.guid()) is None


# ----------------------------------------------------------------------------------------------------------------------
def test_an_opened_skin_follows_its_mesh(tmp_path, stack):
    """
    It is the same for a skin which came from a file. One with no mesh can be
    saved and opened too.

    Args:
        tmp_path: A temporary folder.
        stack: The undo stack.

    """
    app = skinned_alive.App()
    root, mesh, stack_item, bone, skin = skinned_mesh(app.scene())
    empty_skin = app.scene().add_item("skin")
    path = tmp_path / "scene.sa"
    assert app.save(path)
    assert app.open(path)

    scene = app.scene()
    assert scene.find_item(empty_skin.guid()).mesh() is None

    scene.find_item(skin.guid()).delete()
    assert scene.find_item(stack_item.guid()).deformers() == []
    skinned_alive.undo()
    assert scene.find_item(stack_item.guid()).deformers() == [scene.find_item(skin.guid())]

    scene.find_item(mesh.guid()).delete()
    assert scene.find_item(skin.guid()) is None
    assert scene.find_item(empty_skin.guid()) is not None


# ----------------------------------------------------------------------------------------------------------------------
def test_saved_and_opened(tmp_path, stack):
    """
    The name and visibility are saved. Never being drawn is not, but is the same
    again once opened.

    Args:
        tmp_path: A temporary folder.
        stack: The undo stack.

    """
    app = skinned_alive.App()
    bone, material = app.scene().add_item("bone"), app.scene().add_item("material")
    bone.set_name("Arm")
    bone.set_visibility(False)

    path = tmp_path / "scene.sa"
    assert app.save(path)
    assert app.open(path)
    opened = app.scene().find_item(bone.guid())
    assert opened is not bone
    assert (opened.name(), opened.visibility()) == ("Arm", False)
    assert not app.scene().find_item(material.guid()).is_drawable()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def show_widget():
    """
    Gives a function which shows the widget of the default trait of an item. They
    are all deleted at the end.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    widgets = []

    def show(item):
        """
        Shows the widget of an item.

        Args:
            item: The item.

        Returns:
            The widget.

        """
        widgets.append(item.trait(constants.DEFAULT_TRAIT).ui())
        widgets[-1].show()
        return widgets[-1]

    yield show
    for widget in widgets:
        widget.deleteLater()
    QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


# ----------------------------------------------------------------------------------------------------------------------
def test_the_widget_renames(scene, stack, show_widget):
    """
    A name is set by return in one step, and follows every other change. One which
    is taken is refused, which says so and puts the name back.

    """
    hip, knee = branch(scene, "hip", "knee")
    widget = show_widget(hip)
    field = widget._name_field
    assert field.text() == "hip"

    def enter(name):
        """
        Types a name and presses return.

        Args:
            name: The name.

        """
        field.selectAll()
        QtTest.QTest.keyClicks(field, name)
        QtTest.QTest.keyClick(field, QtCore.Qt.Key_Return)

    enter("pelvis")
    assert hip.name() == "pelvis"
    stack.undo()
    assert field.text() == "hip" and not stack.can_undo

    enter("knee")
    assert (hip.name(), field.text()) == ("hip", "hip")
    assert "knee" in widget._message.text() and not widget._message.isHidden()
    field.editingFinished.emit()
    assert not widget._message.isHidden()
    QtTest.QTest.keyClicks(field, "s")
    assert widget._message.isHidden()

    # -- Hiding it does not lose what has been typed
    hip.set_visibility(False)
    assert field.text() == "hips"
    knee.set_name("shin")
    assert field.text() == "hips"


# ----------------------------------------------------------------------------------------------------------------------
def test_the_widget_changes_the_visibility(scene, stack, show_widget):
    """
    The box hides and shows the item in one step, and follows every other change.
    It can not be used for an item which is never drawn.

    """
    hip, = branch(scene, "hip")
    box = show_widget(hip)._visibility_checkbox
    assert box.isChecked() and box.isEnabled()
    box.click()
    assert not hip.visibility()
    stack.undo()
    assert box.isChecked() and hip.visibility() and not stack.can_undo
    hip.set_visibility(False)
    assert not box.isChecked()

    assert not show_widget(scene.add_item("material"))._visibility_checkbox.isEnabled()


# ----------------------------------------------------------------------------------------------------------------------
def test_the_widget_lets_go(scene, show_widget):
    """
    Once deleted, it hears nothing more from the item.

    """
    hip, = branch(scene, "hip")
    widget = hip.trait(constants.DEFAULT_TRAIT).ui()
    widget.deleteLater()
    QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    hip.set_name("pelvis")
    hip.set_visibility(False)


# ----------------------------------------------------------------------------------------------------------------------
def test_the_text_of_an_item(scene):
    """
    An item is described by its name, or as an item when it has none.

    """
    texture = scene.add_item("texture")
    assert repr(texture) == "<Item [DefaultTrait, TextureTrait]>"
    texture.set_name("Skin")
    assert repr(texture) == "<Skin [DefaultTrait, TextureTrait]>"

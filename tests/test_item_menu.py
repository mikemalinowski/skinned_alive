"""
The right-click menu of an item, which is made from what its traits offer.
"""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from Qt import QtWidgets

import skinned_alive
from skinned_alive import resources
from skinned_alive.ui.widgets.item_menu import build_item_menu
from skinned_alive.testing import add_to_stack


# ----------------------------------------------------------------------------------------------------------------------
class OfferingTrait(skinned_alive.ItemTrait):
    """
    A trait which offers whatever a test gives it.
    """
    identifier = "offering"
    functions = []

    # ------------------------------------------------------------------------------------------------------------------
    def contextual_functions(self):
        """
        Offers the functions of the class. Something which is not a list raises.

        Returns:
            The functions.

        """
        return [*self.functions]


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module", autouse=True)
def qt_application():
    """
    Gives the QApplication, creating one if there is none.

    """
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


# ----------------------------------------------------------------------------------------------------------------------
def entries(menu):
    """
    Gives what a menu shows.

    Args:
        menu: The menu.

    Returns:
        The labels from the top, with None for each line.

    """
    return [
        None if action.isSeparator() else action.text()
        for action in menu.actions()
    ]


# ----------------------------------------------------------------------------------------------------------------------
def item_offering(scene, functions):
    """
    Makes an item with a trait which offers some functions.

    Args:
        scene: The scene.
        functions: What contextual_functions gives.

    Returns:
        The item, which has no other traits but the default one.

    """
    item = scene.add_item("default")
    trait = OfferingTrait(item)
    trait.functions = functions
    item.bind(trait)
    return item


# ----------------------------------------------------------------------------------------------------------------------
def test_a_line_between_traits(app):
    """
    The default trait comes last, traits which offer nothing leave no line, and
    each entry calls its own function with no arguments.

    """
    calls = []
    item = item_offering(
        scene=app.scene(),
        functions=[
            {"label": "First", "callable": lambda: calls.append("first"), "icon": resources.icon("mesh")},
            {"label": "Second", "callable": lambda: calls.append("second")},
        ],
    )
    menu = build_item_menu(item=item)
    assert entries(menu) == ["First", "Second", None, "Rename...", "Hide", "Delete"]

    actions = menu.actions()
    assert not actions[0].icon().isNull()
    assert actions[1].icon().isNull()

    actions[1].trigger()
    actions[0].trigger()
    assert calls == ["second", "first"]

    actions[4].trigger()
    assert not item.visibility()
    menu = build_item_menu(item=item)
    assert entries(menu)[4] == "Show"


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "functions",
    [
        None,
        [{"label": "No callable"}],
        [{"label": "Fine", "callable": print}, {"callable": print}],
        [],
    ],
)
def test_a_broken_trait_is_left_out(app, functions, caplog):
    """
    What it offers is logged and left out, and the rest of the menu is there.

    """
    item = item_offering(
        scene=app.scene(),
        functions=functions,
    )
    menu = build_item_menu(item=item)
    assert entries(menu) == ["Rename...", "Hide", "Delete"]
    assert ("offering" in caplog.text) == (functions != [])


# ----------------------------------------------------------------------------------------------------------------------
def test_what_comes_with_the_application(app):
    """
    A skin offers to prune its bones, and the hierarchy to select the children
    and to unparent, each of which can be undone.

    """
    scene = app.scene()
    root, child, spare = [
        scene.add_item("bone")
        for _ in range(3)
    ]
    root.add_child(child)
    skin = scene.add_item("skin")
    add_to_stack(mesh=scene.add_item("mesh"), deformer=skin)
    skin.add_bone(spare)
    skinned_alive.undo_stack().clear()

    def choose(item, label):
        """
        Chooses an entry of the menu of an item.

        Args:
            item: The item.
            label: The label of the entry.

        """
        menu = build_item_menu(item=item)
        next(
            action
            for action in menu.actions()
            if action.text() == label
        ).trigger()

    choose(item=root, label="Select children")
    assert scene.selection().items("bones") == [child]
    assert scene.selection().last_item() is child

    choose(item=child, label="Unparent")
    assert child.parent() is None and root.children() == []
    skinned_alive.undo()
    assert child.parent() is root

    choose(item=skin, label="Prune unused bones")
    assert skin.bones() == []
    skinned_alive.undo()
    assert skin.bones() == [spare]

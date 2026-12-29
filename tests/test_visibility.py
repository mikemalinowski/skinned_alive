"""
Hiding items in a viewport: which drawables are left, that children are not
affected, and that what is hidden cannot be selected with a drag.
"""
import numpy as np
import pytest

gfx = pytest.importorskip("pygfx")
offscreen = pytest.importorskip("rendercanvas.offscreen")

import skinned_alive
import skinned_alive.viewport
from skinned_alive import preferences
from skinned_alive.extensions.tools.plugins.select import Selector


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def viewport(app):
    """
    Gives a viewport of the app which draws into an offscreen canvas. Its scene
    has a root bone, a bone below that, and a mesh below the second bone.

    Args:
        app: The App fixture.

    Returns:
        The viewport, whose items are in its items attribute, as
        {name: item}.

    """
    viewport = app.add_viewport(canvas=offscreen.RenderCanvas(size=(96, 96)))
    viewport.items = {}

    parent = None
    for name, identifier in (("root", "bone"), ("child", "bone"), ("body", "mesh")):
        item = app.scene().add_item(identifier)
        item.set_name(name)
        if parent is not None:
            parent.add_child(item)
        viewport.items[name] = parent = item

    viewport.items["child"].set_position([0.0, 1.0, 0.0])
    viewport.items["body"].set_faces(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
        [[0, 1, 2, 3]],
    )
    skinned_alive.undo_stack().clear()
    viewport.sync()
    return viewport


# ----------------------------------------------------------------------------------------------------------------------
def drawn(viewport):
    """
    Gives the names of the items which have something drawn.

    Args:
        viewport: The viewport, from the fixture.

    Returns:
        A set of names.

    """
    viewport.sync()
    return {
        name
        for name, item in viewport.items.items()
        if viewport.drawables(item=item)
    }


# ----------------------------------------------------------------------------------------------------------------------
def test_hiding_an_item_leaves_its_children_drawn(viewport):
    """
    Everything the item drew goes, overlays included, and undo or showing it
    brings the same back.

    """
    child = viewport.items["child"]
    before = [drawable.identifier for drawable in viewport.drawables(item=child)]
    object_count = len(viewport.drawn.children)
    assert "label_draw" in before

    child.set_visibility(False)
    assert drawn(viewport) == {"root", "body"}
    assert len(viewport.drawn.children) < object_count

    skinned_alive.undo()
    assert drawn(viewport) == {"root", "child", "body"}
    assert [drawable.identifier for drawable in viewport.drawables(item=child)] == before
    assert len(viewport.drawn.children) == object_count

    child.set_visibility(False)
    child.set_visibility(True)
    assert drawn(viewport) == {"root", "child", "body"}


# ----------------------------------------------------------------------------------------------------------------------
def test_hide_all_below_is_one_step(viewport):
    """
    The branch goes and the clicked item stays, any of them can be shown on
    its own, and one undo brings all of it back.

    """
    root = viewport.items["root"]
    root.set_visibility_below(False)
    assert drawn(viewport) == {"root"}

    skinned_alive.undo()
    assert drawn(viewport) == {"root", "child", "body"}
    assert not skinned_alive.undo_stack().can_undo

    root.set_visibility_below(False)
    viewport.items["body"].set_visibility(True)
    assert drawn(viewport) == {"root", "body"}


# ----------------------------------------------------------------------------------------------------------------------
def test_no_line_to_a_hidden_parent(viewport, app):
    """
    Nothing draws a line between an item and a parent when either is hidden.
    The line follows the parent being hidden and shown, and a new parent.

    """
    root, child, body = (
        viewport.items[name]
        for name in ("root", "child", "body")
    )

    def lines():
        """
        Says which of the two lines are drawn.

        Returns:
            A bool for the bone's line, and one for the mesh's.

        """
        viewport.sync()

        # -- The line to a bone belongs to its parent, which has no drawables
        # -- while it is hidden
        parent_draw = viewport.drawable(item=child.parent(), identifier="bone")
        return (
            parent_draw is not None and parent_draw.draw_style.lines.visible,
            viewport.drawable(item=body, identifier="transform_link").line.visible,
        )

    # -- The one style which draws a line
    preferences.set_preference("internal.viewport.bones.draw_style", "ball_and_line")
    assert lines() == (True, True)

    root.set_visibility(False)
    assert lines() == (False, True)

    skinned_alive.undo()
    assert lines() == (True, True)

    # -- The bone has no drawables while it is hidden, so only look at the mesh
    child.set_visibility(False)
    viewport.sync()
    assert not viewport.drawable(item=body, identifier="transform_link").line.visible
    child.set_visibility(True)
    assert lines() == (True, True)

    # -- After a move, only the new parent matters
    other = app.scene().add_item("bone")
    child.set_parent(other)
    root.set_visibility(False)
    assert lines() == (True, True)
    other.set_visibility(False)
    assert lines() == (False, True)


# ----------------------------------------------------------------------------------------------------------------------
def test_an_item_which_is_never_drawn(viewport, app):
    """
    A deformer has no drawables, even with a trait which is usually drawn.

    """
    deformer = app.scene().add_item(["transform", "deformer"])
    viewport.sync()
    assert viewport.drawables(item=deformer) == []


# ----------------------------------------------------------------------------------------------------------------------
def test_an_item_hidden_before_the_viewport_saw_it(viewport, app):
    """
    An item which joins the scene already hidden is not drawn until shown.

    """
    late = app.scene().add_item("bone")
    late.set_visibility(False)
    viewport.items["late"] = late
    assert "late" not in drawn(viewport)

    late.set_visibility(True)
    assert "late" in drawn(viewport)


# ----------------------------------------------------------------------------------------------------------------------
def test_a_hidden_item_leaves_the_picture(viewport):
    """
    What is rendered changes when the mesh is hidden, and goes back to the
    same when it is shown.

    """
    viewport.frame_all()

    # -- What was shown last is drawn over anything at the same depth. Show the
    # -- mesh again before the first picture, so that it is last in both.
    viewport.items["body"].set_visibility(False)
    viewport.sync()
    viewport.items["body"].set_visibility(True)
    shown = np.asarray(viewport.canvas.draw()).copy()

    viewport.items["body"].set_visibility(False)
    hidden = np.asarray(viewport.canvas.draw()).copy()
    assert (shown != hidden).any()

    viewport.items["body"].set_visibility(True)
    np.testing.assert_array_equal(np.asarray(viewport.canvas.draw()), shown)


# ----------------------------------------------------------------------------------------------------------------------
def test_a_drag_leaves_out_what_is_hidden(viewport, app):
    """
    A region over the whole screen selects neither the vertices of a hidden
    mesh nor a hidden object.

    """
    tool = app.tool("select")
    tool.select_through = True
    selector = Selector(tool=tool, viewport=viewport)

    def everything(points):
        """
        Is a region with every point inside.

        Args:
            points: The screen positions.

        Returns:
            An array of True.

        """
        return np.ones(len(points), dtype=bool)

    root, child, body = (
        viewport.items[name]
        for name in ("root", "child", "body")
    )
    viewport.frame_all()
    viewport.canvas.draw()
    assert set(selector._objects_in_region(inside_region=everything)) == {root, child, body}
    assert set(selector._vertices_in_region(inside_region=everything)) == {body}

    child.set_visibility(False)
    body.set_visibility(False)
    viewport.canvas.draw()
    assert selector._objects_in_region(inside_region=everything) == [root]
    assert selector._vertices_in_region(inside_region=everything) == {}

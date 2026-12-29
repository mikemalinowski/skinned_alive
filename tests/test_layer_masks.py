"""
The masks of skin layers: how they combine, their locks, undo and saving, and the
panel and surfaces which show them.
"""
import numpy as np
import pygfx as gfx
import pytest
from Qt import QtWidgets
from rendercanvas.offscreen import OffscreenRenderCanvas

import skinned_alive
from skinned_alive.testing import add_to_stack, check_undo


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def scene():
    """
    Gives a scene, which must be kept alive while its items are used.

    """
    skinned_alive.undo_stack().clear()
    yield skinned_alive.Scene()
    skinned_alive.undo_stack().clear()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def skin(scene):
    """
    Gives the skin of a square. All of it is on the first bone, and an override
    layer above puts all of it on the second.

    Args:
        scene: The scene.

    """
    with skinned_alive.undo_suspended():
        mesh = scene.add_item("mesh")
        for position in ([0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]):
            mesh.add_vertex(position=position)
        mesh.add_face(vertex_ids=[0, 1, 2, 3])
        item = scene.add_item("skin")
        add_to_stack(mesh=mesh, deformer=item)
        skin = item.trait("skin")
        for _ in range(2):
            skin.add_bone(bone=scene.add_item("bone"))
        skin.set_weights(weights=[[1.0, 0.0]] * 4)
        skin.add_layer(layer_name="fix", layer_type="override")
        skin.set_active_layer("fix")
        skin.set_weights(weights=[[0.0, 1.0]] * 4)
    return skin


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("layer_type", ["override", "transparent"])
def test_a_mask_fades_a_layer_and_keeps_its_weights(skin, layer_type):
    """
    The mask multiplies the opacity and the alpha of both kinds of layer.

    Args:
        skin: The skin.
        layer_type: The type of the layer.

    """
    skin.add_layer(layer_name="top", layer_type=layer_type)
    skin.set_layer_alpha("fix", 0.0)
    skin.set_active_layer("top")
    skin.set_weights(weights=[[0.0, 1.0]] * 4)
    before = skin.weights_array()

    assert not skin.has_painted_mask()
    skin.edit_layer_mask(vertices=[0, 1], values=[0.0, 0.25])
    assert skin.has_painted_mask()
    np.testing.assert_allclose(skin.resolved_weights_array()[:, 1], [0.0, 0.25, 1.0, 1.0])

    skin.set_layer_alpha("top", 0.5)
    np.testing.assert_allclose(skin.resolved_weights_array()[:, 1], [0.0, 0.125, 0.5, 0.5])
    np.testing.assert_array_equal(skin.weights_array(), before)


# ----------------------------------------------------------------------------------------------------------------------
def test_an_edit_is_one_undo(skin):
    """
    Undo puts back the mask and redo changes it again.

    Args:
        skin: The skin.

    """
    steps = check_undo(lambda: skin.edit_layer_mask(vertices=[1], values=0.5), skin.item())
    assert steps == 1
    np.testing.assert_allclose(skin.layer_mask(), [1.0, 0.5, 1.0, 1.0])

    skinned_alive.undo_stack().undo()
    assert not skin.has_painted_mask()
    assert check_undo(skin.reset_layer_mask, skin.item()) == 0


# ----------------------------------------------------------------------------------------------------------------------
def test_locked_vertices_keep_their_mask(skin):
    """
    A locked vertex is given back as held back, whatever changes the mask.

    Args:
        skin: The skin.

    """
    skin.edit_layer_mask(vertices=[2], values=0.4)
    skin.set_vertices_locked(vertices=[2], locked=True)

    assert skin.edit_layer_mask(vertices=[1, 2], values=0.0).tolist() == [2]
    np.testing.assert_allclose(skin.layer_mask(), [1.0, 0.0, 0.4, 1.0])
    assert skin.invert_layer_mask().tolist() == [2]
    np.testing.assert_allclose(skin.layer_mask(), [0.0, 1.0, 0.4, 0.0])
    assert skin.reset_layer_mask().tolist() == [2]
    np.testing.assert_allclose(skin.layer_mask(), [1.0, 1.0, 0.4, 1.0])


# ----------------------------------------------------------------------------------------------------------------------
def test_the_base_layer_has_no_mask(skin):
    """
    Changing the mask of the base layer is refused, and changes nothing.

    Args:
        skin: The skin.

    """
    with pytest.raises(ValueError, match="base layer"):
        skin.edit_layer_mask(vertices=[0], values=0.0, layer_name="base")
    with pytest.raises(ValueError):
        skin.edit_layer_mask(vertices=[0], values=1.5)
    np.testing.assert_array_equal(skin.layer_mask(layer_name="base"), np.ones(4))
    assert not skin.has_painted_mask()


# ----------------------------------------------------------------------------------------------------------------------
def test_masks_are_saved(skin):
    """
    A mask comes back with the skin, and a file without masks shows every layer.

    Args:
        skin: The skin.

    """
    skin.edit_layer_mask(vertices=[0, 3], values=[0.0, 0.3])
    data = skin.serialise()

    skin.reset_layer_mask()
    skin.deserialise(data)
    np.testing.assert_allclose(skin.layer_mask(layer_name="fix"), [0.0, 1.0, 1.0, 0.3])

    for entry in data["layers"]:
        del entry["mask"]
    skin.deserialise(data)
    assert not skin.has_painted_mask(layer_name="fix")


# ----------------------------------------------------------------------------------------------------------------------
def test_the_layers_widget_marks_and_changes_masks(skin):
    """
    A layer with a painted mask is marked, and its menu resets and inverts it.

    Args:
        skin: The skin.

    """
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    widget = skin.ui()
    mark = widget._list.row_widgets("fix")[0]
    assert mark.isHidden()

    def entries(layer_name):
        menu = widget._create_row_menu(layer_name)
        entries.menu = menu
        return {
            action.text().split(" (")[0]: action
            for action in menu.actions()
        }

    assert not entries("base")["Invert Mask"].isEnabled()
    assert not entries("fix")["Reset Mask"].isEnabled()

    entries("fix")["Invert Mask"].trigger()
    assert not mark.isHidden()
    np.testing.assert_array_equal(skin.layer_mask(), np.zeros(4))

    entries("fix")["Reset Mask"].trigger()
    assert mark.isHidden()
    assert application is not None


# ----------------------------------------------------------------------------------------------------------------------
def test_the_surfaces_follow_the_skin(scene, skin):
    """
    One surface shows the weights of the selected bone, and the other the mask of
    the active layer.

    Args:
        scene: The scene.
        skin: The skin.

    """
    mesh = skin.item().trait("deformer").mesh()
    viewport = skinned_alive.viewport.Viewport(
        canvas=OffscreenRenderCanvas(size=(64, 64), pixel_ratio=1),
        scene=scene,
    )

    def shown():
        viewport.sync()
        return viewport.drawable(item=mesh, identifier="mesh").mesh._colouring

    viewport.display_settings.set(key="mesh.surface", value="mesh.selected_bone_weights")
    assert not len(shown()[1])
    scene.selection().select(type_identifier="bones", entries=skin.bones()[1])
    np.testing.assert_allclose(shown()[1], np.ones(4))
    skin.edit_layer_mask(vertices=[0], values=0.25)
    np.testing.assert_allclose(shown()[1], [0.25, 1.0, 1.0, 1.0])

    # -- The ramp is navy, yellow, orange and red, and follows the preferences. It is
    # -- only made again when they change.
    ramp = shown()[2]
    colours = np.asarray(ramp.texture.data)[[0, 85, 170, 255]]
    np.testing.assert_allclose(
        colours,
        [[0.03, 0.06, 0.28], [1.0, 0.86, 0.1], [1.0, 0.48, 0.04], [0.85, 0.05, 0.05]],
        atol=0.01,
    )
    skin.edit_layer_mask(vertices=[0], values=0.25)
    assert shown()[2] is ramp
    skinned_alive.preferences.set_preference(preference_id="skin.heat_ramp.colour_4", value=[0.0, 1.0, 0.0, 1.0])
    np.testing.assert_allclose(np.asarray(shown()[2].texture.data)[-1], [0.0, 1.0, 0.0])

    viewport.display_settings.set(key="mesh.surface", value="mesh.layer_mask")
    np.testing.assert_allclose(shown()[1], [0.25, 1.0, 1.0, 1.0])
    assert shown()[2] is gfx.cm.gray
    skin.set_active_layer("base")
    np.testing.assert_allclose(shown()[1], np.ones(4))
    viewport.close()


# ----------------------------------------------------------------------------------------------------------------------
def test_the_constant_surface_is_not_lit(scene, skin):
    """
    It is drawn in exactly the colour of the ramp, which the lit one is not, and going
    from one to the other keeps the mesh pickable.

    Args:
        scene: The scene.
        skin: The skin.

    """
    mesh = skin.item().trait("deformer").mesh()
    canvas = OffscreenRenderCanvas(size=(64, 64), pixel_ratio=1)
    viewport = skinned_alive.viewport.Viewport(canvas=canvas, scene=scene)
    scene.selection().select(type_identifier="bones", entries=skin.bones()[1])
    viewport.frame_all()
    red = np.array([0.85, 0.05, 0.05]) * 255

    def closest_to_red(surface):
        """
        Draws a surface.

        Args:
            surface: The identifier of the surface.

        Returns:
            How far the pixel nearest to the red of the ramp is from it.

        """
        viewport.display_settings.set(key="mesh.surface", value=surface)
        viewport.sync()
        assert viewport.drawable(item=mesh, identifier="mesh").mesh.world_object.material.pick_write
        pixels = np.asarray(canvas.draw())[..., :3].astype(float)
        return np.abs(pixels - red).max(axis=-1).min()

    assert closest_to_red(surface="mesh.selected_bone_weights_constant") <= 1.5
    assert closest_to_red(surface="mesh.selected_bone_weights") > 5
    assert closest_to_red(surface="mesh.selected_bone_weights_constant") <= 1.5
    viewport.close()

"""
Painting: the maths of each mode, strokes on weights and on masks, and Flood.
"""
import numpy as np
import pytest
from Qt import QtWidgets

import skinned_alive
from skinned_alive import preferences
from skinned_alive.testing import add_to_stack, check_undo

KINDS = skinned_alive.MessageKind


# ----------------------------------------------------------------------------------------------------------------------
class Painted:
    """
    Two strips of quads along x with a skin each, and what the tools say. The first
    strip is on the first bone, and the second on the second.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, app):
        """
        Builds the scene without recording it.

        Args:
            app: The app.

        """
        self.app = app
        self.messages = []
        app.message_sent.connect(self.messages.append)
        self.painting = skinned_alive.library("painting")
        self.meshes, self.skins = [], []
        with skinned_alive.undo_suspended():
            self.bones = [
                app.scene().add_item("bone")
                for _ in range(3)
            ]
            for index in range(2):
                mesh = app.scene().add_item("mesh")
                mesh.set_faces(
                    [
                        [float(x), float(y), float(index)]
                        for y in range(2)
                        for x in range(5)
                    ],
                    [
                        [x, x + 1, x + 6, x + 5]
                        for x in range(4)
                    ],
                )
                item = app.scene().add_item("skin")
                add_to_stack(mesh=mesh, deformer=item)
                for bone in self.bones[:2]:
                    item.add_bone(bone)
                item.set_weights([[1.0 - index, float(index)]] * 10)
                self.meshes.append(mesh)
                self.skins.append(item.trait("skin"))
            app.selection().select("bones", self.bones[1])

    # ------------------------------------------------------------------------------------------------------------------
    def choose(self, **settings):
        """
        Stores settings as the user would.

        Args:
            **settings: The names of PaintSettings and their values.

        """
        for name, value in settings.items():
            preferences.set_preference(
                preference_id=f"internal.painting.{name}",
                value=value,
            )

    # ------------------------------------------------------------------------------------------------------------------
    def flood(self, vertices=None):
        """
        Presses Flood.

        Args:
            vertices: The vertices of the first strip to select, or None.

        """
        if vertices is not None:
            with skinned_alive.undo_suspended():
                self.app.selection().select("vertices", {self.meshes[0]: vertices})
        self.app.tool("weight_flood").flood()

    # ------------------------------------------------------------------------------------------------------------------
    def set_weights(self, weights):
        """
        Sets all the weights of the first strip.

        Args:
            weights: The weights of each vertex.

        """
        with skinned_alive.undo_suspended():
            self.skins[0].set_weights(weights=weights)

    # ------------------------------------------------------------------------------------------------------------------
    def add_layer(self, layer_type="override"):
        """
        Adds an empty layer to the first strip and makes it active.

        Args:
            layer_type: The type of the layer.

        """
        with skinned_alive.undo_suspended():
            self.skins[0].add_layer(layer_name="fix", layer_type=layer_type)
            self.skins[0].set_active_layer("fix")


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def painted(app):
    """
    Gives the painted strips.

    Args:
        app: The app.

    """
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return Painted(app=app)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "settings, expected",
    [
        ({"mode": "replace", "value": 0.8, "strength": 1.0}, 0.8),
        ({"mode": "replace", "value": 0.8, "strength": 0.5}, 0.6),
        ({"mode": "add", "value": 0.5, "strength": 0.5}, 0.65),
        ({"mode": "remove", "value": 0.5, "strength": 0.5}, 0.15),
        ({"mode": "scale", "factor": 0.5, "strength": 0.5}, 0.3),
    ],
)
def test_each_mode_on_weights_and_masks(painted, settings, expected):
    """
    The same maths is used on both, from a value of 0.4.

    Args:
        painted: The strips.
        settings: The settings.
        expected: The value afterwards.

    """
    painted.choose(**settings)
    painted.set_weights([[0.6, 0.4]] * 10)
    painted.flood(vertices=[0, 3])
    np.testing.assert_allclose(painted.skins[0].weights_array()[[0, 1, 3], 1], [expected, 0.4, expected], atol=1e-6)

    painted.add_layer()
    painted.skins[0].edit_layer_mask(vertices=[0, 3], values=0.4)
    painted.choose(target="mask")
    painted.flood(vertices=[0, 3])
    np.testing.assert_allclose(painted.skins[0].layer_mask()[[0, 1, 3]], [expected, 1.0, expected], atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_removed_weight_goes_to_the_unlocked_bones_in_proportion(painted):
    """
    What the painted bone loses is shared by what the others had.

    Args:
        painted: The strips.

    """
    skin = painted.skins[0]
    with skinned_alive.undo_suspended():
        skin.add_bone(bone=painted.bones[2])
        skin.add_bone(bone=(locked := painted.app.scene().add_item("bone")))
        skin.set_weights(weights=[[0.1, 0.5, 0.2, 0.2]] * 10)
        skin.set_bone_locked(bone=locked, locked=True)
    painted.choose(mode="remove", value=0.3)
    painted.flood(vertices=[0])
    np.testing.assert_allclose(skin.weights_array()[0], [0.2, 0.2, 0.4, 0.2], atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_painting_an_empty_layer_starts_from_the_layers_below(painted):
    """
    A light touch on an override layer is light, rather than giving the bone the
    whole vertex. A vertex which would not change stays off the layer.

    Args:
        painted: The strips.

    """
    painted.add_layer()
    painted.choose(mode="add", value=0.3)
    painted.flood(vertices=[0])
    np.testing.assert_allclose(painted.skins[0].weights_array()[0], [0.7, 0.3], atol=1e-6)

    painted.choose(mode="remove")
    painted.flood(vertices=[4])
    assert not painted.skins[0].weights_array()[4].any()


# ----------------------------------------------------------------------------------------------------------------------
def test_painting_a_transparent_layer_keeps_it_see_through(painted):
    """
    The total on a transparent layer is its opacity, so nothing else is added.

    Args:
        painted: The strips.

    """
    painted.add_layer(layer_type="transparent")
    painted.choose(mode="add", value=0.3)
    painted.flood(vertices=[0])
    np.testing.assert_allclose(painted.skins[0].weights_array()[0], [0.0, 0.3], atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_smooth_averages_each_vertex_with_its_neighbours(painted):
    """
    The vertex counts once and the opposite corner of a quad does not. Smoothing
    needs no bone, changes no even area, and comes to rest with totals of one.

    Args:
        painted: The strips.

    """
    skin = painted.skins[0]
    first = np.array([1.0, 1.0, 0.0, 0.0, 0.0] * 2)
    painted.set_weights(np.column_stack([first, 1.0 - first]).tolist())
    painted.choose(mode="smooth")
    painted.app.selection().clear("bones")

    painted.flood(vertices=[0, 1, 4])
    np.testing.assert_allclose(skin.weights_array()[:5, 0], [1.0, 0.75, 0.0, 0.0, 0.0], atol=1e-6)

    for _ in range(40):
        painted.flood(vertices=list(range(10)))
    np.testing.assert_allclose(skin.weights_array().sum(axis=1), np.ones(10), atol=1e-5)


# ----------------------------------------------------------------------------------------------------------------------
def test_smooth_fits_round_locks_and_the_influence_limit(painted):
    """
    A locked weight stays, no vertex goes over the limit, and nothing counts as
    held back.

    Args:
        painted: The strips.

    """
    skin = painted.skins[0]
    preferences.set_preference(preference_id="skin.influences.max", value=2)
    with skinned_alive.undo_suspended():
        skin.add_bone(bone=painted.bones[2])
        weights = np.zeros((10, 3))
        weights[[0, 5], 0] = 1.0
        weights[[1, 6], 1] = 1.0
        weights[[2, 3, 4, 7, 8, 9], 2] = 1.0
        weights[1] = [0.0, 0.4, 0.6]
        skin.set_weights(weights=weights.tolist())
        skin.set_cells_locked(vertices=[1], bone=painted.bones[1], locked=True)
    painted.choose(mode="smooth")
    painted.flood(vertices=[1, 6])

    after = skin.weights_array()
    assert after[1, 1] == pytest.approx(0.4)
    assert (np.count_nonzero(after, axis=1) <= 2).all()
    np.testing.assert_allclose(after.sum(axis=1), np.ones(10), atol=1e-6)
    assert painted.messages[-1].kind is KINDS.SUCCESS


# ----------------------------------------------------------------------------------------------------------------------
def test_a_flood_is_one_undo_over_every_visible_mesh(painted):
    """
    With nothing selected every visible mesh is flooded, and a hidden one is not. A
    bone a skin does not use yet is added.

    Args:
        painted: The strips.

    """
    painted.app.selection().select("bones", painted.bones[2])
    items = [
        skin.item()
        for skin in painted.skins
    ]
    assert check_undo(painted.flood, *items) == 1
    for skin in painted.skins:
        np.testing.assert_allclose(skin.weights_array()[:, 2], np.ones(10))
    assert "20 vertices" in painted.messages[-1].text

    skinned_alive.undo_stack().undo()
    with skinned_alive.undo_suspended():
        painted.meshes[1].set_visibility(visible=False)
    painted.flood()
    assert painted.skins[0].weights_array()[:, 2].all()
    assert len(painted.skins[1].bones()) == 2


# ----------------------------------------------------------------------------------------------------------------------
def test_a_flood_says_what_was_held_back(painted):
    """
    A locked vertex is counted, and does not change.

    Args:
        painted: The strips.

    """
    painted.skins[0].set_vertices_locked(vertices=[1], locked=True)
    painted.flood(vertices=[0, 1])
    assert painted.messages[-1].kind is KINDS.PARTIAL
    assert "1 held back" in painted.messages[-1].text
    np.testing.assert_allclose(painted.skins[0].weights_array()[:2, 1], [1.0, 0.0])


# ----------------------------------------------------------------------------------------------------------------------
def test_a_flood_is_refused_with_a_reason(painted):
    """
    Without a bone there is nothing to paint, and the base layer has no mask.

    Args:
        painted: The strips.

    """
    before = painted.skins[0].weights_array()
    painted.app.selection().clear("bones")
    painted.flood()
    assert painted.messages[-1].kind is KINDS.REFUSAL
    assert "bone" in painted.messages[-1].text

    painted.choose(target="mask")
    painted.flood()
    assert painted.messages[-1].kind is KINDS.REFUSAL
    assert "base layer" in painted.messages[-1].text
    np.testing.assert_array_equal(painted.skins[0].weights_array(), before)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("target", ["weights", "mask"])
def test_a_stroke_can_be_cancelled(painted, target):
    """
    A cancelled stroke leaves the skin as it was, with no bone added and nothing to
    undo.

    Args:
        painted: The strips.
        target: What is painted.

    """
    painted.add_layer()
    skin = painted.skins[0]

    def paint():
        stroke = painted.painting.stroke(
            skin=skin,
            bone=painted.bones[2],
            target=target,
            averages=painted.painting.neighbour_averages(mesh=painted.meshes[0]),
        )
        settings = painted.painting.settings()._replace(target=target, value=0.5)
        for _ in range(3):
            stroke.dab(vertices=[0, 1], falloff=np.array([1.0, 0.5]), settings=settings)
        assert skin.has_painted_mask() if target == "mask" else skin.weights_array().any()
        stroke.cancel()

    assert check_undo(paint, skin.item()) == 0
    assert not skin.has_painted_mask()
    assert not skin.weights_array().any()
    assert len(skin.bones()) == 2


# ----------------------------------------------------------------------------------------------------------------------
def test_inverting(painted):
    """
    Adding and removing swap, replacing uses one minus the value and the rest stay.

    Args:
        painted: The strips.

    """
    settings = painted.painting.settings()._replace(value=0.2)
    inverted = painted.painting.inverted
    assert inverted(settings=settings).value == pytest.approx(0.8)
    assert inverted(settings=settings._replace(mode="add")).mode == "remove"
    assert inverted(settings=settings._replace(mode="remove")).mode == "add"
    assert inverted(settings=settings._replace(mode="scale")) == settings._replace(mode="scale")

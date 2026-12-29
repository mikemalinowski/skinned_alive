"""
Takes off the weights which make next to no difference. What counts is how far a bone
moves a vertex, rather than what its weight is on a layer.
"""
from typing import Any

import numpy as np
from Qt import QtWidgets

import skinned_alive
from skinned_alive import preferences, resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

THRESHOLD = "internal.optimise_skin.threshold"
DEFAULT_THRESHOLD = 0.01125

# -- Weights are not exact, and one of 0.01 is not to count as less than 0.01
TOLERANCE = 1e-6


# ----------------------------------------------------------------------------------------------------------------------
class OptimiseSkinTool(skinned_alive.Tool):
    """
    Moves each bone and measures how far the vertices go with it. A bone which moves a
    vertex by less than the threshold, as a proportion of how far it went itself, has
    its weight taken off that vertex.
    """
    identifier = "optimise_skin"
    required_libraries = ["skinning"]
    label = "Optimise Skin"
    expose_to_domains = ["skinning"]
    order = 96

    # -- Registered when the plugin loads
    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=THRESHOLD,
            label="Optimise Skin Threshold",
            default_value=DEFAULT_THRESHOLD,
            ui_type="float",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any):
        """
        Registers what the user can choose keys for.

        Args:
            application: The App.

        """
        super().__init__(application)
        # -- With no keys until the user chooses some
        self.application().shortcuts.register_shortcut(
            identifier="tool.optimise_skin.optimise",
            callable_object=self.optimise,
            label="Optimise Skin",
        )

    # ------------------------------------------------------------------------------------------------------------------
    def optimise(self, *args: Any) -> None:
        """
        Optimises the active layer of each skin, as one undo step. This is for the
        selected vertices, or for all of them on every visible skin when none are
        selected.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        found = skinned_alive.library("skinning").selected_or_visible_skins(scene=self.application().scene())
        if not found:
            self.send_message(
                text="There are no skinned vertices to optimise",
                kind=skinned_alive.MessageKind.REFUSAL,
            )
            return

        threshold = float(preferences.get_preference(preference_id=THRESHOLD))
        removed, changed, locked, on_other_layers = 0, 0, 0, 0
        with skinned_alive.undo_chunk("Optimise skin"):
            for skin, vertices in found:
                counts = self._optimise_skin(
                    skin=skin,
                    vertices=vertices,
                    threshold=threshold,
                )
                removed += counts[0]
                changed += counts[1]
                locked += counts[2]
                on_other_layers += counts[3]

        text = f"No bone moves a vertex by less than {threshold:g}"
        if removed:
            text = (
                f"Removed {removed:,} {'weight' if removed == 1 else 'weights'} from "
                f"{changed:,} {'vertex' if changed == 1 else 'vertices'}"
            )
        elif locked or on_other_layers:
            text = "Removed no weights"

        warnings = []
        if locked:
            warnings.append(f"{locked:,} kept by locks")
        if on_other_layers:
            warnings.append(f"{on_other_layers:,} on other layers")
        self.send_message(
            **skinned_alive.library("skinning").edit_message(
                text=text,
                warnings=warnings,
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def ui(self, domain: type[skinned_alive.Domain] | None = None) -> QtWidgets.QWidget:
        """
        Builds the widget for this tool.

        Args:
            domain: The domain it is shown in, or None.

        Returns:
            The widget.

        """
        colour = theme.domain_colour([domain.identifier] if domain else self.expose_to_domains)
        container = library.tool_container(label="Optimise", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "optimise_skin")
        button = library.ColourButton(
            label="Optimise Skin",
            colour=colour,
            icon_path=resources.icon("optimise_skin"),
            tool_tip=(
                "Take off the weights of bones which hardly move a vertex, on the\n"
                "active layer. This is for the selected vertices, or for every\n"
                "visible skin when none are selected"
            ),
        )
        button.setProperty("skinned_alive_tooltip", "optimise_skin")
        button.clicked.connect(self.optimise)
        button.follow_shortcut(
            shortcuts=self.application().shortcuts,
            identifier="tool.optimise_skin.optimise",
        )
        container.add_widget(button, label="Optimise Skin")
        container.add_widget(
            library.number_setting(
                preference_id=THRESHOLD,
                label="Threshold",
                colour=colour,
                min_value=0.0001,
                max_value=0.5,
                icon_path=resources.icon("tolerance"),
                tool_tip=(
                    "How far a vertex has to move when a bone moves by one unit,\n"
                    "for the bone to keep its weight"
                ),
                logarithmic=True,
                reset_value=DEFAULT_THRESHOLD,
                decimals=4,
            ),
            label="Threshold",
        )
        return container

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _optimise_skin(skin: Any, vertices: np.ndarray, threshold: float) -> tuple[int, int, int, int]:
        """
        Takes the weights which are under the threshold off the active layer of a skin.
        What each vertex adds up to on the layer stays the same.

        Args:
            skin: The skin trait.
            vertices: The vertices to look at.
            threshold: The least a vertex has to move, for a bone which moves by one.

        Returns:
            How many weights were removed, from how many vertices, how many were kept by
            locks, and how many are left on the other layers.

        """
        bones = skin.bones()
        if not bones:
            return 0, 0, 0, 0

        def is_low() -> np.ndarray:
            """
            Measures which bones do too little. The one which does the most is never one
            of them, as a vertex needs something to follow.

            Returns:
                A bool for each vertex and bone.

            """
            movement = skin.measure_bone_movement(vertices=vertices)
            is_most = movement == movement.max(axis=1, keepdims=True)
            return (movement > 0.0) & (movement < threshold - TOLERANCE) & ~is_most

        weights = skin.weights_for(vertices=vertices, bones=bones)
        is_locked = skin.locked_weights_for(vertices=vertices, bones=bones)
        is_wanted = is_low() & (weights > 0.0)
        locked_count = np.count_nonzero(is_wanted & is_locked)
        is_removed = is_wanted & ~is_locked

        # -- Shared between the bones which are left, by what they have
        is_left = (weights > 0.0) & ~is_removed & ~is_locked
        left = np.where(is_left, weights, 0.0).sum(axis=1)
        taken = np.where(is_removed, weights, 0.0).sum(axis=1)
        if skin.layer_sums_to_one(layer_name=skin.active_layer()):
            # -- With every other bone locked there is nowhere for the weight to go
            locked_count += np.count_nonzero(is_removed[left == 0.0])
            is_removed[left == 0.0] = False
        scale = 1.0 + np.divide(taken, left, out=np.zeros_like(taken), where=left > 0.0)

        changes = np.flatnonzero(is_removed.any(axis=1))
        if len(changes):
            result = np.where(is_left, weights * scale[:, np.newaxis], weights)
            result[is_removed] = 0.0
            skin.edit_weights(
                vertices=vertices[changes],
                bones=bones,
                weights=result[changes],
            )

        # -- Only the active layer is changed, so measure again for what the others do
        other_count = 0
        if len(skin.layers()) > 1:
            other_count = np.count_nonzero(is_low() & ~is_locked)
        return int(is_removed.sum()), len(changes), int(locked_count), int(other_count)

"""
Applies the limit on how many bones a vertex can have. The limit itself is a
preference, which every other way of changing weights follows as well.
"""
from typing import Any

import numpy as np
from Qt import QtWidgets

import skinned_alive
from skinned_alive import resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

# -- Declared by the skin trait
LIMIT = "skin.influences.max"


# ----------------------------------------------------------------------------------------------------------------------
class BoneLimitTool(skinned_alive.Tool):
    """
    Takes the smallest weights off vertices which have too many bones.
    """
    identifier = "bone_limit"
    required_libraries = ["skinning"]
    label = "Bone Per Vertex Limit"
    expose_to_domains = ["skinning"]
    order = 95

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
            identifier="tool.bone_limit.apply",
            callable_object=self.apply,
            label="Apply Bone Per Vertex Limit",
        )

    # ------------------------------------------------------------------------------------------------------------------
    def apply(self, *args: Any) -> None:
        """
        Applies the limit to the active layer of each skin, as one undo step. This
        is for the selected vertices, or for all of them on every visible skin when
        none are selected.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        found = skinned_alive.library("skinning").selected_or_visible_skins(scene=self.application().scene())
        if not found:
            self.send_message(
                text="There are no skinned vertices to limit",
                kind=skinned_alive.MessageKind.REFUSAL,
            )
            return

        changed, locked, combined = 0, 0, 0
        with skinned_alive.undo_chunk("Apply bone limit"):
            for skin, vertices in found:
                changed += len(skin.apply_influence_limit(vertices=vertices))
                locked += len(np.intersect1d(skin.vertices_over_influence_limit(), vertices))

                # -- Each layer keeps to the limit by itself, and only one is changed
                if len(skin.layers()) > 1:
                    combined += len(np.intersect1d(skin.vertices_over_influence_limit(resolved=True), vertices))

        limit = found[0][0].influence_limit()
        bones = "1 bone" if limit == 1 else f"{limit} bones"
        text = f"No vertex needed limiting to {bones}"
        if changed:
            text = f"Limited {changed:,} {'vertex' if changed == 1 else 'vertices'} to {bones}"

        warnings = []
        if locked:
            warnings.append(f"{locked:,} still over it because of locks")
        if combined:
            warnings.append(f"{combined:,} over it once the layers are combined")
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
        container = library.tool_container(label="Limit", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "bone_limit")
        button = library.ColourButton(
            label="Apply Bone Per Vertex Limit",
            colour=colour,
            icon_path=resources.icon("bone_limit"),
            tool_tip=(
                "Take the smallest weights off vertices with too many bones, on\n"
                "the active layer. This is for the selected vertices, or for every\n"
                "visible skin when none are selected"
            ),
        )
        button.setProperty("skinned_alive_tooltip", "bone_limit")
        button.clicked.connect(self.apply)
        button.follow_shortcut(
            shortcuts=self.application().shortcuts,
            identifier="tool.bone_limit.apply",
        )
        container.add_widget(button, label="Apply Bone Per Vertex Limit")
        container.add_widget(
            library.number_setting(
                preference_id=LIMIT,
                label="Bone Per Vertex Limit",
                colour=colour,
                min_value=1,
                max_value=32,
                icon_path=resources.icon("bone_count"),
                tool_tip=(
                    "How many bones can have weight on a vertex. Painting and every\n"
                    "other weight tool keep to it as well"
                ),
                whole=True,
            ),
            label="Bone Per Vertex Limit",
        )
        return container

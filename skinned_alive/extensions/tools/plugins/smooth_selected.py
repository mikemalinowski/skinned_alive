"""
Smooths the weights of the selected vertices in one go. The smoothing itself is in
the skinning library, so that other tools can use it.
"""
from typing import Any

from Qt import QtWidgets

import skinned_alive
from skinned_alive import preferences, resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

STRENGTH = "internal.smooth_selected.strength"


# ----------------------------------------------------------------------------------------------------------------------
class SmoothSelectedTool(skinned_alive.Tool):
    """
    Moves the weights of the selected vertices towards those of their neighbours.
    """
    identifier = "smooth_selected"
    required_libraries = ["skinning"]
    label = "Smooth Selected"
    expose_to_domains = ["skinning"]

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=STRENGTH,
            label="Smooth Selected Strength",
            default_value=0.5,
            ui_type="float",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def smooth(self, *args: Any) -> None:
        """
        Smooths the selected vertices once on every skin, as one undo step.
        Locked bones and vertices are left alone.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        skinning = skinned_alive.library("skinning")
        found = skinning.skins_in_selection(selection=self.application().selection())
        if not found:
            self.send_message(
                text="Select some skinned vertices",
                kind=skinned_alive.MessageKind.REFUSAL,
            )
            return

        strength = preferences.get_preference(preference_id=STRENGTH)
        with skinned_alive.undo_chunk("Smooth weights"):
            for skin, vertices in found:
                skinning.smooth(
                    skin=skin,
                    vertices=vertices,
                    amounts=strength,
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
        container = library.tool_container(label="Smooth", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "smooth_selected")
        button = library.ColourButton(
            label="Smooth Selected",
            colour=colour,
            icon_path=resources.icon("smooth"),
            tool_tip="Smooth the weights of the selected vertices once",
        )
        button.setProperty("skinned_alive_tooltip", "smooth_selected")
        button.clicked.connect(self.smooth)
        container.add_widget(button, label="Smooth Selected")
        container.add_widget(
            library.number_setting(
                preference_id=STRENGTH,
                label="Smooth Strength",
                colour=colour,
                min_value=0.0,
                max_value=1.0,
                icon_path=resources.icon("paint_strength"),
                tool_tip="How far to move towards the neighbours",
            ),
            label="Smooth Strength",
        )
        return container

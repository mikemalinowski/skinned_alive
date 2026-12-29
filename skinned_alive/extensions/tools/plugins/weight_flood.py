"""
Paints every selected vertex at once, with the settings of the brush.
"""
from typing import Any

import numpy as np
from Qt import QtWidgets

import skinned_alive
from skinned_alive import resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class WeightFloodTool(skinned_alive.Tool):
    """
    Floods the selected vertices of every visible skinned mesh, or all of their
    vertices when none are selected.
    """
    identifier = "weight_flood"
    required_libraries = ["skinning", "painting"]
    label = "Flood"
    expose_to_domains = ["painting"]
    order = 20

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
            identifier="tool.weight_flood.flood",
            callable_object=self.flood,
            label="Flood",
        )

    # ------------------------------------------------------------------------------------------------------------------
    def flood(self, *args: Any) -> None:
        """
        Paints with the full strength on every vertex, as one undo step.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        painting = skinned_alive.library("painting")
        settings = painting.settings()
        selection = self.application().selection()
        bone = skinned_alive.library("skinning").last_selected_bone(selection=selection)

        found = self._skins_to_flood(selection=selection)
        reason = painting.refusal(
            skins=[
                skin
                for _, skin, _ in found
            ],
            bone=bone,
            settings=settings,
        )
        if reason:
            self.send_message(text=reason, kind=skinned_alive.MessageKind.REFUSAL)
            return

        count, held_back = 0, 0
        averages = {}
        with skinned_alive.undo_chunk("Flood"):
            for mesh, skin, vertices in found:
                if not painting.can_paint(skin=skin, settings=settings):
                    continue
                if mesh not in averages:
                    averages[mesh] = painting.neighbour_averages(mesh=mesh)
                stroke = painting.stroke(
                    skin=skin,
                    bone=bone,
                    target=settings.target,
                    averages=averages[mesh],
                )
                stroke.dab(
                    vertices=vertices,
                    falloff=1.0,
                    settings=settings,
                )
                changed, held = stroke.commit()
                count += changed
                held_back += held

        self.send_message(
            **painting.stroke_message(
                text=f"Flooded {count:,} {'vertex' if count == 1 else 'vertices'}",
                held_back=held_back,
                settings=settings,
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
        container = library.tool_container(label="Flood", colour=colour)
        container.setProperty("skinned_alive_tooltip", "weight_flood")
        button = library.ColourButton(
            label="Flood",
            colour=colour,
            icon_path=resources.icon("flood"),
            tool_tip="Paint every selected vertex at once with the settings of the brush,\n"
                     "or every visible skinned mesh when no vertices are selected",
        )
        button.setProperty("skinned_alive_tooltip", "weight_flood")
        button.clicked.connect(self.flood)
        button.follow_shortcut(
            shortcuts=self.application().shortcuts,
            identifier="tool.weight_flood.flood",
        )
        container.add_widget(button, label="Flood")
        return container

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _skins_to_flood(selection: Any) -> list[tuple]:
        """
        Finds what a flood is for.

        Args:
            selection: The selection of the scene.

        Returns:
            A list of (mesh item, skin trait, vertex ids).

        """
        visible = skinned_alive.library("skinning").visible_skins(scene=selection.scene())
        selected = selection.get("vertices")
        chosen = [
            (mesh, skin, selected[mesh])
            for mesh, skins in visible
            if mesh in selected
            for skin in skins
        ]
        if chosen or selected:
            return chosen
        return [
            (mesh, skin, np.arange(mesh.trait("mesh").vertex_count()))
            for mesh, skins in visible
            for skin in skins
        ]

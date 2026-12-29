"""
Adds every bone in the scene to every skin in it, so that any of them can be given
weight. No weight changes, so no mesh does either.
"""
from typing import Any

from Qt import QtWidgets

import skinned_alive
from skinned_alive import resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class AddAllBonesToAllSkinsTool(skinned_alive.Tool):
    """
    Adds every bone to every skin, without changing any weights.
    """
    identifier = "add_all_bones_to_all_skins"
    label = "Add All Bones To All Skins"
    expose_to_domains = ["skinning"]
    order = 97

    # ------------------------------------------------------------------------------------------------------------------
    def add(self, *args: Any) -> None:
        """
        Adds the bones each skin does not have yet, with no weight, as one undo step.
        What is selected or hidden makes no difference. A skin which deforms no mesh
        is left out, as there is nothing to bind the bones to.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        scene = self.application().scene()
        bones = scene.all_with_trait("bone")
        items = scene.all_with_trait("skin")
        skins = [
            item.trait("skin")
            for item in items
            if item.trait("deformer").mesh() is not None
        ]
        if not bones or not skins:
            self.send_message(
                text="There are no skins on a mesh" if bones else "There are no bones",
                kind=skinned_alive.MessageKind.REFUSAL,
            )
            return

        with skinned_alive.undo_chunk("Add all bones to all skins"):
            added = [
                len(skin.add_bones(bones=bones))
                for skin in skins
            ]

        changed = sum(
            count > 0
            for count in added
        )
        text = "Every skin already has every bone"
        if changed:
            text = f"Added the missing bones to {changed:,} {'skin' if changed == 1 else 'skins'}"

        left_out = len(items) - len(skins)
        if left_out:
            text += f", {left_out:,} left out as {'it has' if left_out == 1 else 'they have'} no mesh"
        self.send_message(
            text=text,
            kind=skinned_alive.MessageKind.PARTIAL if left_out else skinned_alive.MessageKind.SUCCESS,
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
        container = library.tool_container(label="Bones", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "add_all_bones_to_all_skins")
        button = library.ColourButton(
            label=self.label,
            colour=colour,
            icon_path=resources.icon("bones_to_skins"),
            tool_tip="Add every bone in the scene to every skin in it. No weights change",
        )
        button.setProperty("skinned_alive_tooltip", "add_all_bones_to_all_skins")
        button.clicked.connect(self.add)
        container.add_widget(button, label=self.label)
        return container

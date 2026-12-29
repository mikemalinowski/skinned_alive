"""
Turns the selected bones at rest so that one axis points down the chain and another
leans up. The joints stay where they are, and no mesh changes at rest.
"""
from typing import Any

from Qt import QtWidgets

import skinned_alive
from skinned_alive import preferences, resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

# -- Build Chain uses these too, which it aligns its bones by when it finishes
FORWARD_AXIS = "internal.align_axis.forward_axis"
UP_AXIS = "internal.align_axis.up_axis"


# ----------------------------------------------------------------------------------------------------------------------
class AlignAxisTool(skinned_alive.Tool):
    """
    Aligns bones on their base layer, whichever layer is active.
    """
    identifier = "align_axis"
    required_libraries = ["transforms"]
    label = "Align Axis"
    expose_to_domains = ["transformation"]
    order = 140

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=FORWARD_AXIS,
            label="Bone Forward Axis",
            default_value="+X",
            ui_type="string",
        ),
        skinned_alive.preferences.Preference(
            preference_id=UP_AXIS,
            label="Bone Up Axis",
            default_value="+Y",
            ui_type="string",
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
            identifier="tool.align_axis.align",
            callable_object=self.align,
            label="Align Axis",
        )

    # ------------------------------------------------------------------------------------------------------------------
    def align(self, *args: Any) -> None:
        """
        Aligns the selected bones.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        transforms = skinned_alive.library("transforms")
        bones = self.application().selection().items("bones")
        forward_axis = preferences.get_preference(preference_id=FORWARD_AXIS)
        up_axis = preferences.get_preference(preference_id=UP_AXIS)
        reason = self._refusal(
            bones=bones,
            forward_axis=forward_axis,
            up_axis=up_axis,
        )
        if reason:
            self.send_message(text=reason, kind=skinned_alive.MessageKind.REFUSAL)
            return

        transforms.align_bones(
            bones=bones,
            forward_axis=forward_axis,
            up_axis=up_axis,
        )

        text = f"Aligned {transforms.names_text(items=bones)} at rest"
        is_posed = any(
            bone.matrix(layer_name=layer_name) != skinned_alive.lib.Matrix4()
            for bone in bones
            for layer_name in bone.trait("transform").layers()[1:]
        )
        if is_posed:
            text = f"{text}, so their poses on the layers above now turn about the new axes"
        self.send_message(
            text=text,
            kind=skinned_alive.MessageKind.PARTIAL if is_posed else skinned_alive.MessageKind.SUCCESS,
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
        container = library.tool_container(label="Align", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "align_axis")
        button = library.ColourButton(
            label="Align Axis",
            colour=colour,
            icon_path=resources.icon("align_axis"),
            tool_tip="Turn the selected bones at rest, to point down the chain",
        )
        button.setProperty("skinned_alive_tooltip", "align_axis")
        button.clicked.connect(self.align)
        button.follow_shortcut(
            shortcuts=self.application().shortcuts,
            identifier="tool.align_axis.align",
        )
        container.add_widget(button, label="Align Axis")
        for preference_id, label, tool_tip in (
            (FORWARD_AXIS, "Bone Forward Axis", "The axis which points at the next bone"),
            (UP_AXIS, "Bone Up Axis", "The axis which leans up"),
        ):
            container.add_widget(
                library.choice_setting(
                    preference_id=preference_id,
                    label=label,
                    choices={
                        axis: axis
                        for axis in skinned_alive.library("transforms").AXES
                    },
                    colour=colour,
                    tool_tip=tool_tip,
                    help_page="bone_axes",
                ),
                label=label,
            )
        return container

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _refusal(bones: list, forward_axis: str, up_axis: str) -> str:
        """
        Says why nothing can be aligned.

        Args:
            bones: The selected bones.
            forward_axis: The axis which points down the chain.
            up_axis: The axis which leans up.

        Returns:
            The reason, or empty when they can be.

        """
        transforms = skinned_alive.library("transforms")
        if not bones:
            return "Select the bones to align"
        if transforms.are_same_axis(forward_axis, up_axis):
            return "The forward axis and the up axis are the same, so change one of them"

        # -- The children are put back where they were, so they change as well
        changed = dict.fromkeys(
            [
                *bones,
                *(
                    child
                    for bone in bones
                    for child in bone.children()
                    if child.has_trait("transform")
                ),
            ],
        )
        driven = [
            item
            for item in changed
            if transforms.is_layer_driven(item=item, layer_name=item.trait("transform").base_layer)
        ]
        if driven:
            return f"{transforms.names_text(items=driven)} can not be moved, as something else drives it"
        return ""

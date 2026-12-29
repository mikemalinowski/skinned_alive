"""
Expands or contracts the selected vertices by one step along the edges of their meshes.
"""
from typing import Any

import numpy as np
from Qt import QtWidgets

import skinned_alive
from skinned_alive import resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class ResizeSelectionTool(skinned_alive.Tool):
    """
    Selects the vertices beside the selected ones as well, or deselects those round the
    edge of the selection.
    """
    identifier = "resize_selection"
    required_libraries = ["topology"]
    label = "Resize Selection"
    expose_to_domains = ["selection"]
    order = 20

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args: Any, **kwargs: Any):
        """
        Registers the shortcuts, which work whichever domain is active. The plus key
        needs shift on some keyboards and not on others.

        Args:
            *args: Passed on to Tool.
            **kwargs: Passed on to Tool.

        """
        super().__init__(*args, **kwargs)
        for identifier, keys, function, label in (
            ("tool.resize_selection.expand", ["+", "shift++", "="], self.expand, "Expand the selection"),
            ("tool.resize_selection.contract", ["-"], self.contract, "Contract the selection"),
        ):
            self.application().shortcuts.register_shortcut(
                identifier=identifier,
                callable_object=function,
                default_keys=keys,
                label=label,
            )

    # -- Operations
    # ------------------------------------------------------------------------------------------------------------------
    def expand(self, *args: Any) -> None:
        """
        Adds the neighbours of the selected vertices to the selection, on every mesh
        which has some selected, as one undo step.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        self._change(change=skinned_alive.library("topology").expanded)

    # ------------------------------------------------------------------------------------------------------------------
    def contract(self, *args: Any) -> None:
        """
        Deselects every vertex which has a neighbour that is not selected, on every
        mesh which has some selected, as one undo step. A surface which is selected
        whole stays so.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        self._change(change=skinned_alive.library("topology").contracted)

    # -- Ui
    # ------------------------------------------------------------------------------------------------------------------
    def ui(self, domain: type[skinned_alive.Domain] | None = None) -> QtWidgets.QWidget:
        """
        Builds the widget for this tool, with a button for each operation.

        Args:
            domain: The domain it is shown in, or None.

        Returns:
            The widget.

        """
        colour = theme.domain_colour([domain.identifier] if domain else self.expose_to_domains)
        container = library.tool_container(label="Resize", colour=colour)
        container.setProperty("skinned_alive_tooltip", self.identifier)
        container.setProperty(
            "skinned_alive_shortcuts",
            [
                "tool.resize_selection.expand",
                "tool.resize_selection.contract",
            ],
        )
        for action, icon, label, tool_tip, function in (
            (
                "expand",
                "expand_selection",
                "Expand Selection",
                "Select the vertices beside the selected ones as well",
                self.expand,
            ),
            (
                "contract",
                "contract_selection",
                "Contract Selection",
                "Deselect the vertices round the edge of the selection",
                self.contract,
            ),
        ):
            button = library.ColourButton(
                label=label,
                colour=colour,
                icon_path=resources.icon(icon),
                tool_tip=tool_tip,
            )
            button.follow_shortcut(
                shortcuts=self.application().shortcuts,
                identifier=f"tool.resize_selection.{action}",
            )
            button.clicked.connect(function)
            container.add_widget(button, label=label)
        return container

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _change(self, change: Any) -> None:
        """
        Changes which vertices are selected on each mesh which has some selected.

        Args:
            change: Given a mesh trait and the selected vertices, gives those to select.

        """
        selection = self.application().selection()
        selected = selection.get("vertices")
        if not selected:
            self.send_message(
                text="Select some vertices",
                kind=skinned_alive.MessageKind.REFUSAL,
            )
            return

        changed = {
            item: change(mesh=item.trait("mesh"), vertices=vertices)
            for item, vertices in selected.items()
        }

        # -- Nothing is recorded when there is nowhere further to go
        if all(
            np.array_equal(changed[item], vertices)
            for item, vertices in selected.items()
        ):
            return
        selection.select(type_identifier="vertices", entries=changed)

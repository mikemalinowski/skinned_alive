"""
Moves the camera to what matters: everything in the scene, or what is selected.
The camera goes on looking the same way.
"""
import numpy as np
from Qt import QtCore, QtWidgets

import skinned_alive
from skinned_alive import resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class FocusTool(skinned_alive.Tool):
    """
    Moves the camera to see everything which is drawn, or what is selected.
    """
    identifier = "view_focus"
    label = "Focus"

    # -- The shortcuts work whichever domain is active
    expose_to_domains = ["selection"]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args, **kwargs):
        """
        Registers a shortcut for each of the two operations.

        Args:
            *args: Passed on to Tool.
            **kwargs: Passed on to Tool.

        """
        super().__init__(*args, **kwargs)
        shortcuts = self.application().shortcuts
        shortcuts.register_shortcut(
            identifier="tool.view_focus.all",
            callable_object=self.focus_all,
            default_keys=["a"],
            label="See everything",
        )
        shortcuts.register_shortcut(
            identifier="tool.view_focus.selection",
            callable_object=self.focus_selection,
            default_keys=["f"],
            label="See the selection",
        )

    # -- Operations
    # ------------------------------------------------------------------------------------------------------------------
    def focus_all(self) -> None:
        """
        Moves the camera of the active viewport to see everything drawn. What is
        hidden is not counted.

        """
        viewport = self.application().active_viewport()
        if viewport is not None:
            viewport.frame_all(keep_direction=True)

    # ------------------------------------------------------------------------------------------------------------------
    def focus_selection(self) -> None:
        """
        Moves the camera of the active viewport to what was selected last: the
        vertices if those were, or else the items. With nothing selected it sees
        everything, and with only things which are nowhere, such as a material, it
        stays where it is.

        """
        viewport = self.application().active_viewport()
        if viewport is None:
            return

        selection = self.application().selection()
        type_identifier = selection.last_type()
        if type_identifier is None:
            self.focus_all()
            return

        viewport.frame_points(
            points=[
                point
                for item, components in selection.get(type_identifier).items()
                for point in self._points(
                    item=item,
                    vertices=components if type_identifier == "vertices" else None,
                )
            ],
        )

    # -- Ui
    # ------------------------------------------------------------------------------------------------------------------
    def ui(self, domain: type[skinned_alive.Domain] | None = None) -> QtWidgets.QWidget:
        """
        Builds the widget for this tool, with a button for each operation.

        Args:
            domain: The domain it is shown in, whose colour it takes, or None
                for the main domain of the tool.

        Returns:
            The widget.

        """
        colour = theme.domain_colour([domain.identifier] if domain else self.expose_to_domains)
        container = library.BorderedContainer(
            border_colour=theme.mixed(colour=colour, background=theme.PANEL, amount=0.4),
            background_colour=theme.PANEL,
            orientation=QtCore.Qt.Vertical,
            spacing=2,
            margin=2,
            label="Focus",
            label_location=QtCore.Qt.AlignLeft,
        )
        container.setProperty("skinned_alive_tooltip", "view_focus")

        container.setProperty("skinned_alive_shortcuts", ["tool.view_focus.all", "tool.view_focus.selection"])
        shortcuts = self.application().shortcuts
        all_button = library.ColourButton(
            label="Focus on Everything",
            colour=colour,
            icon_path=resources.icon("focus_all"),
            tool_tip="Move the camera to see the whole scene",
        )
        all_button.follow_shortcut(shortcuts=shortcuts, identifier="tool.view_focus.all")
        all_button.clicked.connect(self.focus_all)
        container.add_widget(all_button, label="all")

        selection_button = library.ColourButton(
            label="Focus on Selection",
            colour=colour,
            icon_path=resources.icon("focus_selection"),
            tool_tip="Move the camera to see what is selected, or the whole scene when nothing is",
        )
        selection_button.follow_shortcut(shortcuts=shortcuts, identifier="tool.view_focus.selection")
        selection_button.clicked.connect(self.focus_selection)
        container.add_widget(selection_button, label="selection")
        return container

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _points(item: skinned_alive.Item, vertices: np.ndarray | None) -> np.ndarray:
        """
        Gives the points to see of an item.

        Args:
            item: The item.
            vertices: The vertices to see of it, or None for all of it.

        Returns:
            The world positions: those of the vertices of a mesh, as they are
            deformed, or where the item is. What deforms a mesh, such as a skin,
            gives that mesh. There are none for anything else.

        """
        if not item.has_trait("transform") and item.has_trait("deformer"):
            item = item.trait("deformer").mesh()
        if item is None or not item.has_trait("transform"):
            return np.zeros((0, 3))

        matrix = item.trait("transform").world_matrix().raw()
        points = np.zeros((1, 3))
        if item.has_trait("mesh") and item.trait("mesh").vertex_count():
            points = np.asarray(item.trait("mesh").get_deformed_positions(), dtype=np.float64)
            if vertices is not None:
                points = points[vertices]
        return points @ matrix[:3, :3].T + matrix[:3, 3]

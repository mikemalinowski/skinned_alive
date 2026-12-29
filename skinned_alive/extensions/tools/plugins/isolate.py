"""
Hides everything which is not selected, so that the user can work on part of a scene with
nothing in the way.

This only tells the meshes which vertices are visible, and the bones to hide for now. What
draws them, and the other tools, ask those and know nothing about this one.
"""
import weakref
from typing import Any

import signalling
from Qt import QtWidgets

import skinned_alive
from skinned_alive import constants
from skinned_alive import preferences
from skinned_alive import resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

# -- What can be hidden, as {selection type: what the user sees it called}, and the
# -- preference for whether each is
TYPE_LABELS = {
    "vertices": "Vertices",
    "bones": "Bones",
}
TYPE_PREFERENCES = {
    "vertices": "internal.isolate.vertices",
    "bones": "internal.isolate.bones",
}


# ----------------------------------------------------------------------------------------------------------------------
class IsolateTool(skinned_alive.Tool):
    """
    Hides the polygons which do not have all of their vertices selected, the bones which
    are not selected, or both. What was selected at the time stays visible, whatever is
    selected afterwards, until everything is shown again.
    """
    identifier = "isolate"
    label = "Isolate"
    expose_to_domains = ["selection"]
    order = 30

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=TYPE_PREFERENCES["vertices"],
            label="Isolate Vertices",
            default_value=True,
            ui_type=None,
        ),
        skinned_alive.preferences.Preference(
            preference_id=TYPE_PREFERENCES["bones"],
            label="Isolate Bones",
            default_value=False,
            ui_type=None,
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any):
        """
        Starts with nothing hidden.

        Args:
            application: The App.

        """
        super().__init__(application)

        # -- With no keys until the user chooses some
        application.shortcuts.register_shortcut(
            identifier="tool.isolate.toggle",
            callable_object=self.toggle,
            label="Isolate the selection, or show everything",
        )

        # -- Emitted when something is isolated, or everything is shown again
        self.isolated_changed = signalling.Signal()

        # -- What this has hidden something of. It is held on to weakly, but also while
        # -- it is not in the scene, as undo can bring back what was deleted.
        self._meshes: weakref.WeakSet = weakref.WeakSet()
        self._bones: weakref.WeakSet = weakref.WeakSet()
        application.scene_changed.connect(self.show_everything)

    # -- Operations
    # ------------------------------------------------------------------------------------------------------------------
    def is_isolated(self) -> bool:
        """
        Says whether anything is hidden by this.

        Returns:
            True if there is something to show again.

        """
        return bool(self._bones) or any(
            mesh.trait("mesh").has_hidden_vertices()
            for mesh in self._meshes
        )

    # ------------------------------------------------------------------------------------------------------------------
    def toggle(self, *args: Any) -> None:
        """
        Isolates the selection, or shows everything if something is isolated.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        if self.is_isolated():
            self.show_everything()
        else:
            self.isolate()

    # ------------------------------------------------------------------------------------------------------------------
    def isolate(self) -> None:
        """
        Hides whatever is not selected, of each type which is ticked. A type which is
        ticked and has nothing selected is hidden whole.

        """
        types = [
            type_identifier
            for type_identifier, preference_id in TYPE_PREFERENCES.items()
            if preferences.get_preference(preference_id=preference_id)
        ]
        if not types:
            self._refuse(text="Tick what Isolate should hide")
            return

        selection = self.application().selection()
        has_selected = any(
            selection.get(type_identifier)
            for type_identifier in types
        )
        if not has_selected:
            self._refuse(text=f"Select some {' or '.join(types)} to isolate")
            return

        # -- Start with everything visible, as something else may be isolated
        self.show_everything()
        if "vertices" in types:
            self._hide_vertices(selected=selection.get("vertices"))
        if "bones" in types:
            self._hide_bones(selected=selection.get("bones"))

        if not self.is_isolated():
            self._refuse(text="Everything is selected, so there is nothing to hide")
            return
        self.isolated_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def show_everything(self, *args: Any) -> None:
        """
        Shows whatever this has hidden. What the user has hidden stays hidden.

        Args:
            *args: Whatever a signal passes, which is not used.

        """
        # -- Forgotten first, so that nothing is said for each of them
        meshes, bones = list(self._meshes), list(self._bones)
        self._meshes.clear()
        self._bones.clear()
        for mesh in meshes:
            mesh.trait("mesh").vertex_visibility_changed.disconnect(self._on_vertex_visibility_changed)
            mesh.trait("mesh").set_visible_vertices(vertex_ids=None)
        for bone in bones:
            bone.trait(constants.DEFAULT_TRAIT).set_temporarily_hidden(hidden=False)

        if meshes or bones:
            self.isolated_changed.emit()

    # -- Ui
    # ------------------------------------------------------------------------------------------------------------------
    def ui(self, domain: type[skinned_alive.Domain] | None = None) -> QtWidgets.QWidget:
        """
        Builds the widget for this tool: a button which isolates the selection or shows
        everything, and one which lists what it hides.

        Args:
            domain: The domain it is shown in, or None.

        Returns:
            The widget.

        """
        colour = theme.domain_colour([domain.identifier] if domain else self.expose_to_domains)
        container = library.tool_container(label="Isolate", colour=colour)
        container.setProperty("skinned_alive_tooltip", self.identifier)

        button = library.ColourButton(
            label="Isolate Selection",
            colour=colour,
            icon_path=resources.icon("isolate"),
            tool_tip="Hide what is not selected. Click again to show everything",
        )
        button.follow_shortcut(
            shortcuts=self.application().shortcuts,
            identifier="tool.isolate.toggle",
        )
        button.clicked.connect(self.toggle)
        button.follow(
            is_active=self.is_isolated,
            changed=self.isolated_changed,
        )
        container.add_widget(button, label="isolate")

        types_button = library.ColourButton(
            label="Isolate Types",
            colour=colour,
            icon_path=resources.icon("isolate_types"),
            tool_tip="Tick what Isolate hides, from the next time it is used",
            create_options=self.types_ui,
        )
        types_button.clicked.connect(lambda *args: types_button.show_options())
        container.add_widget(types_button, label="types")
        return container

    # ------------------------------------------------------------------------------------------------------------------
    def types_ui(self) -> QtWidgets.QWidget:
        """
        Builds the list of what can be hidden, with a tick by each which is.

        Returns:
            The widget.

        """
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(widget)
        for type_identifier, label in TYPE_LABELS.items():
            preference_id = TYPE_PREFERENCES[type_identifier]
            tick = QtWidgets.QCheckBox(label)
            tick.setChecked(bool(preferences.get_preference(preference_id=preference_id)))
            tick.toggled.connect(
                lambda checked, preference_id=preference_id: preferences.set_preference(
                    preference_id=preference_id,
                    value=checked,
                ),
            )
            layout.addWidget(tick)
        return widget

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _hide_vertices(self, selected: dict) -> None:
        """
        Leaves only the selected vertices of every mesh visible.

        Args:
            selected: The selected vertex ids of each mesh which has some.

        """
        for mesh in self.application().scene().items_with_traits(["mesh"]):
            trait = mesh.trait("mesh")
            trait.set_visible_vertices(vertex_ids=selected.get(mesh, []))
            if not trait.has_hidden_vertices():
                continue

            # -- A mesh shows all of itself again when its faces change
            self._meshes.add(mesh)
            trait.vertex_visibility_changed.connect(self._on_vertex_visibility_changed)

    # ------------------------------------------------------------------------------------------------------------------
    def _hide_bones(self, selected: Any) -> None:
        """
        Hides every bone which is not selected.

        Args:
            selected: The selected bones.

        """
        for bone in self.application().scene().items_with_traits(["bone"]):
            if bone not in selected:
                bone.trait(constants.DEFAULT_TRAIT).set_temporarily_hidden(hidden=True)
                self._bones.add(bone)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_vertex_visibility_changed(self, *args: Any) -> None:
        """
        Passes on that a mesh may have shown itself.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self.isolated_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _refuse(self, text: str) -> None:
        """
        Says why nothing was hidden.

        Args:
            text: The reason.

        """
        self.send_message(
            text=text,
            kind=skinned_alive.MessageKind.REFUSAL,
        )

"""
Copies a mesh as an ordinary one with no skin, to trim and use as a helper when
skinning, such as the outer wall of a thick garment.
"""
import weakref
from typing import Any

import signalling
from Qt import QtWidgets

import skinned_alive
from skinned_alive import constants, resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class DuplicateMeshTool(skinned_alive.Tool):
    """
    Copies a mesh and hides what it was copied from, which it remembers so that it can
    be shown again.
    """
    identifier = "duplicate_mesh"
    required_libraries = ["transforms", "skinning"]
    label = "Duplicate Mesh"
    expose_to_domains = ["creation"]
    order = 50

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any):
        """
        Starts with no source.

        Args:
            application: The App.

        """
        super().__init__(application)

        # -- With no keys until the user chooses some
        self.application().shortcuts.register_shortcut(
            identifier="tool.duplicate_mesh.duplicate",
            callable_object=self.duplicate_with_prompt,
            label="Duplicate Mesh",
        )

        # -- Emitted when the source changes, or is shown or hidden
        self.source_changed = signalling.Signal()
        self._source: weakref.ref | None = None
        application.scene_changed.connect(self._on_scene_changed)

    # -- Copying
    # ------------------------------------------------------------------------------------------------------------------
    def duplicate_with_prompt(self, *args: Any) -> None:
        """
        Asks which mesh and for a name, and then copies it.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        meshes = self.meshes()
        if not meshes:
            self._refuse(text="There are no meshes to duplicate")
            return
        dialog = _DuplicateDialog(tool=self, meshes=meshes)
        if dialog.exec():
            self.duplicate(mesh=dialog.mesh(), name=dialog.name())
        dialog.deleteLater()

    # ------------------------------------------------------------------------------------------------------------------
    def meshes(self) -> list:
        """
        Gives every mesh, with those the user most likely means first.

        Returns:
            The mesh items: those with selected vertices, then those which are
            selected and have no skin, then the rest.

        """
        skinning = skinned_alive.library("skinning")
        selection = self.application().selection()
        selected = set(skinned_alive.library("transforms").selected_items(selection=selection))
        has_vertices = selection.get("vertices")

        def rank(mesh: Any) -> int:
            """
            Says how likely a mesh is.

            Args:
                mesh: The mesh item.

            Returns:
                A number, where the lowest is the likeliest.

            """
            if mesh in has_vertices:
                return 0
            return 1 if mesh in selected and not skinning.skins_on_mesh(mesh=mesh) else 2

        return sorted(self.application().scene().items_with_traits(["mesh", "transform"]), key=rank)

    # ------------------------------------------------------------------------------------------------------------------
    def offered_name(self, mesh: Any) -> str:
        """
        Gives a name for a copy.

        Args:
            mesh: The mesh item.

        Returns:
            Such as "body_shell", or "body_shell2" when there is one already.

        """
        transforms = skinned_alive.library("transforms")
        scene = self.application().scene()
        name = f"{transforms.allowed_name(name=mesh.name() or 'mesh')}_shell"
        if not transforms.name_problem(scene=scene, name=name):
            return name
        return transforms.free_name(scene=scene, name=name, first=2)

    # ------------------------------------------------------------------------------------------------------------------
    def duplicate(self, mesh: Any, name: str) -> Any:
        """
        Copies the shape, normals, uvs and material slots of a mesh, and hides it. The
        copy has no skin or locks, and uses the same materials. It is selected.

        A skinned mesh is copied in its bind pose, and any other where it shows.

        Args:
            mesh: The mesh item.
            name: What to call the copy.

        Returns:
            The copy, or None if it was refused.

        """
        scene = self.application().scene()
        problem = skinned_alive.library("transforms").name_problem(scene=scene, name=name)
        if problem:
            self._refuse(text=problem)
            return None

        transform = mesh.trait("transform")
        is_skinned = bool(skinned_alive.library("skinning").skins_on_mesh(mesh=mesh))
        local = transform.matrix(layer_name=transform.base_layer) if is_skinned else transform.local_matrix()
        with skinned_alive.undo_chunk("Duplicate mesh"):
            copy = scene.add_item("mesh")
            copy.set_name(name=name)
            copy.trait("mesh").set_mesh_data(mesh_data=mesh.trait("mesh").get_mesh_data())
            for material in mesh.trait("mesh").materials():
                copy.trait("mesh").add_material(material=material)
            if mesh.parent() is not None:
                copy.set_parent(
                    parent=mesh.parent(),
                    retain_worldspace_transform=False,
                )
            copy.trait("transform").set_matrix(
                matrix=local,
                layer_name=transform.base_layer,
            )
            self.application().selection().select_items(items=[copy])
            mesh.trait(constants.DEFAULT_TRAIT).set_visibility(visible=False)

        self._watch(mesh=mesh)
        self.send_message(
            text=f"Duplicated {mesh.name() or 'the mesh'} as {name}, and hid it",
            kind=skinned_alive.MessageKind.SUCCESS,
        )
        return copy

    # -- The source
    # ------------------------------------------------------------------------------------------------------------------
    def source(self) -> Any:
        """
        Gives the mesh which was copied last.

        Returns:
            The mesh item, or None if there is none or it has been deleted.

        """
        mesh = self._source() if self._source is not None else None
        if mesh is None or self.application().scene().find_item(mesh.guid()) is not mesh:
            return None
        return mesh

    # ------------------------------------------------------------------------------------------------------------------
    def is_source_shown(self) -> bool:
        """
        Says whether the source is shown.

        Returns:
            True if there is one and it is.

        """
        source = self.source()
        return source is not None and source.trait(constants.DEFAULT_TRAIT).visibility()

    # ------------------------------------------------------------------------------------------------------------------
    def toggle_source(self, *args: Any) -> None:
        """
        Shows the source if it is hidden, and hides it if it is shown.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        source = self.source()
        if source is None:
            self._refuse(text="Duplicate a mesh first, and this shows and hides what it was copied from")
            return
        source.trait(constants.DEFAULT_TRAIT).set_visibility(visible=not self.is_source_shown())

    # -- Ui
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
        container = library.tool_container(label="Mesh", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "duplicate_mesh")
        duplicate = library.ColourButton(
            label="Duplicate Mesh",
            colour=colour,
            icon_path=resources.icon("mesh_duplicate"),
            tool_tip="Copy a mesh with no skin, and hide the one it was copied from",
        )
        duplicate.setProperty("skinned_alive_tooltip", "duplicate_mesh")
        duplicate.clicked.connect(self.duplicate_with_prompt)
        duplicate.follow_shortcut(
            shortcuts=self.application().shortcuts,
            identifier="tool.duplicate_mesh.duplicate",
        )
        container.add_widget(duplicate, label="Duplicate Mesh")
        show = library.ColourButton(
            label="Show Source",
            colour=colour,
            icon_path=resources.icon("eye"),
            is_switch=True,
        )
        show.clicked.connect(self.toggle_source)
        show.follow(is_active=self.is_source_shown, changed=self.source_changed)
        container.add_widget(show, label="Show Source")

        def update_tool_tip() -> None:
            """
            Says what the source is, and whether it is hidden.

            """
            source = self.source()
            text = "none yet"
            if source is not None:
                text = f"{source.name()}, {'shown' if self.is_source_shown() else 'hidden'}"
            show.setToolTip(f"Show Source\nShow or hide the mesh which was duplicated last\nSource: {text}")
            show.setProperty("skinned_alive_status", f"Source: {text}")

        update_tool_tip()
        self.source_changed.connect(update_tool_tip)
        container.destroyed.connect(lambda *args: self.source_changed.disconnect(update_tool_tip))
        return container

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _watch(self, mesh: Any) -> None:
        """
        Remembers what was copied, and follows whether it is shown.

        Args:
            mesh: The mesh item.

        """
        previous = self._source() if self._source is not None else None
        if previous is not mesh:
            if previous is not None:
                previous.trait(constants.DEFAULT_TRAIT).visibility_changed.disconnect(self._on_visibility_changed)
            mesh.trait(constants.DEFAULT_TRAIT).visibility_changed.connect(self._on_visibility_changed)
            self._source = weakref.ref(mesh)
        self.source_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_visibility_changed(self, *args: Any) -> None:
        """
        Passes on that the source was shown or hidden.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self.source_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_scene_changed(self, *args: Any) -> None:
        """
        Forgets the source, which is in a scene which is gone.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self._source = None
        self.source_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _refuse(self, text: str) -> None:
        """
        Says why nothing was done.

        Args:
            text: The reason.

        """
        self.send_message(text=text, kind=skinned_alive.MessageKind.REFUSAL)


# ----------------------------------------------------------------------------------------------------------------------
class _DuplicateDialog(library.NameDialog):
    """
    Asks which mesh to copy as well as for a name, which is offered again whenever
    another mesh is chosen.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, tool: DuplicateMeshTool, meshes: list):
        """
        Lists the meshes, with the first one chosen.

        Args:
            tool: The tool.
            meshes: The mesh items.

        """
        scene = tool.application().scene()
        super().__init__(
            title="Duplicate Mesh",
            name=tool.offered_name(mesh=meshes[0]),
            problem_of=lambda name: skinned_alive.library("transforms").name_problem(scene=scene, name=name),
            accept_label="Duplicate",
        )
        self._tool = tool
        self._meshes = meshes
        self.list = QtWidgets.QListWidget(self)
        self.list.setAccessibleName("Mesh")
        self.list.addItems(
            [
                mesh.name() or "Unnamed mesh"
                for mesh in meshes
            ],
        )
        self.list.setCurrentRow(0)
        self.list.currentRowChanged.connect(self._on_row_changed)
        self.rows.addWidget(self.list)

    # ------------------------------------------------------------------------------------------------------------------
    def mesh(self) -> Any:
        """
        Gives the chosen mesh.

        Returns:
            The mesh item.

        """
        return self._meshes[self.list.currentRow()]

    # ------------------------------------------------------------------------------------------------------------------
    def _on_row_changed(self, row: int) -> None:
        """
        Offers a name for the mesh which is now chosen.

        Args:
            row: Its row.

        """
        self.field.setText(self._tool.offered_name(mesh=self._meshes[row]))

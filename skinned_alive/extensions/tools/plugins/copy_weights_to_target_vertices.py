"""
Gives the selected vertices the weights of another mesh, matched by where they are.
"""
from typing import Any

import numpy as np
from Qt import QtWidgets

import skinned_alive
from skinned_alive import constants, preferences, resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

METHOD = "internal.copy_weights_to_target_vertices.method"


# ----------------------------------------------------------------------------------------------------------------------
class CopyWeightsToTargetVerticesTool(skinned_alive.Tool):
    """
    Fits something to what is below it, such as a sleeve to an arm. Both are compared
    at rest, so how the bones are posed makes no difference.
    """
    identifier = "copy_weights_to_target_vertices"
    required_libraries = ["skinning", "surface_sampling"]
    label = "Copy Weights To Target Vertices"
    expose_to_domains = ["skinning"]
    order = 80

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=METHOD,
            label="Copy Method",
            default_value="surface",
            ui_type="string",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def sources(self) -> list:
        """
        Gives the meshes which can be copied from.

        Returns:
            Every mesh with a skin and none of the selected vertices, in scene order.

        """
        skinning = skinned_alive.library("skinning")
        selected = self.application().selection().get("vertices")
        return [
            mesh
            for mesh in self.application().scene().items_with_traits(["mesh", "transform"])
            if not len(selected.get(mesh, [])) and skinning.skins_on_mesh(mesh=mesh)
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def source_menu(self) -> library.ContextMenu:
        """
        Lists the meshes to copy from. Choosing one copies.

        Returns:
            The menu.

        """
        menu = library.ContextMenu()
        has_target = bool(
            skinned_alive.library("skinning").skins_in_selection(selection=self.application().selection()),
        )
        for mesh in self.sources():
            name = mesh.name() or "Unnamed mesh"
            is_hidden = not mesh.trait(constants.DEFAULT_TRAIT).is_drawable()
            menu.add_item(
                label=f"{name} (hidden)" if is_hidden else name,
                callback=lambda *args, mesh=mesh: self.copy_from(mesh=mesh),
                disabled_reason="" if has_target else "Select the skinned vertices to copy onto",
            )
        if menu.isEmpty():
            menu.add_item(
                label="No meshes to copy from",
                callback=lambda *args: None,
                disabled_reason="There is no other mesh with a skin",
            )
        return menu

    # ------------------------------------------------------------------------------------------------------------------
    def copy_from(self, mesh: Any) -> None:
        """
        Gives the selected vertices the weights of a mesh, with its layers combined, on
        the active layer of their skins. However far away they are, they take something.

        Args:
            mesh: The mesh item to copy from.

        """
        skinning = skinned_alive.library("skinning")
        sampling = skinned_alive.library("surface_sampling")
        found = [
            (skin, vertices)
            for skin, vertices in skinning.skins_in_selection(selection=self.application().selection())
            if skin.item().trait("deformer").mesh() is not mesh
        ]
        if not found:
            self._refuse(text="Select the skinned vertices to copy onto")
            return

        source = sampling.mesh_source(mesh=mesh)
        bones, source_rows = [], np.zeros((len(source.positions), 0))
        for skin in skinning.skins_on_mesh(mesh=mesh)[:1]:
            bones, source_rows = skinning.resolved_rows(
                skin=skin,
                vertices=np.arange(len(source.positions)),
            )
        if not source_rows.any():
            self._refuse(text=f"{mesh.name() or 'That mesh'} has no weights to copy")
            return

        # -- Only the bones which are used, as a table of every bone may be very large
        is_used = source_rows.any(axis=0)
        source_rows = source_rows[:, is_used]
        bones = [
            bone
            for bone, used in zip(bones, is_used)
            if used
        ]
        method = preferences.get_preference(preference_id=METHOD)
        written, held_back, without = 0, 0, 0
        with skinned_alive.undo_chunk("Copy weights from mesh"):
            for skin, vertices in found:
                target = sampling.mesh_source(mesh=skin.item().trait("deformer").mesh())
                vertices = vertices[vertices < len(target.positions)]
                samples = sampling.sample(
                    source=source,
                    points=target.positions[vertices],
                    normals=sampling.vertex_normals(source=target)[vertices],
                    method=method,
                )
                rows, has_weight = sampling.normalised(rows=samples.blended(rows=source_rows))
                without += int(np.count_nonzero(~has_weight))
                written += int(np.count_nonzero(has_weight))
                held_back += len(
                    skinning.write_rows(
                        skin=skin,
                        vertices=vertices[has_weight],
                        bones=bones,
                        rows=rows[has_weight],
                    ),
                )

        self.send_message(
            **skinning.edit_message(
                text=f"Copied {mesh.name() or 'a mesh'} onto {written:,} {'vertex' if written == 1 else 'vertices'}",
                held_back=held_back,
                warnings=[f"{without:,} left alone where it has no weight"] if without else [],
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
        methods = skinned_alive.library("surface_sampling").METHODS
        colour = theme.domain_colour([domain.identifier] if domain else self.expose_to_domains)
        container = library.tool_container(label="From Mesh", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "copy_weights_to_target_vertices")
        button = library.ColourButton(
            label="Copy From",
            colour=colour,
            icon_path=resources.icon("copy_from_mesh"),
            tool_tip="Choose a mesh, and the selected vertices take its weights by position",
        )
        button.setProperty("skinned_alive_tooltip", "copy_weights_to_target_vertices")
        button.clicked.connect(lambda *args: self.source_menu().show_for(widget=button))
        container.add_widget(button, label="Copy From")
        container.add_widget(
            library.choice_setting(
                preference_id=METHOD,
                label="Copy Method",
                choices=methods,
                colour=colour,
                icon_paths={
                    method: resources.icon(f"sample_{method}")
                    for method in methods
                },
                tool_tip="Surface is smooth and does not cross gaps. Point Cloud is smooth across\n"
                         "seams. Closest Vertex does not blend",
                help_page="copy_weights_to_target_vertices_method",
            ),
            label="Copy Method",
        )
        return container

    # ------------------------------------------------------------------------------------------------------------------
    def _refuse(self, text: str) -> None:
        """
        Says why nothing was done.

        Args:
            text: The reason.

        """
        self.send_message(text=text, kind=skinned_alive.MessageKind.REFUSAL)

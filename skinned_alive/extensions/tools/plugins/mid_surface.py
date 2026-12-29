"""
Makes a mesh with no thickness half way through one which has some, to skin in its place,
and gives the weights back to both sides afterwards.
"""
from typing import Any

import numpy as np
from Qt import QtWidgets

import skinned_alive
from skinned_alive import constants, preferences, resources
from skinned_alive.lib import MeshData
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

TOPOLOGY = "internal.mid_surface.topology"

OUTER, INNER = "outer", "inner"
TOPOLOGIES = {
    OUTER: "Outer Side",
    INNER: "Inner Side",
}


# ----------------------------------------------------------------------------------------------------------------------
class MidSurfaceTool(skinned_alive.Tool):
    """
    Makes mid surfaces. One has the polygons of one side, moved half way to the other, and
    starts with the average weights of both. It remembers where it came from in its
    mid_surface trait.
    """
    identifier = "mid_surface"
    required_libraries = ["skinning", "surface_sampling", "thickness", "transforms"]
    label = "Mid Surface"
    expose_to_domains = ["creation"]
    order = 55

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=TOPOLOGY,
            label="Mid Surface Topology",
            default_value=OUTER,
            ui_type="string",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any):
        """
        Offers its shortcuts.

        Args:
            application: The App.

        """
        super().__init__(application)

        # -- With no keys until the user chooses some
        for name, function, label in (
            ("create", self.create, "Create Mid Surface"),
            ("copy_back", self.copy_back, "Copy Mid Surface Weights Back"),
            ("swap", self.swap, "Swap Mid Surface And Original"),
        ):
            self.application().shortcuts.register_shortcut(
                identifier=f"tool.mid_surface.{name}",
                callable_object=function,
                label=label,
            )

    # -- Operations
    # ------------------------------------------------------------------------------------------------------------------
    def create(self, *args: Any) -> list:
        """
        Makes a mid surface for each mesh with selected vertices, and hides that mesh. What
        was made is selected in place of the vertices.

        Args:
            *args: Whatever a button passes, which is not used.

        Returns:
            The mesh items which were made.

        """
        thickness = skinned_alive.library("thickness")
        selection = self.application().selection()
        planned, problems = [], []
        for mesh, vertices in selection.get("vertices").items():
            if not len(vertices):
                continue
            try:
                planned.append((mesh, thickness.sides(mesh=mesh, vertices=vertices)))
            except thickness.Error as error:
                problems.append(str(error))
        if not planned:
            self._refuse(text=problems[0] if problems else "Select the vertices of something thick, on both sides")
            return []

        made, guessed = [], 0
        with skinned_alive.undo_chunk("Create mid surface"):
            for mesh, sides in planned:
                lead = sides.inner if preferences.get_preference(preference_id=TOPOLOGY) == INNER else sides.outer
                made.append(self._create(mesh=mesh, sides=sides, lead=lead))
                guessed += int(np.count_nonzero(~lead.has_opposite))
                mesh.trait(constants.DEFAULT_TRAIT).set_visibility(visible=False)
            selection.clear(type_identifier="vertices")
            selection.select_items(items=made)

        warnings = []
        if guessed:
            warnings.append(f"{guessed:,} had nothing opposite, so were placed by those beside them")
        if problems:
            warnings.append(f"{len(problems)} {'mesh was' if len(problems) == 1 else 'meshes were'} left out")
        names = skinned_alive.library("transforms").names_text(items=made)
        self.send_message(
            **skinned_alive.library("skinning").edit_message(
                text=f"Created {names}, and hid what {'it was' if len(made) == 1 else 'they were'} made from",
                warnings=warnings,
            ),
        )
        return made

    # ------------------------------------------------------------------------------------------------------------------
    def copy_back(self, *args: Any) -> None:
        """
        Gives the weights of the chosen mid surfaces to what they were made from: both
        sides and the rim, on the active layer.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        skinning = skinned_alive.library("skinning")
        surfaces = self._chosen()
        if not surfaces:
            return
        for surface in surfaces:
            problem = self._problem(surface=surface)
            if problem:
                self._refuse(text=problem)
                return

        written, held_back = 0, 0
        with skinned_alive.undo_chunk("Copy mid surface weights back"):
            for surface in surfaces:
                trait = surface.trait("mid_surface")
                bones, rows = self._used_rows(mesh=surface)
                source_vertices, vertices, factors = trait.links()
                rows, has_weight = skinned_alive.library("surface_sampling").normalised(
                    rows=np.einsum("lk,lkb->lb", factors, rows[vertices]),
                )
                written += int(np.count_nonzero(has_weight))
                held_back += len(
                    skinning.write_rows(
                        skin=skinning.skins_on_mesh(mesh=trait.source())[0],
                        vertices=source_vertices[has_weight],
                        bones=bones,
                        rows=rows[has_weight],
                    ),
                )
        sources = [
            surface.trait("mid_surface").source()
            for surface in surfaces
        ]
        names = skinned_alive.library("transforms").names_text(items=sources)
        self.send_message(
            **skinning.edit_message(
                text=f"Copied back onto {written:,} {'vertex' if written == 1 else 'vertices'} of {names}",
                held_back=held_back,
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def swap(self, *args: Any) -> None:
        """
        Hides the chosen mid surfaces and shows what they were made from, or the other way
        round when they are hidden.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        surfaces = self._chosen()
        if not surfaces:
            return
        shows_source = any(
            surface.trait(constants.DEFAULT_TRAIT).visibility()
            for surface in surfaces
        )
        with skinned_alive.undo_chunk("Swap mid surface and original"):
            for surface in surfaces:
                source = surface.trait("mid_surface").source()
                if source is None:
                    self._refuse(text=f"What {self._name(item=surface)} was made from is not in the scene")
                    continue
                surface.trait(constants.DEFAULT_TRAIT).set_visibility(visible=not shows_source)
                source.trait(constants.DEFAULT_TRAIT).set_visibility(visible=shows_source)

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
        container = library.tool_container(label="Mid Surface", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "mid_surface")
        for name, label, icon, tool_tip, function in (
            (
                "create",
                "Create Mid Surface",
                "mid_surface",
                "Make a mesh half way through the selected vertices, with the average\n"
                "weights of both sides. Select the vertices of both sides",
                self.create,
            ),
            (
                "copy_back",
                "Copy Back",
                "mid_surface_copy_back",
                "Give the weights of the mid surface to both sides of what it was made\n"
                "from, and to the rim",
                self.copy_back,
            ),
            (
                "swap",
                "Swap",
                "mid_surface_swap",
                "Show what the mid surface was made from in its place, or the mid\n"
                "surface again",
                self.swap,
            ),
        ):
            button = library.ColourButton(
                label=label,
                colour=colour,
                icon_path=resources.icon(icon),
                tool_tip=tool_tip,
            )
            button.setProperty("skinned_alive_tooltip", "mid_surface")
            button.clicked.connect(function)
            button.follow_shortcut(
                shortcuts=self.application().shortcuts,
                identifier=f"tool.mid_surface.{name}",
            )
            container.add_widget(button, label=label)
        container.add_widget(
            library.choice_setting(
                preference_id=TOPOLOGY,
                label="Mid Surface Topology",
                choices=TOPOLOGIES,
                colour=colour,
                icon_paths={
                    topology: resources.icon(f"side_{topology}")
                    for topology in TOPOLOGIES
                },
                tool_tip="Which side the mid surface takes its polygons from",
                help_page="mid_surface_topology",
            ),
            label="Mid Surface Topology",
        )
        container.add_widget(
            skinned_alive.library("thickness").depth_setting(
                application=self.application(),
                colour=colour,
            ),
            label="Thickness Depth",
        )
        return container

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _create(self, mesh: Any, sides: Any, lead: Any) -> Any:
        """
        Makes the mid surface of a mesh.

        Args:
            mesh: The mesh item.
            sides: Its Sides.
            lead: The side to take the polygons of.

        Returns:
            The new mesh item.

        """
        skinning = skinned_alive.library("skinning")
        transforms = skinned_alive.library("transforms")
        scene = mesh.scene()
        transform = mesh.trait("transform")
        skins = skinning.skins_on_mesh(mesh=mesh)

        surface = scene.add_item("mid_surface")
        name = f"{transforms.allowed_name(name=mesh.name() or 'mesh')}_mid"
        if transforms.name_problem(scene=scene, name=name):
            name = transforms.free_name(scene=scene, name=name, first=2)
        surface.set_name(name=name)
        surface.trait("mesh").set_mesh_data(mesh_data=self._mesh_data(mesh=mesh, lead=lead))
        surface.trait("mesh").compute_normals()
        if mesh.parent() is not None:
            surface.set_parent(
                parent=mesh.parent(),
                retain_worldspace_transform=False,
            )

        # -- One with a skin is in its bind pose, and any other where the mesh shows
        surface.trait("transform").set_matrix(
            matrix=transform.matrix(layer_name=transform.base_layer) if skins else transform.local_matrix(),
            layer_name=transform.base_layer,
        )
        if skins:
            self._add_skin(surface=surface, skin=skins[0], lead=lead)

        # -- Everything selected goes with a place on the side, whose vertices are numbered
        # -- from 0 here
        follow = sides.following(lead=lead)
        width = follow.samples.vertices.shape[1]
        own = np.arange(len(lead.vertices))
        surface.trait("mid_surface").set_links(
            source=mesh,
            source_vertices=np.concatenate([lead.vertices, follow.vertices]),
            vertices=np.vstack(
                [
                    np.repeat(own[:, np.newaxis], width, axis=1),
                    np.searchsorted(lead.vertices, follow.samples.vertices),
                ],
            ),
            factors=np.vstack([np.eye(1, width).repeat(len(own), axis=0), follow.samples.factors]),
        )
        return surface

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _mesh_data(mesh: Any, lead: Any) -> MeshData:
        """
        Gives the shape of a mid surface, in the space of the mesh it is made from.

        Args:
            mesh: The mesh item.
            lead: The side to take the polygons of.

        Returns:
            The MeshData, with no normals or uvs.

        """
        source = mesh.trait("mesh").get_mesh_data()
        counts = np.asarray(source.face_vertex_counts, dtype=np.int64)
        is_corner = np.repeat(np.isin(np.arange(len(counts)), lead.faces), counts)
        inverse = np.linalg.inv(mesh.trait("transform").base_world_matrix().raw())

        data = MeshData()
        data.positions = lead.middles @ inverse[:3, :3].T + inverse[:3, 3]
        data.face_vertex_counts = counts[lead.faces]
        data.face_vertex_indices = np.searchsorted(lead.vertices, source.face_vertex_indices[is_corner])
        data.face_material_indices = np.zeros(len(lead.faces), dtype=np.int32)
        data.corner_normals = MeshData.unset(count=len(data.face_vertex_indices), size=3)
        return data

    # ------------------------------------------------------------------------------------------------------------------
    def _add_skin(self, surface: Any, skin: Any, lead: Any) -> None:
        """
        Gives a mid surface the bones of a skin, bound as they are there, and the average
        weights of both sides.

        Args:
            surface: The mid surface.
            skin: The skin trait of the mesh it is made from.
            lead: The side it has the polygons of.

        """
        added = skinned_alive.library("skinning").add_skin(mesh=surface)
        for bone, bind_matrix in zip(skin.bones(), skin.bind_matrices()):
            if bone is not None:
                added.add_bone(bone=bone, bind_matrix=bind_matrix)

        bones, rows = self._used_rows(mesh=skin.item().trait("deformer").mesh())
        rows, has_weight = skinned_alive.library("surface_sampling").normalised(
            rows=skinned_alive.library("thickness").averaged_rows(side=lead, rows=rows),
        )
        if has_weight.any():
            skinned_alive.library("skinning").write_rows(
                skin=added,
                vertices=np.flatnonzero(has_weight),
                bones=bones,
                rows=rows[has_weight],
            )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _used_rows(mesh: Any) -> tuple[list, np.ndarray]:
        """
        Gives the weights of a mesh with its layers combined.

        Args:
            mesh: The mesh item, which has a skin.

        Returns:
            The bones which have any weight, and one row per vertex.

        """
        skinning = skinned_alive.library("skinning")
        bones, rows = skinning.resolved_rows(
            skin=skinning.skins_on_mesh(mesh=mesh)[0],
            vertices=np.arange(mesh.trait("mesh").vertex_count()),
        )
        is_used = rows.any(axis=0)
        return [
            bone
            for bone, used in zip(bones, is_used)
            if used
        ], rows[:, is_used]

    # ------------------------------------------------------------------------------------------------------------------
    def _chosen(self) -> list:
        """
        Finds the mid surfaces the user means: those which are selected, or which were made
        from something selected, or else the only one there is. It says so when that is
        not clear.

        Returns:
            The mid surfaces, which is empty if it is not clear.

        """
        surfaces = list(self.application().scene().items_with_traits(["mid_surface"]))
        if not surfaces:
            self._refuse(text="Create a mid surface first")
            return []
        selection = self.application().selection()
        selected = set(skinned_alive.library("transforms").selected_items(selection=selection))
        selected.update(
            mesh
            for mesh, vertices in selection.get("vertices").items()
            if len(vertices)
        )
        chosen = [
            surface
            for surface in surfaces
            if surface in selected or surface.trait("mid_surface").source() in selected
        ]
        if not chosen and len(surfaces) == 1:
            return surfaces
        if not chosen:
            self._refuse(text="Select which mid surface to use")
        return chosen

    # ------------------------------------------------------------------------------------------------------------------
    def _problem(self, surface: Any) -> str:
        """
        Says why the weights of a mid surface can not be copied back.

        Args:
            surface: The mid surface.

        Returns:
            The reason, or an empty string if they can.

        """
        skinning = skinned_alive.library("skinning")
        name = self._name(item=surface)
        source = surface.trait("mid_surface").source()
        if source is None:
            return f"What {name} was made from is not in the scene"
        if not surface.trait("mid_surface").is_up_to_date():
            return f"{name} or what it was made from has other vertices now, so make it again"
        if not skinning.skins_on_mesh(mesh=source):
            return f"{self._name(item=source)} has no skin to copy onto"
        if not skinning.skins_on_mesh(mesh=surface) or not self._used_rows(mesh=surface)[0]:
            return f"{name} has no weights to copy"
        return ""

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _name(item: Any) -> str:
        """
        Gives what to call something in a message.

        Args:
            item: The item.

        Returns:
            Its name.

        """
        return item.name() or "the mesh"

    # ------------------------------------------------------------------------------------------------------------------
    def _refuse(self, text: str) -> None:
        """
        Says why nothing was done.

        Args:
            text: The reason.

        """
        self.send_message(text=text, kind=skinned_alive.MessageKind.REFUSAL)

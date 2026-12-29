from typing import Any

import numpy as np
import pygfx as gfx
import signalling
from Qt import QtWidgets

import skinned_alive.viewport
from skinned_alive.lib import MeshData
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class MeshDraw(skinned_alive.viewport.Drawable):
    """
    Draws a mesh as it is after its deformers, or its rest shape if it has
    none. This is the only mesh drawable: a skinned mesh is drawn the same way,
    as the deformer stack knows when it is out of date and the mesh evaluates
    it when its deformed data is read. Nothing here knows what a skin is.

    MeshDraw owns the pygfx mesh, but not how it is coloured. That is up to
    whichever drawable fills the "mesh.surface" slot, and until one does the
    mesh is hidden. Drawables which list "mesh" in required_drawables can use
    these, and nothing else:

        mesh_data()                         The deformed MeshData last drawn,
                                            or None before the first update.
        world_matrix()                      The world matrix it was drawn with.
        face_visibility()                   Whether each face was drawn, or None
                                            when all of them were.
        vertex_visibility()                 The same for each vertex.
        set_uniform_colour(colour)          One colour for the whole surface.
        set_vertex_colours(colours)         An RGB or RGBA colour per vertex.
        set_vertex_scalars(values, ramp)    A value per vertex, coloured from
                                            a ramp such as gfx.cm.inferno. With
                                            is_lit=False lights do not change it.
        set_material(material)              A pygfx material which works out
                                            its own colours. Its shader has
                                            geometry.vertex_ids to go from the
                                            corners which are drawn to vertices.
        set_see_through()                   Shows what is behind the surface, which
                                            can still be clicked and painted on.
        clear_surface()                     Hides the surface. A surface
                                            drawable calls this in destroy().
        vertex_from_pick(pick_info)         The vertex nearest to a pick on
                                            the mesh, for selecting.
        updated                             Signal, emitted after every update,
                                            for following deformed positions.
        topology_changed                    Signal, emitted when the faces
                                            change, so per vertex data may
                                            need working out again.
    """
    identifier = "mesh"
    priority = 10
    required_traits = ["mesh"]
    order = 10

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        Creates the signals other drawables follow.

        Args:
            *args: Passed on to Drawable.
            **kwargs: Passed on to Drawable.

        """
        super().__init__(*args, **kwargs)

        # -- Emitted after every update, and when the faces change
        self.updated = signalling.Signal()
        self.topology_changed = signalling.Signal()

        self._mesh_data: MeshData | None = None
        self._world_matrix = None
        self._face_visibility: np.ndarray | None = None
        self._vertex_visibility: np.ndarray | None = None

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def ui(cls, viewport: Any) -> QtWidgets.QWidget | None:
        """
        Builds a button for each surface, in a border of their own. They are
        whichever drawables fill the "mesh.surface" slot, so a new one needs
        nothing here.

        Args:
            viewport: The viewport to change.

        Returns:
            The container of the buttons, or None when there is nothing to choose
            between.

        """
        settings = viewport.display_settings
        surfaces = viewport.available_drawables(slot="mesh.surface")
        if len(surfaces) < 2:
            return None

        container = library.BorderedContainer(
            border_colour=theme.LINE,
            background_colour=theme.PANEL,
            spacing=2,
            margin=2,
        )
        for surface in surfaces:
            identifier = surface.identifier
            button = library.ColourButton(
                label=surface.label or identifier,
                colour=theme.VIEWPORT_STYLE,
                icon_path=surface.icon,
            )
            button.setFixedSize(26, 26)

            # -- The help page of a surface is named after it, such as mesh_shaded
            button.setProperty("skinned_alive_tooltip", surface.identifier.replace(".", "_"))
            button.setProperty("skinned_alive_colour", theme.VIEWPORT_STYLE)
            button.clicked.connect(
                lambda *args, identifier=identifier: settings.set(key="mesh.surface", value=identifier),
            )

            # -- Only the one which is shown is checked, also when a key or a script
            # -- changes it
            button.follow(
                is_active=lambda identifier=identifier: viewport.active_drawable(slot="mesh.surface") == identifier,
                changed=settings.changed,
            )
            container.add_widget(button, label=identifier)
        return container

    # ------------------------------------------------------------------------------------------------------------------
    def build(self) -> list[Any]:
        """
        Creates the pygfx mesh.

        Returns:
            The mesh world object.

        """
        self.mesh = skinned_alive.viewport.objects.MeshObject(
            # -- pick_write lets a click find the mesh, and where on it
            material=gfx.MeshPhongMaterial(alpha_mode="solid", pick_write=True),
        )
        return [self.mesh.world_object]

    # ------------------------------------------------------------------------------------------------------------------
    def connect(self) -> None:
        """
        Follows changes to the mesh, its transform and its deformer stacks, and
        connects again when its children change, to pick up stacks added or
        removed.

        """
        item = self.item()
        self.watch(item.trait("mesh").changed)
        self.watch(item.trait("mesh").vertex_visibility_changed)
        self.watch(item.trait("transform").world_changed)
        self.watch(item.trait("hierarchical").changed, rebind=True)

        # -- A stack going out of date (such as a bone moving) does not change
        # -- the mesh until it is evaluated, which happens in update
        for stack in skinned_alive.viewport.queries.deformer_stacks_of(item=item):
            self.watch(stack.trait("deformer_stack").invalidated)

    # ------------------------------------------------------------------------------------------------------------------
    def update(self) -> None:
        """
        Copies the deformed mesh data and world matrix into the pygfx mesh.
        Reading the deformed data evaluates any deformer stack which is out of
        date.

        """
        item = self.item()
        mesh = item.trait("mesh")
        self._mesh_data = mesh.get_deformed_data()
        self._world_matrix = item.trait("transform").world_matrix()

        # -- Nearly always nothing is hidden, and then there is nothing to work out
        has_hidden = mesh.has_hidden_vertices()
        self._face_visibility = mesh.face_visibility() if has_hidden else None
        self._vertex_visibility = mesh.vertex_visibility() if has_hidden else None

        rebuilt = self.mesh.set_mesh_data(
            mesh_data=self._mesh_data,
            world_matrix=self._world_matrix,
            face_visibility=self._face_visibility,
        )

        if rebuilt:
            self.topology_changed.emit()
        self.updated.emit()

    # -- For drawables which require this one
    # ------------------------------------------------------------------------------------------------------------------
    def mesh_data(self) -> MeshData | None:
        """
        Gives the deformed mesh data as it was last drawn.

        Returns:
            The MeshData, or None before the first update.

        """
        return self._mesh_data

    # ------------------------------------------------------------------------------------------------------------------
    def world_matrix(self) -> Any:
        """
        Gives the world matrix the mesh was last drawn with.

        Returns:
            The Matrix4, or None before the first update.

        """
        return self._world_matrix

    # ------------------------------------------------------------------------------------------------------------------
    def face_visibility(self) -> np.ndarray | None:
        """
        Gives which faces were last drawn.

        Returns:
            Whether each was, or None when all of them were.

        """
        return self._face_visibility

    # ------------------------------------------------------------------------------------------------------------------
    def vertex_visibility(self) -> np.ndarray | None:
        """
        Gives which vertices were visible when the mesh was last drawn. Whatever is
        drawn at a vertex leaves out those which were not.

        Returns:
            Whether each was, or None when all of them were.

        """
        return self._vertex_visibility

    # ------------------------------------------------------------------------------------------------------------------
    def set_uniform_colour(self, colour: Any) -> None:
        """
        Colours the whole surface with one colour, and shows it.

        Args:
            colour: Any colour pygfx accepts, such as "#9a9a9a".

        """
        self.mesh.set_uniform_colour(colour=colour)
        self._request_frame()

    # ------------------------------------------------------------------------------------------------------------------
    def set_vertex_colours(self, colours: Any) -> None:
        """
        Colours the surface with a colour per vertex, and shows it.

        Args:
            colours: A (vertices, 3) or (vertices, 4) array, from 0.0 to 1.0.

        """
        self.mesh.set_vertex_colours(colours=colours)
        self._request_frame()

    # ------------------------------------------------------------------------------------------------------------------
    def set_vertex_scalars(
        self,
        values: Any,
        ramp: Any,
        value_range: tuple[float, float] = (0.0, 1.0),
        is_lit: bool = True,
    ) -> None:
        """
        Colours the surface with a value per vertex through a colour ramp, and
        shows it.

        Args:
            values: A (vertices,) array of values.
            ramp: A pygfx TextureMap, such as gfx.cm.inferno.
            value_range: The values given the ends of the ramp.
            is_lit: False to show the colours exactly as they are, whatever the lights.

        """
        self.mesh.set_vertex_scalars(
            values=values,
            ramp=ramp,
            value_range=value_range,
            is_lit=is_lit,
        )
        self._request_frame()

    # ------------------------------------------------------------------------------------------------------------------
    def set_material(self, material: Any) -> None:
        """
        Draws the surface with a material which works its colours out itself, and
        shows it. Use this again after changing anything in the material, so that it
        is drawn.

        Args:
            material: The pygfx material.

        """
        self.mesh.set_material(material=material)
        self._request_frame()

    # ------------------------------------------------------------------------------------------------------------------
    def set_see_through(self) -> None:
        """
        Shows what is behind the surface as if it was not there. It can still be
        clicked and painted on.

        """
        self.mesh.set_see_through()
        self._request_frame()

    # ------------------------------------------------------------------------------------------------------------------
    def clear_surface(self) -> None:
        """
        Hides the surface until a colouring is set again.

        """
        self.mesh.clear_surface()
        self._request_frame()

    # ------------------------------------------------------------------------------------------------------------------
    def vertex_from_pick(self, pick_info: dict) -> int | None:
        """
        Gives the mesh vertex nearest to where this mesh was picked.

        Args:
            pick_info: What pygfx's get_pick_info gave for a pick on this mesh.

        Returns:
            The vertex id, or None if the pick does not say where on the
            surface it landed.

        """
        return self.mesh.vertex_from_pick(pick_info=pick_info)

    # ------------------------------------------------------------------------------------------------------------------
    def _request_frame(self) -> None:
        """
        Asks for a frame, so a change of colouring is seen, without updating
        the geometry.

        """
        viewport = self.viewport()
        if viewport is not None:
            viewport.request_draw()

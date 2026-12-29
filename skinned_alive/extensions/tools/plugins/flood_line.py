"""
Weights the vertices along a path of mesh edges with the selected bones, spread from
one end of it to the other. The path is measured at rest, so neither the pose nor the
camera makes a difference.
"""
import functools
import weakref
from typing import Any, NamedTuple

import numpy as np
import pygfx as gfx
import signalling
from Qt import QtWidgets
from scipy import sparse
from scipy.sparse import csgraph

import skinned_alive
import skinned_alive.viewport
from skinned_alive import constants, preferences, resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

CURVE = "internal.flood_line.curve"
BLEND = "internal.flood_line.blend"

# -- The length of an edge between two vertices in the same place. A graph takes 0 to
# -- mean that there is no edge.
SHORTEST_EDGE = 1e-12

LINE_COLOUR = "#ffcc00"

# -- The sizes of what is drawn, in pixels
LINE_THICKNESS = 3
PICK_SIZE = 9
TICK_REACH = 9.0


# ----------------------------------------------------------------------------------------------------------------------
class _Line(NamedTuple):
    """
    The picked vertices of one mesh, and the route between each and the one before.
    """
    mesh: weakref.ref
    vertex_count: int
    picks: tuple[int, ...]

    # -- One for each pick but the first, with the vertices at both of its ends
    legs: tuple[np.ndarray, ...]

    # ------------------------------------------------------------------------------------------------------------------
    def route(self) -> np.ndarray:
        """
        Joins the legs.

        Returns:
            The vertices in order, where one may come more than once.

        """
        joined = [
            leg[1:]
            for leg in self.legs
        ]
        return np.concatenate([[self.picks[0]], *joined]).astype(np.int64)


# ----------------------------------------------------------------------------------------------------------------------
class FloodLineTool(skinned_alive.Tool):
    """
    Builds a line of vertices one pick at a time, and spreads the selected bones along
    it. The line is kept after a flood, so that it can be undone and tried again.
    """
    identifier = "flood_line"
    required_libraries = ["skinning", "painting", "screen_space"]
    label = "Flood Line"
    expose_to_domains = ["skinning"]
    order = 60

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=CURVE,
            label="Flood Line Curve",
            default_value="smooth",
            ui_type="string",
        ),
        skinned_alive.preferences.Preference(
            preference_id=BLEND,
            label="Flood Line Blend",
            default_value="replace",
            ui_type="string",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any):
        """
        Starts with no line, and watches which vertices are picked.

        Args:
            application: The App.

        """
        super().__init__(application)

        # -- With no keys until the user chooses some
        self.application().shortcuts.register_shortcut(
            identifier="tool.flood_line.add",
            callable_object=self.add,
            label="Add To Line",
        )

        # -- Emitted when the line or the bones which would be used change
        self.changed = signalling.Signal()

        self._line: _Line | None = None

        # -- The vertex the last selection picked, as (weak reference to its mesh,
        # -- vertex id), and what was selected then. The selection does not remember
        # -- which of its vertices was the last.
        self._last_pick: tuple | None = None
        self._selected: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

        # -- {viewport: what draws the line in it}
        self._drawings: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

        application.selection().changed.connect(self._on_selection_changed)
        application.scene_changed.connect(self._on_scene_changed)
        application.active_viewport_changed.connect(self._update_drawings)

    # -- Building the line
    # ------------------------------------------------------------------------------------------------------------------
    def add(self, *args: Any) -> None:
        """
        Adds the vertex which was just picked, with the shortest route along the
        edges from the one before.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        self._check_line()
        pick = self.last_pick()
        if pick is None:
            self._refuse(text="Click one vertex of a skinned mesh, then add it")
            return

        mesh, vertex = pick
        if not skinned_alive.library("skinning").skins_on_mesh(mesh=mesh):
            self._refuse(text=f"{_name(mesh)} has no skin")
            return

        if self._line is None:
            self._set_line(
                line=_Line(
                    mesh=weakref.ref(mesh),
                    vertex_count=mesh.trait("mesh").vertex_count(),
                    picks=(vertex,),
                    legs=(),
                ),
            )
            return

        if mesh is not self._line.mesh():
            self._refuse(text=f"The line is on {_name(self._line.mesh())}, so clear it to start one on {_name(mesh)}")
            return
        if vertex == self._line.picks[-1]:
            self._refuse(text=f"Vertex {vertex} is already the end of the line")
            return

        leg = self._shortest_route(mesh=mesh, start=self._line.picks[-1], end=vertex)
        if leg is None:
            self._refuse(text=f"No edges join vertex {vertex} to the line")
            return
        self._set_line(
            line=self._line._replace(
                picks=(*self._line.picks, vertex),
                legs=(*self._line.legs, leg),
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def back(self, *args: Any) -> None:
        """
        Takes off the last vertex which was added, and the route to it.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        self._check_line()
        if self._line is None:
            self._refuse(text="There is no line to go back along")
            return
        if len(self._line.picks) == 1:
            self._set_line(line=None)
            return
        self._set_line(
            line=self._line._replace(
                picks=self._line.picks[:-1],
                legs=self._line.legs[:-1],
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def clear(self, *args: Any) -> None:
        """
        Forgets the whole line.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        self._set_line(line=None)

    # ------------------------------------------------------------------------------------------------------------------
    def picks(self) -> list[int]:
        """
        Gives the vertices which were added.

        Returns:
            The vertex ids in order, which is empty when there is no line.

        """
        return list(self._line.picks) if self._line is not None else []

    # ------------------------------------------------------------------------------------------------------------------
    def route(self) -> np.ndarray:
        """
        Gives every vertex the line goes through.

        Returns:
            The vertex ids in order, which is empty when there is no line.

        """
        return self._line.route() if self._line is not None else np.zeros(0, dtype=np.int64)

    # ------------------------------------------------------------------------------------------------------------------
    def last_pick(self) -> tuple | None:
        """
        Gives the vertex the last selection picked.

        Returns:
            The mesh item and the vertex id, or None if it picked several or none.

        """
        if self._last_pick is None:
            return None
        reference, vertex = self._last_pick
        mesh = reference()
        if mesh is None or not self._in_scene(mesh=mesh) or vertex >= mesh.trait("mesh").vertex_count():
            return None
        return mesh, vertex

    # -- Flooding
    # ------------------------------------------------------------------------------------------------------------------
    def flood(self, *args: Any) -> None:
        """
        Weights the vertices on the line with the selected bones, where the first
        selected is at its start and the last at its end.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        self._check_line()
        painting = skinned_alive.library("painting")
        skinning = skinned_alive.library("skinning")
        bones = self.application().selection().items("bones")
        reason = self._refusal(bones=bones)
        if reason:
            self._refuse(text=reason)
            return

        mesh = self._line.mesh()
        route = self._line.route()
        distances = self._distances(mesh=mesh, route=route)

        # -- A vertex which the route passes more than once takes the middle of its
        # -- places
        vertices, indices, counts = np.unique(route, return_inverse=True, return_counts=True)
        places = np.bincount(indices, weights=distances / distances[-1]) / counts

        held_back, unweighted = 0, 0
        with skinned_alive.undo_chunk("Flood line"):
            for skin in skinning.skins_on_mesh(mesh=mesh):
                result = painting.write_gradient(
                    skin=skin,
                    vertices=vertices,
                    bones=bones,
                    places=places,
                    curve=preferences.get_preference(preference_id=CURVE),
                    blend=preferences.get_preference(preference_id=BLEND),
                )
                held_back += result.held_back
                unweighted += result.unweighted

        warnings = []
        if unweighted:
            warnings.append(f"{unweighted:,} with no weight on them left alone")
        repeated = int(np.count_nonzero(counts > 1))
        if repeated:
            warnings.append(f"{repeated:,} on the line more than once")
        self.send_message(
            **skinning.edit_message(
                text=f"Flooded a line of {len(vertices):,} vertices with {len(bones)} bones",
                held_back=held_back,
                warnings=warnings,
            ),
        )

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
        painting = skinned_alive.library("painting")
        colour = theme.domain_colour([domain.identifier] if domain else self.expose_to_domains)
        container = library.tool_container(label="Line", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "flood_line")
        for label, tool_tip, icon, operation, shortcut_identifier in (
            (
                "Add To Line",
                "Add the vertex just picked, by the shortest way along the edges",
                "line_add",
                self.add,
                "tool.flood_line.add",
            ),
            ("Back", "Take off the last vertex which was added", "line_back", self.back, None),
            ("Clear Line", "Forget the whole line", "close", self.clear, None),
        ):
            button = library.ColourButton(
                label=label,
                colour=colour,
                icon_path=resources.icon(icon),
                tool_tip=tool_tip,
            )
            button.clicked.connect(operation)
            if shortcut_identifier is not None:
                button.follow_shortcut(
                    shortcuts=self.application().shortcuts,
                    identifier=shortcut_identifier,
                )
            container.add_widget(button, label=label)

        flood = library.ColourButton(
            label="Flood Line",
            colour=colour,
            icon_path=resources.icon("flood_line"),
            tool_tip="Spread the selected bones along the line, in the order they were selected",
        )
        flood.setProperty("skinned_alive_tooltip", "flood_line")
        flood.clicked.connect(self.flood)
        container.add_widget(flood, label="Flood Line")
        container.add_widget(
            library.choice_setting(
                preference_id=CURVE,
                label="Line Curve",
                choices=painting.CURVES,
                colour=colour,
                icon_paths={
                    curve: resources.icon(f"curve_{curve}")
                    for curve in painting.CURVES
                },
                tool_tip="How each bone gives way to the next",
                help_page="flood_curve",
            ),
            label="Line Curve",
        )
        container.add_widget(
            library.choice_setting(
                preference_id=BLEND,
                label="Line Blend",
                choices=painting.BLENDS,
                colour=colour,
                icon_paths={
                    blend: resources.icon(f"blend_{blend}")
                    for blend in painting.BLENDS
                },
                tool_tip="Replace takes the weight of every other bone away. Within only\n"
                         "shares out what is already on the chosen bones",
                help_page="flood_blend",
            ),
            label="Line Blend",
        )

        tool_tip = flood.toolTip()

        def update_tool_tip(*args: Any) -> None:
            """
            Describes the line and the bones.

            Args:
                *args: Whatever the signal passes, which is not used.

            """
            flood.setToolTip(f"{tool_tip}\n{self.description()}")
            flood.setProperty("skinned_alive_status", self.description())

        update_tool_tip()
        self.changed.connect(update_tool_tip)
        container.destroyed.connect(lambda *args: self.changed.disconnect(update_tool_tip))
        return container

    # ------------------------------------------------------------------------------------------------------------------
    def description(self) -> str:
        """
        Describes the line and the bones which would be used.

        Returns:
            One line of text for each.

        """
        mesh = self._line.mesh() if self._line is not None else None
        text = "none"
        skins = []
        if mesh is not None and self._line_problem() == "":
            skins = skinned_alive.library("skinning").skins_on_mesh(mesh=mesh)
            route = self._line.route()
            length = self._distances(mesh=mesh, route=route)[-1]
            points = "1 point" if len(self._line.picks) == 1 else f"{len(self._line.picks)} points"
            count = "1 vertex" if len(route) == 1 else f"{len(route):,} vertices"
            text = f"{points} and {count} on {_name(mesh)}, {length:.4g} long"
        bones = skinned_alive.library("painting").bones_text(
            bones=self.application().selection().items("bones"),
            skins=skins,
        )
        return f"Line: {text}\nBones: {bones}"

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _refuse(self, text: str) -> None:
        """
        Says why nothing was done.

        Args:
            text: The reason.

        """
        self.send_message(text=text, kind=skinned_alive.MessageKind.REFUSAL)

    # ------------------------------------------------------------------------------------------------------------------
    def _refusal(self, bones: list) -> str:
        """
        Says why the line can not be flooded.

        Args:
            bones: The selected bones.

        Returns:
            The reason, or empty when it can be.

        """
        if self._line is None or len(self._line.picks) < 2:
            return "Add at least two vertices to the line"
        if len(bones) < 2:
            return "Select two or more bones, in order along the line"

        mesh = self._line.mesh()
        if not mesh.trait(constants.DEFAULT_TRAIT).is_drawable():
            return f"{_name(mesh)} is hidden"
        if not skinned_alive.library("skinning").skins_on_mesh(mesh=mesh):
            return f"{_name(mesh)} has no skin"
        if self._distances(mesh=mesh, route=self._line.route())[-1] <= 0.0:
            return "The line has no length"
        return ""

    # ------------------------------------------------------------------------------------------------------------------
    def _in_scene(self, mesh: Any) -> bool:
        """
        Says whether a mesh is still in the scene.

        Args:
            mesh: The mesh item.

        Returns:
            True if it is.

        """
        return self.application().scene().find_item(mesh.guid()) is mesh

    # ------------------------------------------------------------------------------------------------------------------
    def _line_problem(self) -> str:
        """
        Says why the line can no longer be used.

        Returns:
            The reason, or empty when it can be or there is none.

        """
        if self._line is None:
            return ""
        mesh = self._line.mesh()
        if mesh is None or not self._in_scene(mesh=mesh):
            return "The line was dropped, as its mesh has been deleted"
        if mesh.trait("mesh").vertex_count() != self._line.vertex_count:
            return f"The line was dropped, as the number of vertices of {_name(mesh)} has changed"
        return ""

    # ------------------------------------------------------------------------------------------------------------------
    def _check_line(self) -> bool:
        """
        Drops the line if it can no longer be used, and says so.

        Returns:
            True if there is still a line.

        """
        problem = self._line_problem()
        if problem:
            self._set_line(line=None)
            self.send_message(text=problem, kind=skinned_alive.MessageKind.PARTIAL)
        return self._line is not None

    # ------------------------------------------------------------------------------------------------------------------
    def _set_line(self, line: _Line | None) -> None:
        """
        Replaces the line. This is not recorded, as nothing in the scene changes.

        Args:
            line: The new line, or None.

        """
        self._line = line
        self._update_drawings()
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _shortest_route(mesh: Any, start: int, end: int) -> np.ndarray | None:
        """
        Finds the shortest way along the edges of the polygons, at rest.

        Args:
            mesh: The mesh item.
            start: The vertex to start from.
            end: The vertex to reach.

        Returns:
            The vertices from the start to the end, or None if nothing joins them.

        """
        skinning = skinned_alive.library("skinning")
        positions = skinning.rest_positions(mesh=mesh)
        edges = skinning.mesh_edges(mesh=mesh)
        lengths = np.linalg.norm(positions[edges[:, 0]] - positions[edges[:, 1]], axis=1)
        graph = sparse.csr_array(
            (np.maximum(lengths, SHORTEST_EDGE), (edges[:, 0], edges[:, 1])),
            shape=(len(positions), len(positions)),
        )
        _, previous = csgraph.dijkstra(
            graph,
            directed=False,
            indices=start,
            return_predecessors=True,
        )

        route = [end]
        while route[-1] != start:
            vertex = int(previous[route[-1]])
            if vertex < 0:
                return None
            route.append(vertex)
        return np.array(route[::-1], dtype=np.int64)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _distances(mesh: Any, route: np.ndarray) -> np.ndarray:
        """
        Measures how far along a route each of its vertices is, at rest.

        Args:
            mesh: The mesh item.
            route: The vertices in order.

        Returns:
            The distances, starting from 0.

        """
        positions = skinned_alive.library("skinning").rest_positions(mesh=mesh)[route]
        lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        return np.concatenate([[0.0], np.cumsum(lengths)])

    # ------------------------------------------------------------------------------------------------------------------
    def _on_selection_changed(self, type_identifier: str) -> None:
        """
        Notes which vertex was just picked.

        Args:
            type_identifier: The type of selection which changed.

        """
        if type_identifier == "bones":
            self._request_draws()
            self.changed.emit()
            return
        if type_identifier != "vertices":
            return

        selected = self.application().selection().get("vertices")
        added = []
        for mesh, vertices in selected.items():
            new = np.setdiff1d(vertices, self._selected.get(mesh, np.zeros(0, dtype=np.int64)))
            if len(new):
                added.append((mesh, new))
        count = sum(
            len(vertices)
            for vertices in selected.values()
        )

        # -- One on its own was picked, even if it was already selected among others
        if count == 1:
            added = list(selected.items())

        if len(added) == 1 and len(added[0][1]) == 1:
            mesh, vertices = added[0]
            self._last_pick = (weakref.ref(mesh), int(vertices[0]))
        else:
            self._last_pick = None
        self._selected = weakref.WeakKeyDictionary(selected)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_scene_changed(self, *args: Any) -> None:
        """
        Forgets the line, and watches the selection of the new scene.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self._last_pick = None
        self._selected = weakref.WeakKeyDictionary()
        self.application().selection().changed.connect(self._on_selection_changed)
        self._set_line(line=None)

    # -- Drawing
    # ------------------------------------------------------------------------------------------------------------------
    def _request_draws(self) -> None:
        """
        Asks each viewport which shows the line for a frame.

        """
        for viewport in list(self._drawings):
            viewport.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def _update_drawings(self, *args: Any) -> None:
        """
        Starts drawing the line in every viewport, or stops when there is none.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        viewports = self.application().viewports() if self._line is not None else []
        for viewport in list(self._drawings):
            if viewport not in viewports:
                self._drawings.pop(viewport).remove(viewport=viewport)

        for viewport in viewports:
            if viewport not in self._drawings:
                drawing = _RouteDrawing(
                    on_before_draw=functools.partial(self._draw, weakref.ref(viewport)),
                )
                drawing.add(viewport=viewport)
                self._drawings[viewport] = drawing
        self._request_draws()

    # ------------------------------------------------------------------------------------------------------------------
    def _draw(self, viewport_reference: weakref.ref, *args: Any) -> None:
        """
        Puts the line on the surface as it is posed, before each frame.

        Args:
            viewport_reference: A weak reference to the viewport.
            *args: Whatever the signal passes, which is not used.

        """
        viewport = viewport_reference()
        if viewport is None or not self._check_line():
            return

        mesh = self._line.mesh()
        route = self._line.route()
        matrix = mesh.trait("transform").world_matrix().raw()
        positions = mesh.trait("mesh").get_deformed_data().positions
        positions = positions @ matrix[:3, :3].T + matrix[:3, 3]
        self._drawings[viewport].update(
            viewport=viewport,
            route=positions[route],
            picks=positions[list(self._line.picks)],
            distances=self._distances(mesh=mesh, route=route),
            bone_count=len(self.application().selection().items("bones")),
        )


# ----------------------------------------------------------------------------------------------------------------------
class _RouteDrawing:
    """
    What shows the line in one viewport, over everything else.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, on_before_draw: Any):
        """
        Builds it, with nothing to show yet.

        Args:
            on_before_draw: What to call before each frame.

        """
        self._on_before_draw = on_before_draw
        self._line = gfx.Line(
            _geometry(positions=[]),
            gfx.LineMaterial(thickness=LINE_THICKNESS, color=LINE_COLOUR, depth_test=False),
        )
        self._ticks = gfx.Line(
            _geometry(positions=[]),
            gfx.LineSegmentMaterial(thickness=2, color="#ffffff", depth_test=False),
        )
        self._picks = gfx.Points(
            _geometry(positions=[]),
            gfx.PointsMarkerMaterial(
                size=PICK_SIZE,
                color=LINE_COLOUR,
                marker="square",
                edge_color="#000000",
                edge_width=1,
                depth_test=False,
            ),
        )
        self.group = gfx.Group()
        for world_object in (self._line, self._ticks, self._picks):
            world_object.render_order = skinned_alive.viewport.layers.ANNOTATION
            self.group.add(world_object)

    # ------------------------------------------------------------------------------------------------------------------
    def add(self, viewport: Any) -> None:
        """
        Shows it in a viewport.

        Args:
            viewport: The viewport.

        """
        viewport.interaction_drawn.add(self.group)
        viewport.before_draw.connect(self._on_before_draw)

    # ------------------------------------------------------------------------------------------------------------------
    def remove(self, viewport: Any) -> None:
        """
        Takes it out of a viewport, which may have been closed.

        Args:
            viewport: The viewport.

        """
        if viewport.is_closed():
            return
        viewport.before_draw.disconnect(self._on_before_draw)
        viewport.interaction_drawn.remove(self.group)
        viewport.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def update(
        self,
        viewport: Any,
        route: np.ndarray,
        picks: np.ndarray,
        distances: np.ndarray,
        bone_count: int,
    ) -> None:
        """
        Moves it to where the surface is now.

        Args:
            viewport: The viewport.
            route: The position of each vertex on the route.
            picks: The position of each vertex which was added.
            distances: How far along the route each of its vertices is at rest.
            bone_count: How many bones are selected, each of which has a tick.

        """
        self._picks.geometry = _geometry(positions=picks)
        self._line.geometry = _geometry(positions=route)
        self._line.visible = len(route) > 1
        self._ticks.visible = bone_count > 1 and distances[-1] > 0.0
        if not self._ticks.visible:
            return

        # -- Between which two vertices each bone is, and how far from the first
        places = np.linspace(0.0, distances[-1], bone_count)
        ends = np.clip(np.searchsorted(distances, places), 1, len(distances) - 1)
        lengths = np.maximum(distances[ends] - distances[ends - 1], SHORTEST_EDGE)
        fractions = np.clip((places - distances[ends - 1]) / lengths, 0.0, 1.0)[:, np.newaxis]
        along = route[ends] - route[ends - 1]
        middles = route[ends - 1] + along * fractions

        # -- Across the line as it is seen, and the same size at any distance
        screen_space = skinned_alive.library("screen_space")
        across = np.cross(along, viewport.navigation.forward())
        norms = np.linalg.norm(across, axis=1, keepdims=True)
        across = np.where(norms > 1e-12, across / np.maximum(norms, 1e-12), viewport.camera.world.right)
        reach = screen_space.units_per_pixel(viewport=viewport, positions=middles)[:, np.newaxis] * TICK_REACH
        self._ticks.geometry = _geometry(
            positions=np.stack([middles - across * reach, middles + across * reach], axis=1),
        )


# ----------------------------------------------------------------------------------------------------------------------
def _geometry(positions: Any) -> gfx.Geometry:
    """
    Makes the geometry of a line or of points.

    Args:
        positions: The positions, of which there may be none.

    Returns:
        The geometry. One with no positions has two in the same place, as pygfx
        needs some.

    """
    positions = np.asarray(positions, dtype=np.float32).reshape(-1, 3)
    return gfx.Geometry(positions=positions if len(positions) else np.zeros((2, 3), dtype=np.float32))


# ----------------------------------------------------------------------------------------------------------------------
def _name(mesh: Any) -> str:
    """
    Gives what to call a mesh in a message.

    Args:
        mesh: The mesh item.

    Returns:
        Its name.

    """
    return mesh.name() or "an unnamed mesh"

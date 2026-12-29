"""
Gives each selected vertex to one of the selected bones, divided by a plane at each
bone along the chain. This is a fast start for a spine or a tail.
"""
import weakref
from typing import Any

import numpy as np
import pygfx as gfx
from Qt import QtWidgets

import skinned_alive
import skinned_alive.viewport
from skinned_alive import preferences, resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

FORWARD_AXIS = "internal.forward_flood.axis"
FORWARD_OFFSET = "internal.forward_flood.offset"

# -- {what is stored and shown: (column of the matrix of a bone, direction)}
AXES = {
    "+X": (0, 1.0),
    "-X": (0, -1.0),
    "+Y": (1, 1.0),
    "-Y": (1, -1.0),
    "+Z": (2, 1.0),
    "-Z": (2, -1.0),
}

# -- How the planes look which show while the offset is dragged
PLANE_COLOUR = "#ffffff"
PLANE_OPACITY = 0.3
OUTLINE_THICKNESS = 1.5

# -- How large those planes are beside the part of the mesh they cut, and from the
# -- middle to the sides of one when there is nothing to measure
PLANE_MARGIN = 1.5
DEFAULT_HALF_SIZE = 10.0


# ----------------------------------------------------------------------------------------------------------------------
class OffsetPlanes:
    """
    Draws a square at each bone, where the flood would divide the vertices.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self):
        """
        Starts with nothing drawn.

        """
        # -- {viewport: (the group which is in it, the fill, the outline)}
        self._drawn: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

        # -- The corners of each square with no offset, shape (B, 4, 3), and the way
        # -- each one faces, shape (B, 3)
        self._corners = np.zeros((0, 4, 3))
        self._normals = np.zeros((0, 3))

    # ------------------------------------------------------------------------------------------------------------------
    def show(self, viewports: list, matrices: np.ndarray, axis: str, half_sizes: np.ndarray, offset: float) -> None:
        """
        Draws the planes, in place of any others.

        Args:
            viewports: The viewports to draw them in.
            matrices: The world matrix of each bone, shape (B, 4, 4).
            axis: Which axis of the bones they face along, from AXES.
            half_sizes: From the middle of each square to its sides, shape (B,).
            offset: How far each is from its bone.

        """
        self.hide()
        if not len(matrices):
            return

        origins, self._normals = planes_of(matrices=matrices, axis=axis, offset=0.0)

        # -- Square to the plane even if the bone is sheared
        sideways = matrices[:, :3, (AXES[axis][0] + 1) % 3]
        sideways = sideways - self._normals * (sideways * self._normals).sum(axis=1, keepdims=True)
        sideways = sideways / np.maximum(np.linalg.norm(sideways, axis=1, keepdims=True), 1e-12)
        upwards = np.cross(self._normals, sideways)
        reaches = np.asarray(half_sizes)[:, np.newaxis]
        self._corners = np.stack(
            [
                origins + (sideways * across + upwards * up) * reaches
                for across, up in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ],
            axis=1,
        )

        fill_positions, outline_positions = self._positions(offset=offset)
        firsts = np.arange(len(matrices))[:, np.newaxis, np.newaxis] * 4
        triangles = (firsts + np.array([[0, 1, 2], [0, 2, 3]])).reshape(-1, 3)
        for viewport in viewports:
            # -- The fill is hidden by what is in front of it, which shows where it
            # -- cuts the mesh, but the outline can always be seen
            fill = gfx.Mesh(
                gfx.Geometry(positions=fill_positions.copy(), indices=triangles.astype(np.uint32)),
                gfx.MeshBasicMaterial(
                    color=PLANE_COLOUR,
                    opacity=PLANE_OPACITY,
                    side="both",
                    alpha_mode="blend",
                    depth_write=False,
                    pick_write=False,
                ),
            )
            outline = gfx.Line(
                gfx.Geometry(positions=outline_positions.copy()),
                gfx.LineSegmentMaterial(
                    thickness=OUTLINE_THICKNESS,
                    color=PLANE_COLOUR,
                    depth_test=False,
                    pick_write=False,
                ),
            )
            group = gfx.Group()
            for world_object in (fill, outline):
                world_object.render_order = skinned_alive.viewport.layers.ANNOTATION
                group.add(world_object)
            viewport.interaction_drawn.add(group)
            viewport.request_draw()
            self._drawn[viewport] = (group, fill, outline)

    # ------------------------------------------------------------------------------------------------------------------
    def move(self, offset: float) -> None:
        """
        Moves the planes which are drawn.

        Args:
            offset: How far each is from its bone.

        """
        positions = self._positions(offset=offset)
        for viewport, (_, *world_objects) in list(self._drawn.items()):
            if viewport.is_closed():
                continue
            for world_object, moved in zip(world_objects, positions):
                buffer = world_object.geometry.positions
                buffer.data[:] = moved
                buffer.update_full()
            viewport.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def hide(self) -> None:
        """
        Stops drawing them.

        """
        for viewport, (group, *_) in list(self._drawn.items()):
            if not viewport.is_closed():
                viewport.interaction_drawn.remove(group)
                viewport.request_draw()
        self._drawn.clear()

    # ------------------------------------------------------------------------------------------------------------------
    def _positions(self, offset: float) -> tuple[np.ndarray, np.ndarray]:
        """
        Works out where to draw the planes.

        Args:
            offset: How far each is from its bone.

        Returns:
            The corners of the squares, and both ends of each of their sides.

        """
        corners = (self._corners + self._normals[:, np.newaxis] * offset).astype(np.float32)
        return corners.reshape(-1, 3), corners[:, [0, 1, 1, 2, 2, 3, 3, 0]].reshape(-1, 3)


# ----------------------------------------------------------------------------------------------------------------------
def planes_of(matrices: np.ndarray, axis: str, offset: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Gives the plane of each bone.

    Args:
        matrices: The world matrix of each bone, shape (B, 4, 4).
        axis: Which axis of the bones they face along, from AXES.
        offset: How far each is from its bone, along that axis.

    Returns:
        A point on each plane, and the way each faces, both of shape (B, 3).

    """
    column, direction = AXES[axis]

    # -- Normalised, so that a bone which is scaled is no different
    normals = matrices[:, :3, column] * direction
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return matrices[:, :3, 3] + normals * offset, normals


# ----------------------------------------------------------------------------------------------------------------------
class ForwardFloodTool(skinned_alive.Tool):
    """
    Divides vertices between the bones of a chain, which should be fairly straight.
    """
    identifier = "forward_flood"
    required_libraries = ["skinning"]
    label = "Forward Flood"
    expose_to_domains = ["skinning"]
    order = 40

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=FORWARD_AXIS,
            label="Forward Axis",
            default_value="+Y",
            ui_type="enum",
            options=list(AXES),
        ),
        skinned_alive.preferences.Preference(
            preference_id=FORWARD_OFFSET,
            label="Forward Offset",
            default_value=5.0,
            ui_type="float",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any):
        """
        Starts with no planes drawn.

        Args:
            application: The App this is a tool of.

        """
        super().__init__(application=application)

        # -- With no keys until the user chooses some
        self.application().shortcuts.register_shortcut(
            identifier="tool.forward_flood.flood",
            callable_object=self.flood,
            label="Forward Flood",
        )
        self._offset_planes = OffsetPlanes()

    # ------------------------------------------------------------------------------------------------------------------
    def flood(self, *args: Any) -> None:
        """
        Gives each selected vertex to the last selected bone it is in front of,
        with those furthest up the hierarchy first. One behind them all goes to
        the first bone.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        skinning = skinned_alive.library("skinning")
        selection = self.application().selection()
        found = skinning.skins_in_selection(selection=selection)
        bones, branches = self._chain(selected=set(selection.items("bones")))
        if not found or not bones:
            self.send_message(
                text="Select the bones of the chain as well" if found else "Select skinned vertices, and some bones",
                kind=skinned_alive.MessageKind.REFUSAL,
            )
            return

        origins, normals = planes_of(
            matrices=self._rest_matrices(bones=bones),
            axis=preferences.get_preference(preference_id=FORWARD_AXIS),
            offset=float(preferences.get_preference(preference_id=FORWARD_OFFSET)),
        )

        count, held_back = 0, 0
        with skinned_alive.undo_chunk("Forward flood"):
            for skin, vertices in found:
                positions = skinning.rest_positions(mesh=skin.item().trait("deformer").mesh())[vertices]
                owners = self._owners(
                    positions=positions,
                    origins=origins,
                    normals=normals,
                )
                count += len(vertices)
                held_back += len(
                    skinning.write_rows(
                        skin=skin,
                        vertices=vertices,
                        bones=bones,
                        rows=np.eye(len(bones))[owners],
                    ),
                )

        between = "1 bone" if len(bones) == 1 else f"{len(bones)} bones"
        self.send_message(
            **skinning.edit_message(
                text=f"Flooded {count:,} {'vertex' if count == 1 else 'vertices'} between {between}",
                held_back=held_back,
                warnings=["the bones branch, so check where the branches meet"] if branches else [],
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
        colour = theme.domain_colour([domain.identifier] if domain else self.expose_to_domains)
        container = library.tool_container(label="Forward", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "forward_flood")
        button = library.ColourButton(
            label="Forward Flood",
            colour=colour,
            icon_path=resources.icon("forward_flood"),
            tool_tip=(
                "Divide the selected vertices between the selected bones, by a\n"
                "plane at each. If nearly all of them go to one bone, choose the\n"
                "opposite axis"
            ),
        )
        button.setProperty("skinned_alive_tooltip", "forward_flood")
        button.clicked.connect(self.flood)
        button.follow_shortcut(
            shortcuts=self.application().shortcuts,
            identifier="tool.forward_flood.flood",
        )
        container.add_widget(button, label="Forward Flood")
        container.add_widget(
            library.choice_setting(
                preference_id=FORWARD_AXIS,
                label="Forward Axis",
                choices={
                    axis: axis
                    for axis in AXES
                },
                colour=colour,
                tool_tip="The axis of the bones which points down the chain",
                help_page="forward_flood_axis",
            ),
            label="Forward Axis",
        )
        offset_button = library.number_setting(
            preference_id=FORWARD_OFFSET,
            label="Forward Offset",
            colour=colour,
            min_value=-50.0,
            max_value=50.0,
            icon_path=resources.icon("forward_offset"),
            tool_tip=(
                "How far along the forward axis from each bone the vertices are\n"
                "divided. Below 0 is back towards the bone before"
            ),
            help_page="forward_flood_offset",
            reset_value=0.0,
        )
        offset_button.drag_started.connect(self._show_planes)
        offset_button.value_changed.connect(self._offset_planes.move)
        offset_button.drag_finished.connect(lambda value: self._offset_planes.hide())

        # -- It may be closed in the middle of a drag
        offset_button.destroyed.connect(lambda *args: self._offset_planes.hide())
        container.add_widget(offset_button, label="Forward Offset")
        return container

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _show_planes(self, offset: float) -> None:
        """
        Shows where the selected bones would divide the vertices.

        Args:
            offset: The offset to show them with.

        """
        bones, _ = self._chain(selected=set(self.application().selection().items("bones")))
        if not bones:
            return

        # -- Where the bones are now, so that they are in the right place on a mesh
        # -- which is posed
        self._offset_planes.show(
            viewports=self.application().viewports(),
            matrices=np.array(
                [
                    bone.trait("transform").world_matrix().raw()
                    for bone in bones
                ],
            ),
            axis=preferences.get_preference(preference_id=FORWARD_AXIS),
            half_sizes=self._half_sizes(bones=bones),
            offset=offset,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _half_sizes(self, bones: list) -> np.ndarray:
        """
        Works out how large to draw the plane of each bone, so that it is a little
        larger than the part of the selected vertices which is near it.

        Args:
            bones: The bones.

        Returns:
            From the middle of each square to its sides, shape (B,).

        """
        origins, normals = planes_of(
            matrices=self._rest_matrices(bones=bones),
            axis=preferences.get_preference(preference_id=FORWARD_AXIS),
            offset=0.0,
        )
        between = np.linalg.norm(origins[:, np.newaxis] - origins, axis=2)
        between[between < 1e-9] = np.inf
        nearest = between.min(axis=1)

        skinning = skinned_alive.library("skinning")
        positions = [
            skinning.rest_positions(mesh=skin.item().trait("deformer").mesh())[vertices]
            for skin, vertices in skinning.skins_in_selection(selection=self.application().selection())
        ]
        positions = np.concatenate(positions) if positions else np.zeros((0, 3))

        half_sizes = np.full(len(bones), np.nan)
        for index, (origin, normal) in enumerate(zip(origins, normals)):
            away = positions - origin
            ahead = away @ normal
            is_near = np.abs(ahead) < nearest[index]
            if is_near.any():
                # -- The middle one, as a fin would make the furthest far too large
                across = np.linalg.norm(away[is_near] - np.outer(ahead[is_near], normal), axis=1)
                half_sizes[index] = np.median(across) * PLANE_MARGIN

        # -- One with nothing near it is like the others, or else fits between the bones
        is_known = half_sizes > 1e-9
        if is_known.any():
            fallback = np.median(half_sizes[is_known])
        else:
            distances = nearest[np.isfinite(nearest)]
            fallback = np.median(distances) * 0.5 if len(distances) else DEFAULT_HALF_SIZE
        return np.where(is_known, half_sizes, fallback)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _rest_matrices(bones: list) -> np.ndarray:
        """
        Gives where the bones are at rest.

        Args:
            bones: The bones.

        Returns:
            Their world matrices, shape (B, 4, 4).

        """
        return np.array(
            [
                bone.trait("transform").base_world_matrix().raw()
                for bone in bones
            ],
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _chain(self, selected: set) -> tuple[list, bool]:
        """
        Puts the selected bones in the order of the hierarchy, whatever order they
        were selected in.

        Args:
            selected: The bones.

        Returns:
            The bones with parents first, and whether they branch. Bones between
            them which are not selected are passed over.

        """
        ordered = []

        # -- How many selected bones are the next below each, or below none
        next_counts = {}

        def visit(item: Any, above: Any) -> None:
            """
            Adds an item and everything below it.

            Args:
                item: The item.
                above: The nearest selected bone above it, or None.

            """
            pending = [(item, above)]
            while pending:
                item, above = pending.pop()
                if item in selected:
                    ordered.append(item)
                    next_counts[above] = next_counts.get(above, 0) + 1
                    above = item

                # -- Not everything can have children, such as a material
                if item.has_trait("hierarchical"):
                    pending.extend(
                        (child, above)
                        for child in reversed(item.children())
                    )

        for root in self.application().scene().root_items():
            visit(item=root, above=None)
        return ordered, max(next_counts.values(), default=0) > 1

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _owners(positions: np.ndarray, origins: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """
        Finds the last plane each position is in front of.

        Args:
            positions: The positions, shape (V, 3).
            origins: A point on each plane, shape (B, 3).
            normals: The way each plane faces, shape (B, 3).

        Returns:
            The index of the plane for each position, which is 0 when it is
            behind them all.

        """
        owners = np.zeros(len(positions), dtype=np.int64)
        for index, (origin, normal) in enumerate(zip(origins, normals)):
            owners[(positions - origin) @ normal > 0.0] = index
        return owners

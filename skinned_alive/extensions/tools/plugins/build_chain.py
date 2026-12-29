"""
Lays out a chain of bones by clicking in the viewport, each below the one before.
"""
from typing import Any

import numpy as np
import signalling
from Qt import QtWidgets

import skinned_alive
from skinned_alive import constants, preferences, resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

PLACEMENT = "internal.build_chain.placement"

# -- The settings of Align Axis, as a finished chain is aligned in the same way
FORWARD_AXIS = "internal.align_axis.forward_axis"
UP_AXIS = "internal.align_axis.up_axis"

PLACEMENTS = {
    "view_plane": "View Plane",
    "centre_of_geometry": "Center of Geometry",
}

# -- How far the pointer moves, in logical pixels, before a press becomes a drag
DRAG_DISTANCE = 3.0

# -- The least cosine between the view and an axis for it to be straight down the axis
STRAIGHT_DOWN = 1.0 - 1e-6

LEFT_BUTTON = 1
RIGHT_BUTTON = 2


# ----------------------------------------------------------------------------------------------------------------------
class BuildChainTool(skinned_alive.Tool):
    """
    Runs until it is switched off, and then aligns the bones it has made.
    """
    identifier = "build_chain"
    required_libraries = ["transforms", "screen_space"]
    label = "Build Chain"
    expose_to_domains = ["creation"]
    order = 30

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=PLACEMENT,
            label="Chain Placement",
            default_value="view_plane",
            ui_type="string",
        ),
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
        Starts switched off.

        Args:
            application: The App.

        """
        super().__init__(application)

        # -- With no keys until the user chooses some
        self.application().shortcuts.register_shortcut(
            identifier="tool.build_chain.toggle",
            callable_object=self.toggle,
            label="Start or stop Build Chain",
        )

        # -- Emitted when it starts and stops
        self.running_changed = signalling.Signal()
        self._session: _ChainSession | None = None
        application.save_started.connect(self._on_save_started)
        application.save_finished.connect(self._on_save_finished)

    # -- Running
    # ------------------------------------------------------------------------------------------------------------------
    def start(self, viewport: Any = None) -> None:
        """
        Goes to the bind pose until the chain is finished, and lets bones be placed in a
        viewport. The first goes below the active item.

        Args:
            viewport: The viewport, or None for the active one.

        """
        viewport = viewport or self.application().active_viewport()
        if viewport is None:
            return

        transforms = skinned_alive.library("transforms")
        items = transforms.selected_items(selection=self.application().selection())
        parent = items[-1] if items else None
        problem = self._axes_problem()
        if not problem and parent is not None and parent.trait("hierarchical").are_children_locked():
            problem = f"Nothing can go below {transforms.name_of(item=parent)}"
        muted = []
        bind_pose = transforms.bind_pose(scene=self.application().scene())
        if not problem:
            # -- Only a way of looking at the scene, so there is nothing to undo
            with skinned_alive.undo_suspended():
                problem, muted = bind_pose.enter()
        if problem:
            self.send_message(text=problem, kind=skinned_alive.MessageKind.REFUSAL)
            return
        if muted:
            self.send_message(
                text=f"Building in the bind pose, muting {', '.join(muted)} until the chain is finished",
                kind=skinned_alive.MessageKind.SUCCESS,
            )

        session = _ChainSession(tool=self, viewport=viewport, parent=parent, bind_pose=bind_pose)
        viewport.begin_interaction(
            handlers={
                "pointer_down": session.on_pointer_down,
                "pointer_move": session.on_pointer_move,
                "pointer_up": session.on_pointer_up,
                "key_down": session.on_key_down,
            },
            on_end=session.on_end,
            buttons=[LEFT_BUTTON, RIGHT_BUTTON],
        )
        viewport.canvas.set_cursor("crosshair")
        self._session = session
        self.running_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def stop(self) -> None:
        """
        Finishes the chain, if one is being built.

        """
        if self._session is not None:
            self._session.viewport.end_interaction()

    # ------------------------------------------------------------------------------------------------------------------
    def toggle(self, *args: Any) -> None:
        """
        Starts, or finishes if it is running.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        if self.is_running():
            self.stop()
        else:
            self.start()

    # ------------------------------------------------------------------------------------------------------------------
    def is_running(self) -> bool:
        """
        Says whether a chain is being built.

        Returns:
            True if it is.

        """
        return self._session is not None

    # ------------------------------------------------------------------------------------------------------------------
    def session_ended(self, bones: list) -> None:
        """
        Aligns the finished chain, as a step of its own. The session calls this once it
        is over.

        Args:
            bones: The bones of the chain.

        """
        self._session = None
        self.running_changed.emit()
        if not bones:
            return

        problem = self._axes_problem()
        if problem:
            self.send_message(
                text=f"The chain was not aligned. {problem}",
                kind=skinned_alive.MessageKind.PARTIAL,
            )
            return
        skinned_alive.library("transforms").align_bones(
            bones=bones,
            forward_axis=preferences.get_preference(preference_id=FORWARD_AXIS),
            up_axis=preferences.get_preference(preference_id=UP_AXIS),
        )
        self.send_message(
            text=f"Built a chain of {len(bones)} {'bone' if len(bones) == 1 else 'bones'}",
            kind=skinned_alive.MessageKind.SUCCESS,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_save_started(self) -> None:
        """
        Puts the layers back for the file, as the bind pose is only shown meanwhile.

        """
        if self._session is not None:
            with skinned_alive.undo_suspended():
                self._session.bind_pose.leave()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_save_finished(self) -> None:
        """
        Goes back to the bind pose.

        """
        if self._session is not None:
            with skinned_alive.undo_suspended():
                self._session.bind_pose.enter()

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
        container = library.tool_container(label="Chain", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "build_chain")
        button = library.ColourButton(
            label="Build Chain",
            colour=colour,
            icon_path=resources.icon("build_chain"),
            tool_tip="Click to place bones, each below the one before, starting below the\n"
                     "active item. Drag to move one. Right-click finishes the chain and\n"
                     "aligns it. The bind pose is shown meanwhile",
            is_switch=True,
        )
        button.setProperty("skinned_alive_tooltip", "build_chain")
        button.clicked.connect(self.toggle)
        button.follow_shortcut(
            shortcuts=self.application().shortcuts,
            identifier="tool.build_chain.toggle",
        )
        button.follow(is_active=self.is_running, changed=self.running_changed)
        container.add_widget(button, label="Build Chain")
        container.add_widget(
            library.choice_setting(
                preference_id=PLACEMENT,
                label="Chain Placement",
                choices=PLACEMENTS,
                colour=colour,
                icon_paths={
                    placement: resources.icon(f"place_{placement}")
                    for placement in PLACEMENTS
                },
                tool_tip="View Plane goes through the middle of the view, or of the world when\n"
                         "looking straight down an axis. Center of Geometry goes inside the\n"
                         "mesh under the pointer",
                help_page="build_chain_placement",
            ),
            label="Chain Placement",
        )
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
    def _axes_problem() -> str:
        """
        Says why a chain could not be aligned.

        Returns:
            The reason, or empty when it can be.

        """
        if skinned_alive.library("transforms").are_same_axis(
            preferences.get_preference(preference_id=FORWARD_AXIS),
            preferences.get_preference(preference_id=UP_AXIS),
        ):
            return "The forward axis and the up axis are the same, so change one of them"
        return ""


# ----------------------------------------------------------------------------------------------------------------------
class _ChainSession:
    """
    The tool while it runs in a viewport.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, tool: BuildChainTool, viewport: Any, parent: Any, bind_pose: Any):
        """
        Starts with no bones.

        Args:
            tool: The tool.
            viewport: The viewport.
            parent: What the first bone goes below, or None.
            bind_pose: The bind pose, which has been entered.

        """
        self.tool = tool
        self.bind_pose = bind_pose
        self.viewport = viewport
        self._scene = tool.application().scene()
        self._parent = parent

        # -- Every bone which was made. Those which have been undone are still in here,
        # -- as a redo brings them back.
        self._bones = []

        # -- While the button is down: the bone, which is not recorded until it goes up,
        # -- where the pointer and the bone were at first, and the triangles of each mesh
        self._shown = None
        self._press: np.ndarray | None = None
        self._first_position: np.ndarray | None = None
        self._is_dragging = False
        self._surfaces: list[np.ndarray] = []

    # -- Events
    # ------------------------------------------------------------------------------------------------------------------
    def on_pointer_down(self, event: Any) -> None:
        """
        Adds a bone, or finishes with the right button.

        Args:
            event: The pygfx pointer event.

        """
        held = {
            modifier.lower()
            for modifier in event.modifiers or ()
        }
        if "alt" in held:
            return
        if event.button == RIGHT_BUTTON:
            self.viewport.end_interaction()
        if event.button != LEFT_BUTTON or self._shown is not None:
            return

        # -- An undo may have brought a layer back
        transforms = skinned_alive.library("transforms")
        with skinned_alive.undo_suspended():
            problem, _ = self.bind_pose.enter()
        if problem:
            self.tool.send_message(text=problem, kind=skinned_alive.MessageKind.REFUSAL)
            return

        self._press = np.array([event.x, event.y], dtype=np.float64)
        self._is_dragging = False
        self._surfaces = self._visible_surfaces()
        self._first_position = None
        self._first_position = self._position_at(pointer=self._press)
        with skinned_alive.undo_suspended():
            self._shown = self._add_bone(
                name=transforms.free_name(scene=self._scene, name="Bone_", digits=3),
                position=self._first_position,
            )
        self.viewport.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def on_pointer_move(self, event: Any) -> None:
        """
        Carries the bone once the pointer has gone far enough.

        Args:
            event: The pygfx pointer event.

        """
        if self._shown is None:
            return
        pointer = np.array([event.x, event.y], dtype=np.float64)
        self._is_dragging |= bool(np.linalg.norm(pointer - self._press) > DRAG_DISTANCE)
        if not self._is_dragging:
            return
        with skinned_alive.undo_suspended():
            skinned_alive.library("transforms").set_rest_position(
                item=self._shown,
                position=self._position_at(pointer=pointer),
            )
        self.viewport.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def on_pointer_up(self, event: Any) -> None:
        """
        Leaves the bone where it is.

        Args:
            event: The pygfx pointer event.

        """
        if event.button == LEFT_BUTTON:
            self._keep_bone()

    # ------------------------------------------------------------------------------------------------------------------
    def on_key_down(self, key: str) -> bool:
        """
        Finishes with escape. Every other key is used while the button is down, as
        nothing may change under it.

        Args:
            key: The key in canonical form.

        Returns:
            True if the key was used.

        """
        if key == "escape":
            self.viewport.end_interaction()
            return True
        return self._shown is not None

    # ------------------------------------------------------------------------------------------------------------------
    def on_end(self) -> None:
        """
        Finishes the chain. Nothing more is done to a scene which is gone.

        """
        # -- The canvas may already be gone once the viewport is closed
        if not self.viewport.is_closed():
            self.viewport.canvas.set_cursor("default")

        bones = []
        if self.tool.application().scene() is self._scene:
            self._keep_bone()
            bones = self._chain()
        with skinned_alive.undo_suspended():
            self.bind_pose.leave()
        self.tool.session_ended(bones=bones)

    # -- Bones
    # ------------------------------------------------------------------------------------------------------------------
    def _chain(self) -> list:
        """
        Gives the bones which are still in the scene.

        Returns:
            The bones, from the first.

        """
        return [
            bone
            for bone in self._bones
            if self._scene.find_item(bone.guid()) is bone
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def _keep_bone(self) -> None:
        """
        Swaps the bone which is being shown for one which is recorded, so that adding it
        and dragging it are one step.

        """
        if self._shown is None:
            return
        shown, self._shown = self._shown, None
        name = shown.name()
        position = shown.trait("transform").base_world_matrix().raw()[:3, 3].copy()
        with skinned_alive.undo_suspended():
            shown.delete()

        chain = self._chain()
        with skinned_alive.undo_chunk("Add bone to chain"):
            bone = self._add_bone(name=name, position=position)
            self.tool.application().selection().select_items(items=[bone])
        self._bones = [*chain, bone]
        self.viewport.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def _add_bone(self, name: str, position: np.ndarray) -> Any:
        """
        Adds a bone to the end of the chain.

        Args:
            name: Its name.
            position: Where it is in the world.

        Returns:
            The bone.

        """
        parent = self._parent
        if parent is not None and self._scene.find_item(parent.guid()) is not parent:
            parent = None
        chain = self._chain()
        if chain:
            parent = chain[-1]

        bone = self._scene.add_item("bone")
        bone.set_name(name=name)
        if parent is not None:
            bone.set_parent(
                parent=parent,
                retain_worldspace_transform=False,
            )
        skinned_alive.library("transforms").set_rest_position(item=bone, position=position)
        return bone

    # -- Placing
    # ------------------------------------------------------------------------------------------------------------------
    def _position_at(self, pointer: np.ndarray) -> np.ndarray:
        """
        Gives where a bone goes for a place on the screen.

        Args:
            pointer: The place, in logical pixels.

        Returns:
            The world position.

        """
        origin, direction = skinned_alive.library("screen_space").ray(
            viewport=self.viewport,
            x=pointer[0],
            y=pointer[1],
        )
        forward = self.viewport.navigation.forward()
        if preferences.get_preference(preference_id=PLACEMENT) == "centre_of_geometry":
            distance = middle_distance(
                surfaces=self._surfaces,
                origin=origin,
                direction=direction,
            )
            if distance is not None:
                return origin + direction * distance

            # -- A drag which leaves the mesh stays as deep as where it began, as the bone
            # -- would jump otherwise
            if self._first_position is not None:
                return _on_plane(origin, direction, point=self._first_position, normal=forward)

        # -- Straight down an axis, bones go where the other two axes are
        axis = int(np.argmax(np.abs(forward)))
        if abs(forward[axis]) >= STRAIGHT_DOWN:
            position = _on_plane(origin, direction, point=np.zeros(3), normal=np.eye(3)[axis])
            if np.dot(position - origin, direction) > 0.0:
                return position
        return _on_plane(origin, direction, point=self.viewport.navigation.centre(), normal=forward)

    # ------------------------------------------------------------------------------------------------------------------
    def _visible_surfaces(self) -> list[np.ndarray]:
        """
        Gathers the triangles of every mesh which is drawn.

        Returns:
            One array of shape (T, 3, 3) for each, in the world.

        """
        if preferences.get_preference(preference_id=PLACEMENT) != "centre_of_geometry":
            return []

        surfaces = []
        for mesh in self._scene.items_with_traits(["mesh", "transform"]):
            if not mesh.trait(constants.DEFAULT_TRAIT).is_drawable():
                continue
            mesh_data = mesh.trait("mesh").get_deformed_data()
            corners = skinned_alive.lib.types.mesh.triangulate(mesh_data=mesh_data)
            if not len(corners):
                continue
            matrix = mesh.trait("transform").world_matrix().raw()
            positions = np.asarray(mesh_data.positions, dtype=np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
            surfaces.append(positions[np.asarray(mesh_data.face_vertex_indices)[corners]])
        return surfaces


# ----------------------------------------------------------------------------------------------------------------------
def middle_distance(surfaces: list[np.ndarray], origin: np.ndarray, direction: np.ndarray) -> float | None:
    """
    Finds the middle of the first mesh a ray goes into, which is half way to where it next
    crosses the same mesh.

    Args:
        surfaces: The triangles of each mesh, each of shape (T, 3, 3).
        origin: Where the ray starts.
        direction: Its unit direction.

    Returns:
        How far along the ray it is, or None when it misses everything.

    """
    if not surfaces:
        return None
    crossings = [
        ray_crossings(triangles=triangles, origin=origin, direction=direction)
        for triangles in surfaces
    ]
    entered = min(crossings, key=lambda distances: distances.min(initial=np.inf))
    if not len(entered):
        return None

    # -- An edge which two triangles share is crossed twice in the same place
    bounds = np.concatenate(
        [
            [triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))]
            for triangles in surfaces
        ],
    )
    radius = float(np.linalg.norm(np.ptp(bounds, axis=0))) / 2.0
    first = float(entered.min())
    after = entered[entered > first + 1e-5 * max(radius, 1.0)]
    return (first + float(after.min())) / 2.0 if len(after) else first


# ----------------------------------------------------------------------------------------------------------------------
def ray_crossings(triangles: np.ndarray, origin: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """
    Finds where a ray crosses triangles, from either side (Moller and Trumbore).

    Args:
        triangles: The corners of each, shape (T, 3, 3).
        origin: Where the ray starts.
        direction: Its unit direction.

    Returns:
        How far along the ray each crossing is, in no order.

    """
    first = triangles[:, 1] - triangles[:, 0]
    second = triangles[:, 2] - triangles[:, 0]
    across = np.cross(direction, second)
    determinants = np.einsum("ij,ij->i", first, across)
    is_level = determinants == 0.0
    scales = 1.0 / np.where(is_level, 1.0, determinants)

    offsets = origin - triangles[:, 0]
    u = np.einsum("ij,ij->i", offsets, across) * scales
    turned = np.cross(offsets, first)
    v = turned @ direction * scales
    distances = np.einsum("ij,ij->i", second, turned) * scales

    # -- A little over the edges, so that a ray along one can not slip between them
    is_inside = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9)
    return distances[~is_level & is_inside & (distances >= 0.0)]


# ----------------------------------------------------------------------------------------------------------------------
def _on_plane(origin: np.ndarray, direction: np.ndarray, point: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """
    Finds where a ray meets a plane.

    Args:
        origin: Where the ray starts.
        direction: Its direction, which is never along the plane as the plane faces the
            camera.
        point: A point on the plane.
        normal: The way the plane faces.

    Returns:
        The position.

    """
    return origin + direction * (np.dot(point - origin, normal) / np.dot(direction, normal))

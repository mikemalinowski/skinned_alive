"""
Paints weights, or the mask of a layer, with strokes on the surface. What each dab
does to a weight is in the painting library. This is about where, and how strongly.
"""
import functools
import time
import weakref
from typing import Any

import numpy as np
import pygfx as gfx
import pylinalg as la
import signalling
from Qt import QtGui, QtWidgets

import skinned_alive
import skinned_alive.viewport
from skinned_alive import preferences, resources
from skinned_alive.application import canonical_key, split_key
from skinned_alive.lib.types.mesh import fan_triangles, triangulate
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme
from skinned_alive.viewport.picking import seen_triangles

# -- The settings which only the brush has. The painting library has the rest.
RADIUS = "internal.brush.radius"
FALLOFF = "internal.brush.falloff"
SELECTED_ONLY = "internal.brush.selected_only"
REACH_HIDDEN = "internal.brush.reach_hidden"
BACK_FACES = "internal.brush.back_faces"
SHOW_SETTINGS = "tools.brush.show_settings"

RADIUS_RANGE = (0.001, 1_000_000.0)
STRENGTH_RANGE = (0.01, 1.0)

# -- {value: (what the user sees it called, how strong it is by the distance from the
# -- middle, which is 0 there and 1 at the edge)}
FALLOFFS = {
    "constant": ("Constant", np.ones_like),
    "linear": ("Linear", lambda d: 1.0 - d),
    "smooth": ("Smooth", lambda d: 1.0 - (3.0 * d ** 2 - 2.0 * d ** 3)),
    "soft": ("Soft", lambda d: 1.0 - d ** 2),
    "sharp": ("Sharp", lambda d: (1.0 - d) ** 2),
}

# -- What the keys do. The first starts the brush as well, and the next two are held
# -- during a drag.
TOGGLE = "tool.weight_brush.toggle"
ADJUST_RADIUS = "tool.weight_brush.radius"
ADJUST_STRENGTH = "tool.weight_brush.strength"
NEXT_MODE = "tool.weight_brush.next_mode"
PREVIOUS_MODE = "tool.weight_brush.previous_mode"
SMOOTH = "tool.weight_brush.smooth"
INVERT = "tool.weight_brush.invert"

# -- The surfaces which show what is painted, with the usual one first
SURFACES = {
    "weights": (
        "mesh.selected_bone_weights",
        "mesh.selected_bone_weights_constant",
        "mesh.weight_contours",
        "mesh.weight_bands",
        "mesh.any_bone_weight",
    ),
    "mask": ("mesh.layer_mask",),
}

# -- How far apart dabs are, by the radius
SPACING = 0.25

# -- How far to drag to double the radius, and to change the strength by one
PIXELS_TO_DOUBLE = 150.0
PIXELS_PER_STRENGTH = 400.0

# -- The text by the cursor: how opaque it is, the furthest it is from the pointer in
# -- logical pixels, and for how many seconds it says which mode was just chosen
TEXT_OPACITY = 0.5
TEXT_DISTANCE = 60.0
TEXT_GAP = 8.0
MODE_SECONDS = 1.2

RING_COLOUR = "#ffcc00"
LIMITED_COLOUR = "#ff4030"


# ----------------------------------------------------------------------------------------------------------------------
class WeightBrushTool(skinned_alive.Tool):
    """
    A brush for the weights of the selected bone, and for the mask of the active layer.
    """
    identifier = "weight_brush"
    required_libraries = ["skinning", "painting"]
    label = "Weight Brush"
    expose_to_domains = ["painting"]
    order = 10

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=RADIUS,
            label="Brush Radius",
            default_value=2.365,
            ui_type="float",
        ),
        skinned_alive.preferences.Preference(
            preference_id=FALLOFF,
            label="Brush Falloff",
            default_value="smooth",
            ui_type="string",
        ),
        skinned_alive.preferences.Preference(
            preference_id=SELECTED_ONLY,
            label="Brush Selected Only",
            default_value=True,
            ui_type="bool",
        ),
        skinned_alive.preferences.Preference(
            preference_id=REACH_HIDDEN,
            label="Brush Reach Hidden",
            default_value=False,
            ui_type="bool",
        ),
        skinned_alive.preferences.Preference(
            preference_id=BACK_FACES,
            label="Brush Back Faces",
            default_value=False,
            ui_type="bool",
        ),
        skinned_alive.preferences.Preference(
            preference_id=SHOW_SETTINGS,
            label="Show Strength and Value by the Cursor",
            default_value=True,
            ui_type="bool",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args: Any, **kwargs: Any):
        """
        Registers the shortcut.

        Args:
            *args: Passed on to Tool.
            **kwargs: Passed on to Tool.

        """
        super().__init__(*args, **kwargs)

        # -- Emitted when the brush starts and stops, and while a key is changing its
        # -- radius or strength
        self.running_changed = signalling.Signal()
        self.adjusted = signalling.Signal()

        self._session: _BrushSession | None = None

        # -- What a drag has changed a preference to so far, as {preference: value}
        self._adjusting: dict[str, float] = {}

        # -- {viewport: {target: the surface it was last shown with}}
        self._last_surfaces: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

        shortcuts = self.application().shortcuts
        shortcuts.register_shortcut(
            identifier=TOGGLE,
            callable_object=self.toggle,
            default_keys=["b"],
            label="Start or stop the brush",
        )

        # -- The session handles these
        for identifier, key, label, action in (
            (ADJUST_RADIUS, "b", "Radius", "hold and drag"),
            (ADJUST_STRENGTH, "shift+b", "Strength", "hold and drag"),
            (NEXT_MODE, "t", "Next mode", ""),
            (PREVIOUS_MODE, "shift+t", "Previous mode", ""),
        ):
            shortcuts.register_running_key(
                identifier=identifier,
                tool=self.identifier,
                default_keys=[key],
                label=label,
                action=action,
            )

        # -- These are held during a stroke, and so can not be changed
        for identifier, key, label in (
            (SMOOTH, "shift", "Smooth"),
            (INVERT, "ctrl", "Do the opposite"),
        ):
            shortcuts.declare_key(
                identifier=identifier,
                key=key,
                label=label,
                action="drag",
            )

    # -- Running
    # ------------------------------------------------------------------------------------------------------------------
    def start(self, viewport: Any = None) -> None:
        """
        Starts the brush in a viewport. It runs until it is stopped or another
        interaction starts.

        Args:
            viewport: The viewport, or None for the active one.

        """
        viewport = viewport or self.application().active_viewport()
        if viewport is None:
            return

        # -- The mask can not be painted by eye while the weights are shown
        target = skinned_alive.library("painting").settings().target
        if target == "mask":
            self.show_target(target=target)

        session = _BrushSession(tool=self, viewport=viewport)
        viewport.begin_interaction(
            world_objects=session.world_objects(),
            handlers={
                "pointer_down": session.on_pointer_down,
                "pointer_move": session.on_pointer_move,
                "pointer_up": session.on_pointer_up,
                "key_down": session.on_key_down,
                "key_up": session.on_key_up,
            },
            on_end=session.on_end,
            takes_camera=True,
            buttons=[1],
            keeps_bones=True,
        )
        self._session = session
        self.running_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def stop(self) -> None:
        """
        Stops the brush, if it is running.

        """
        if self._session is not None:
            self._session.viewport.end_interaction()

    # ------------------------------------------------------------------------------------------------------------------
    def toggle(self, *args: Any) -> None:
        """
        Starts the brush, or stops it if it is running.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        if self.is_running():
            self.stop()
        else:
            self.start()

    # ------------------------------------------------------------------------------------------------------------------
    def activate(self) -> None:
        """
        Starts the brush, unless it is running.

        """
        if not self.is_running():
            self.start()

    # ------------------------------------------------------------------------------------------------------------------
    def is_running(self) -> bool:
        """
        Says whether the brush is running.

        Returns:
            True if it is.

        """
        return self._session is not None

    # ------------------------------------------------------------------------------------------------------------------
    def session_ended(self) -> None:
        """
        Forgets the session, which calls this once it is over.

        """
        self._session = None
        self.running_changed.emit()

    # -- Settings
    # ------------------------------------------------------------------------------------------------------------------
    def setting(self, preference_id: str) -> Any:
        """
        Gives a setting, as it is so far while a key is changing it.

        Args:
            preference_id: The preference.

        Returns:
            The value.

        """
        if preference_id in self._adjusting:
            return self._adjusting[preference_id]
        return preferences.get_preference(preference_id=preference_id)

    # ------------------------------------------------------------------------------------------------------------------
    def adjust(self, preference_id: str, value: float) -> None:
        """
        Changes a setting for now, without storing it.

        Args:
            preference_id: The preference.
            value: The value.

        """
        self._adjusting[preference_id] = value
        self.adjusted.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def keep_adjustments(self) -> None:
        """
        Stores what adjust changed.

        """
        adjusted, self._adjusting = self._adjusting, {}
        for preference_id, value in adjusted.items():
            preferences.set_preference(
                preference_id=preference_id,
                value=value,
            )

    # ------------------------------------------------------------------------------------------------------------------
    def show_target(self, target: str) -> None:
        """
        Shows what is painted in every viewport. Where there are several surfaces for
        it, each viewport has the one it had last.

        Args:
            target: One of the targets of the painting library.

        """
        for viewport in self.application().viewports():
            shown = viewport.display_settings.get(key="mesh.surface")
            last = self._last_surfaces.setdefault(viewport, {})
            for shown_target, surfaces in SURFACES.items():
                if shown in surfaces:
                    last[shown_target] = shown

            viewport.display_settings.set(
                key="mesh.surface",
                value=last.get(target, SURFACES[target][0]),
            )

    # -- Ui
    # ------------------------------------------------------------------------------------------------------------------
    def ui(self, domain: type[skinned_alive.Domain] | None = None) -> QtWidgets.QWidget:
        """
        Builds the widget for this tool: the brush and its numbers, then a button for
        each mode, then what it is applied to.

        Args:
            domain: The domain it is shown in, or None.

        Returns:
            The widget.

        """
        painting = skinned_alive.library("painting")
        colour = theme.domain_colour([domain.identifier] if domain else self.expose_to_domains)

        brush = library.ColourButton(
            label="Brush",
            colour=colour,
            icon_path=resources.icon("domain_painting"),
            tool_tip="Paint with the left button. Shift smooths and ctrl does the opposite.\n"
                     "The middle button selects the bone to paint",
            is_switch=True,
        )
        brush.follow_shortcut(
            shortcuts=self.application().shortcuts,
            identifier=TOGGLE,
        )
        brush.setProperty("skinned_alive_tooltip", "weight_brush")
        brush.setProperty(
            "skinned_alive_shortcuts",
            [
                TOGGLE,
                SMOOTH,
                INVERT,
            ],
        )
        brush.clicked.connect(self.toggle)
        brush.follow(is_active=self.is_running, changed=self.running_changed)

        target = library.choice_setting(
            preference_id=painting.TARGET,
            label="Paint",
            choices=painting.TARGETS,
            colour=colour,
            icon_paths={
                "weights": resources.icon("skin"),
                "mask": resources.icon("mask"),
            },
            tool_tip="Also shows it in the viewport",
            help_page="weight_brush_target",
        )
        target.active_choice_changed.connect(self.show_target)

        mode_icons = {
            "replace": resources.icon("paint_replace"),
            "add": resources.icon("paint_add"),
            "remove": resources.icon("paint_remove"),
            "scale": resources.icon("paint_scale"),
            "smooth": resources.icon("smooth"),
        }
        modes = [
            self._mode_button(mode=mode, label=label, icon_path=mode_icons[mode], colour=colour)
            for mode, label in painting.MODES.items()
        ]
        falloff = library.choice_setting(
            preference_id=FALLOFF,
            label="Falloff",
            choices={
                value: label
                for value, (label, _) in FALLOFFS.items()
            },
            colour=colour,
            icon_paths={
                value: resources.icon(f"falloff_{value}")
                for value in FALLOFFS
            },
            tool_tip="How the strength fades towards the edge",
            help_page="weight_brush_falloff",
        )

        number = functools.partial(library.number_setting, colour=colour)
        radius = number(
            preference_id=RADIUS,
            label="Radius",
            min_value=RADIUS_RANGE[0],
            max_value=RADIUS_RANGE[1],
            icon_path=resources.icon("brush_radius"),
            logarithmic=True,
            help_page="weight_brush_radius",
        )
        strength = number(
            preference_id=painting.STRENGTH,
            label="Strength",
            min_value=STRENGTH_RANGE[0],
            max_value=STRENGTH_RANGE[1],
            icon_path=resources.icon("paint_strength"),
            help_page="weight_brush_strength",
        )
        for button, preference_id, identifier in (
            (radius, RADIUS, ADJUST_RADIUS),
            (strength, painting.STRENGTH, ADJUST_STRENGTH),
        ):
            button.setProperty("skinned_alive_shortcuts", [identifier])
            self._follow_keys(
                button=button,
                texts={identifier: "Or hold {key} and drag in the viewport"},
            )
            button.follow(
                changed=self.adjusted,
                get_value=functools.partial(self.setting, preference_id=preference_id),
            )

        value = number(
            preference_id=painting.VALUE,
            label="Value",
            min_value=0.0,
            max_value=1.0,
            tool_tip="What to replace with, add or remove",
            help_page="weight_brush_value",
        )
        factor = number(
            preference_id=painting.FACTOR,
            label="Factor",
            min_value=0.0,
            max_value=1.0,
            tool_tip="What to multiply by",
            help_page="weight_brush_value",
        )

        switch = functools.partial(library.switch_setting, colour=colour, help_page="weight_brush_reach")
        selected_only = switch(
            preference_id=SELECTED_ONLY,
            label="Selected Only",
            icon_path=resources.icon("vertices"),
            tool_tip="Only paint the selected vertices, when there are any",
        )
        reach_hidden = switch(
            preference_id=REACH_HIDDEN,
            label="Reach Hidden",
            icon_path=resources.icon("reach_hidden"),
            tool_tip="Also paint what is behind another surface",
        )
        back_faces = switch(
            preference_id=BACK_FACES,
            label="Back Faces",
            icon_path=resources.icon("back_faces"),
            tool_tip="Also paint what faces away. Only with Reach Hidden on",
        )

        widget = QtWidgets.QWidget()
        widget.setProperty("skinned_alive_tooltip", "weight_brush")
        layout = QtWidgets.QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        for container_label, buttons in (
            ("Brush", (brush, radius, strength, value)),
            ("Modes", modes),
            ("Applying", (target, factor, falloff, selected_only, reach_hidden, back_faces)),
        ):
            container = library.tool_container(label=container_label, colour=colour)
            for button in buttons:
                container.add_widget(button, label=button.accessibleName())
            layout.addWidget(container)

        def on_settings_changed(*args: Any) -> None:
            """
            Shows the buttons which the other settings leave a use for.

            Args:
                *args: Whatever the signal passes, which is not used.

            """
            mode_in_use = painting.settings().mode
            value.setVisible(mode_in_use in painting.VALUE_MODES)
            factor.setVisible(mode_in_use in painting.FACTOR_MODES)
            back_faces.setEnabled(bool(self.setting(preference_id=REACH_HIDDEN)))

        on_settings_changed()
        changed = preferences.Preferences.changed
        changed.connect(on_settings_changed)
        widget.destroyed.connect(lambda *args: changed.disconnect(on_settings_changed))
        return widget

    # ------------------------------------------------------------------------------------------------------------------
    def _follow_keys(self, button: Any, texts: dict[str, str]) -> None:
        """
        Keeps the keys which a tool tip names those in use, until the button is
        destroyed.

        Args:
            button: The button, which has set_tool_tip.
            texts: {shortcut: a line about it, with {key} where its key goes}. The line
                is left out while it has none.

        """
        shortcuts = self.application().shortcuts

        def on_changed() -> None:
            """
            Writes the tool tip.

            """
            keys = {
                identifier: shortcuts.key(identifier=identifier)
                for identifier in texts
            }
            button.set_tool_tip(
                "\n".join(
                    text.format(key=keys[identifier].title())
                    for identifier, text in texts.items()
                    if keys[identifier]
                ),
            )

        on_changed()
        changed = shortcuts.changed
        changed.connect(on_changed)
        button.destroyed.connect(lambda *args: changed.disconnect(on_changed))

    # ------------------------------------------------------------------------------------------------------------------
    def _mode_button(self, mode: str, label: str, icon_path: str, colour: QtGui.QColor) -> library.ColourButton:
        """
        Makes the button which chooses a mode. It is down while that is the one in use.

        Args:
            mode: One of the modes of the painting library.
            label: What it is called.
            icon_path: The file path of the icon.
            colour: The colour of the icon.

        Returns:
            The button.

        """
        painting = skinned_alive.library("painting")
        button = library.ColourButton(
            label=label,
            colour=colour,
            icon_path=icon_path,
        )
        self._follow_keys(
            button=button,
            texts={
                NEXT_MODE: "{key} goes to the next mode",
                PREVIOUS_MODE: "{key} goes to the one before",
            },
        )
        button.setProperty("skinned_alive_tooltip", "weight_brush_modes")
        button.setProperty(
            "skinned_alive_shortcuts",
            [
                NEXT_MODE,
                PREVIOUS_MODE,
            ],
        )
        button.clicked.connect(
            lambda *args: preferences.set_preference(preference_id=painting.MODE, value=mode),
        )
        button.follow(
            is_active=lambda: painting.settings().mode == mode,
            changed=preferences.Preferences.changed,
        )
        return button


# ----------------------------------------------------------------------------------------------------------------------
class _Surface:
    """
    A mesh as it is drawn, for finding what the brush is over and what it reaches. The
    numbers are only worked out again once the mesh has been drawn differently.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, drawable: Any):
        """
        Starts following the mesh.

        Args:
            drawable: The drawable which draws the mesh.

        """
        self.drawable = drawable
        self._is_stale = True
        self._faces = None
        self._on_updated = lambda *args: setattr(self, "_is_stale", True)
        drawable.updated.connect(self._on_updated)

        # -- Where the vertices are in the world, shape (V, 3), and the vertices of
        # -- each triangle, shape (T, 3)
        self.positions = np.zeros((0, 3))
        self.triangles = np.zeros((0, 3), dtype=np.int64)
        self._corners = self.triangles
        self._fan = None
        self._matrix = np.identity(4)
        self._data = None

        # -- Which triangles and vertices are visible, or None when all of them are
        self._triangle_visibility: np.ndarray | None = None
        self.vertex_visibility: np.ndarray | None = None

    # ------------------------------------------------------------------------------------------------------------------
    def close(self) -> None:
        """
        Stops following the mesh.

        """
        self.drawable.updated.disconnect(self._on_updated)

    # ------------------------------------------------------------------------------------------------------------------
    def refresh(self) -> None:
        """
        Reads the mesh if it has been drawn differently.

        """
        self._data = data = self.drawable.mesh_data()
        if not self._is_stale or data is None:
            return
        self._is_stale = False

        # -- The arrays share the memory of the faces for as long as they are the same.
        # -- Moving the points can still change how a face is cut into triangles.
        faces = data.face_vertex_indices
        is_same = self._faces is not None and len(faces) == len(self._faces) and np.shares_memory(faces, self._faces)
        if not is_same:
            self._fan = fan_triangles(mesh_data=data)
        corners = triangulate(mesh_data=data, fan=self._fan)
        if not is_same or not np.array_equal(corners, self._corners):
            self._corners = corners.astype(np.int64)
            self.triangles = np.asarray(faces, dtype=np.int64)[self._corners]
            self._faces = faces

        # -- A face has two triangles fewer than it has corners
        self.vertex_visibility = self.drawable.vertex_visibility()
        face_visibility = self.drawable.face_visibility()
        self._triangle_visibility = None if face_visibility is None else np.repeat(
            face_visibility,
            data.face_vertex_counts - 2,
        )

        self._matrix = np.asarray(self.drawable.world_matrix(), dtype=np.float64)
        self.positions = data.positions @ self._matrix[:3, :3].T + self._matrix[:3, 3]

    # ------------------------------------------------------------------------------------------------------------------
    def hit(self, origin: np.ndarray, direction: np.ndarray, only_ahead: bool) -> tuple[float, np.ndarray] | None:
        """
        Finds the first visible triangle a ray goes through, from either side.

        Args:
            origin: Where the ray starts.
            direction: The way it goes.
            only_ahead: False to count what is behind the origin as well.

        Returns:
            How far along the ray it is and its normal towards the origin, or None.

        """
        # -- Looking along the ray, a triangle it goes through has corners both left
        # -- and right of it, and both above and below. That leaves very few.
        triangles = self.triangles
        if self._triangle_visibility is not None:
            triangles = triangles[self._triangle_visibility]
        sideways = np.cross(direction, np.identity(3)[np.argmin(np.abs(direction))])
        for axis in (sideways, np.cross(direction, sideways)):
            is_beyond = ((self.positions - origin) @ axis > 0.0)[triangles]
            triangles = triangles[is_beyond.any(axis=1) & ~is_beyond.all(axis=1)]
        if not len(triangles):
            return None

        origins, first_edges, second_edges = self._edges(triangles=triangles)
        across = np.cross(direction, second_edges)
        determinants = np.einsum("ij,ij->i", first_edges, across)
        with np.errstate(divide="ignore", invalid="ignore"):
            inverse = 1.0 / determinants
            offsets = origin - origins
            first = np.einsum("ij,ij->i", offsets, across) * inverse
            crossed = np.cross(offsets, first_edges)
            second = crossed @ direction * inverse
            distances = np.einsum("ij,ij->i", second_edges, crossed) * inverse
            is_hit = (first >= 0.0) & (second >= 0.0) & (first + second <= 1.0) & np.isfinite(distances)
        if only_ahead:
            is_hit &= distances > 0.0
        if not is_hit.any():
            return None

        hits = np.flatnonzero(is_hit)
        nearest = hits[np.argmin(distances[hits])]
        normal = np.cross(first_edges[nearest], second_edges[nearest])
        normal /= np.linalg.norm(normal)
        return float(distances[nearest]), -normal if normal @ direction > 0.0 else normal

    # ------------------------------------------------------------------------------------------------------------------
    def facing(self, vertices: np.ndarray, eye: np.ndarray | None, direction: np.ndarray) -> np.ndarray:
        """
        Finds the vertices on any visible triangle which faces the camera. The normal of the
        vertex itself is not used, as on a thin fin it can lean away while the
        triangle still shows.

        Args:
            vertices: The vertex ids to look at.
            eye: Where the camera is, or None when it is orthographic.
            direction: The way the camera looks.

        Returns:
            Whether each of them is on one.

        """
        result = np.zeros(len(self.positions), dtype=bool)
        result[vertices] = True
        is_near = result[self.triangles].any(axis=1)
        if self._triangle_visibility is not None:
            is_near &= self._triangle_visibility
        near = np.flatnonzero(is_near)
        triangles = self.triangles[near]
        origins, first_edges, second_edges = self._edges(triangles=triangles)
        normals = np.cross(first_edges, second_edges)

        # -- Files wind either way, so go by the normals which the mesh is shaded with
        corner_normals = np.nansum(self._data.corner_normals[self._corners[near]], axis=1)
        to_local = np.linalg.inv(self._matrix[:3, :3])
        shaded = corner_normals @ to_local
        flipped = np.einsum("ij,ij->i", normals, shaded) < 0.0
        normals[flipped] *= -1.0

        towards = -direction if eye is None else eye - origins
        is_facing = (normals * towards).sum(axis=1) > 0.0
        result[:] = False
        result[triangles[is_facing]] = True
        return result[vertices]

    # ------------------------------------------------------------------------------------------------------------------
    def _edges(self, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Gives the first corner of some triangles, and the edges from it to the others.

        Args:
            triangles: The vertices of each, shape (T, 3).

        Returns:
            Three arrays of shape (T, 3).

        """
        first, second, third = (
            self.positions[triangles[:, corner]]
            for corner in range(3)
        )
        return first, second - first, third - first


# ----------------------------------------------------------------------------------------------------------------------
class _Cursor:
    """
    The circle on the surface, with the number beside it while a key changes one.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self):
        """
        Builds it, hidden. It is drawn over everything, so none of it is ever inside
        the mesh.

        """
        angles = np.linspace(0.0, 2.0 * np.pi, 65)
        circle = np.column_stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)]).astype(np.float32)
        self._material = gfx.LineMaterial(thickness=2, color=RING_COLOUR, depth_test=False)

        # -- From corner to corner, for when nothing can be painted
        reach = np.sqrt(0.5)
        cross = np.array(
            [
                [-reach, -reach, 0.0],
                [reach, reach, 0.0],
                [-reach, reach, 0.0],
                [reach, -reach, 0.0],
            ],
            dtype=np.float32,
        )
        self._cross = gfx.Line(
            gfx.Geometry(positions=cross),
            gfx.LineSegmentMaterial(thickness=2, color=RING_COLOUR, depth_test=False),
        )
        self.ring = gfx.Group()
        self.ring.add(gfx.Line(gfx.Geometry(positions=circle), self._material), self._cross)
        self.number = gfx.Text(
            text="",
            font_size=14,
            screen_space=True,
            anchor="middle-left",
            material=gfx.TextMaterial(color="#ffffff", outline_color="#000000", outline_thickness=0.2),
        )
        self.number.material.depth_test = False
        self.hide()

    # ------------------------------------------------------------------------------------------------------------------
    def hide(self) -> None:
        """
        Hides it.

        """
        self.ring.visible = False
        self.number.visible = False

    # ------------------------------------------------------------------------------------------------------------------
    def show(self, point: np.ndarray, normal: np.ndarray, radius: float, is_limited: bool, is_refused: bool) -> None:
        """
        Puts it on the surface.

        Args:
            point: The middle.
            normal: The way it faces.
            radius: How big it is.
            is_limited: Whether the last dab was held back.
            is_refused: Whether nothing can be painted.

        """
        self.ring.local.position = point
        self.ring.local.rotation = la.quat_from_vecs((0.0, 0.0, 1.0), normal)
        self.ring.local.scale = (radius,) * 3
        self.ring.visible = True
        self._cross.visible = is_refused
        self._material.color = LIMITED_COLOUR if is_limited else RING_COLOUR

    # ------------------------------------------------------------------------------------------------------------------
    def show_number(self, text: str, position: np.ndarray) -> None:
        """
        Writes a number.

        Args:
            text: What to write.
            position: Where it starts in the world.

        """
        self.number.set_text(f"  {text}")
        self.number.local.position = position
        self.number.visible = True


# ----------------------------------------------------------------------------------------------------------------------
class _SettingsText:
    """
    The faint text by the cursor, with the strength and the value. For a moment after
    the mode is changed with a key, it says which one is in use as well.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, viewport: Any):
        """
        Builds the text, hidden.

        Args:
            viewport: The viewport it is in.

        """
        self._viewport = viewport

        # -- What it says, and until when it says the mode
        self._written = ""
        self._mode_until = 0.0

        self.text = gfx.Text(
            text="",
            font_size=12,
            screen_space=True,
            anchor="top-left",
            material=gfx.TextMaterial(color="#ffffff", outline_color="#000000", outline_thickness=0.2),
        )
        self.text.material.depth_test = False
        self.text.visible = False

    # ------------------------------------------------------------------------------------------------------------------
    def viewport(self) -> Any:
        """
        Gives the viewport it is in, which call_later asks for.

        Returns:
            The viewport.

        """
        return self._viewport

    # ------------------------------------------------------------------------------------------------------------------
    def announce_mode(self) -> None:
        """
        Says the mode for a while, from the next time it is shown.

        """
        self._mode_until = time.perf_counter() + MODE_SECONDS
        self._viewport.call_later(seconds=MODE_SECONDS, function=self._on_announced)

    # ------------------------------------------------------------------------------------------------------------------
    def show(self, point: np.ndarray, radius: float, settings: Any, strength: float) -> None:
        """
        Puts it below and to the right of the circle, or nearer when that is large.

        Args:
            point: The middle of the circle.
            radius: The radius of the circle.
            settings: The PaintSettings in use.
            strength: The strength, as it is so far while a key is changing it.

        """
        painting = skinned_alive.library("painting")
        is_announcing = time.perf_counter() < self._mode_until
        lines = [painting.MODES[settings.mode]] if is_announcing else []
        if preferences.get_preference(preference_id=SHOW_SETTINGS):
            lines.append(f"Strength {strength:.2f}")
            if settings.mode in painting.VALUE_MODES:
                lines.append(f"Value {settings.value:.2f}")
            if settings.mode in painting.FACTOR_MODES:
                lines.append(f"Factor {settings.factor:.2f}")

        self.text.visible = bool(lines)
        if not lines:
            return

        written = "\n".join(lines)
        if written != self._written:
            self._written = written
            self.text.set_text(written)
        self.text.material.opacity = 1.0 if is_announcing else TEXT_OPACITY

        # -- The corner of the text is on the diagonal, just past the circle
        pixel = self._viewport.world_units_per_pixel(position=point)
        across = min(radius * np.sqrt(0.5), TEXT_DISTANCE * pixel) + TEXT_GAP * pixel
        camera = self._viewport.camera.world
        right = np.asarray(camera.right, dtype=np.float64)
        up = np.asarray(camera.up, dtype=np.float64)
        self.text.local.position = point + (right - up) * across

    # ------------------------------------------------------------------------------------------------------------------
    def hide(self) -> None:
        """
        Hides it.

        """
        self.text.visible = False

    # ------------------------------------------------------------------------------------------------------------------
    def _on_announced(self) -> None:
        """
        Stops saying the mode. If it was changed again since, that has its own while.

        """
        if time.perf_counter() < self._mode_until - 0.05 or not self.text.visible:
            return

        # -- The mode is the first line, and all there is when the rest is turned off
        self._mode_until = 0.0
        self._written = self._written.partition("\n")[2]
        self.text.visible = bool(self._written)
        self.text.set_text(self._written)
        self.text.material.opacity = TEXT_OPACITY
        self._viewport.request_draw()


# ----------------------------------------------------------------------------------------------------------------------
class _BrushSession:
    """
    The brush while it runs in a viewport.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, tool: WeightBrushTool, viewport: Any):
        """
        Builds the cursor. Nothing is painted until the button goes down.

        Args:
            tool: The tool.
            viewport: The viewport.

        """
        self.tool = tool
        self.viewport = viewport
        self.cursor = _Cursor()
        self.settings_text = _SettingsText(viewport=viewport)
        self._painting = skinned_alive.library("painting")
        preferences.Preferences.changed.connect(self._on_settings_changed)

        # -- Whether anything can be painted depends on the selected bone
        self._selection = tool.application().selection()
        self._selection.changed.connect(self._on_settings_changed)

        # -- {mesh item: its _Surface}, and what averages the neighbours of its
        # -- vertices, along with the faces that is for
        self._surfaces: dict[Any, _Surface] = {}
        self._averages: dict[Any, tuple] = {}

        # -- What the pointer was last over, as (point, normal)
        self._hit: tuple | None = None

        # -- Whether the last dab was held back
        self._is_limited = False

        # -- During a stroke, the paint on each skin so far. Until then None.
        self._strokes: dict[Any, Any] | None = None
        self._skins: list[tuple] = []
        self._settings = None
        self._bone = None
        self._selected: dict | None = None
        self._last_point: np.ndarray | None = None

        # -- The key which is held to change something, if any, and whether it has yet.
        # -- Then the drag which does: (preference, value at the press, x at the press).
        self._held_key: str | None = None
        self._key_used = False
        self._adjustment: tuple | None = None

    # ------------------------------------------------------------------------------------------------------------------
    def world_objects(self) -> list:
        """
        Gives what the brush draws.

        Returns:
            The pygfx objects.

        """
        return [
            self.cursor.ring,
            self.cursor.number,
            self.settings_text.text,
        ]

    # -- Events
    # ------------------------------------------------------------------------------------------------------------------
    def on_pointer_down(self, event: Any) -> None:
        """
        Starts a stroke, or a drag of the radius or strength while the key is held.

        Args:
            event: The pygfx pointer event.

        """
        held = {
            modifier.lower()
            for modifier in event.modifiers
        }
        if "alt" in held or self._strokes is not None or self._adjustment is not None:
            return

        if event.button != 1:
            return

        self._hit = self._find_hit(event=event)
        if self._held_key is not None:
            preference_id = self._adjusted_preference(held=held)
            self._adjustment = (preference_id, float(self.tool.setting(preference_id=preference_id)), event.x)
            self._key_used = True
            self._show_adjustment()
            return

        if self._hit is not None:
            self._start_stroke(held=held)
        self._place_cursor()

    # ------------------------------------------------------------------------------------------------------------------
    def on_pointer_move(self, event: Any) -> None:
        """
        Moves the cursor, and goes on with whatever the press started.

        Args:
            event: The pygfx pointer event.

        """
        if self._adjustment is not None:
            self._adjust(x=event.x)
            return

        self._hit = self._find_hit(event=event)
        if self._strokes is not None:
            if self._hit is None:
                # -- No line is painted across a gap between surfaces
                self._last_point = None
            else:
                self._paint_to(point=self._hit[0])
        self._place_cursor()

    # ------------------------------------------------------------------------------------------------------------------
    def on_pointer_up(self, event: Any) -> None:
        """
        Ends what the press started.

        Args:
            event: The pygfx pointer event.

        """
        if event.button != 1:
            return

        if self._adjustment is not None:
            self._end_adjustment()
        elif self._strokes is not None:
            self._commit()

    # ------------------------------------------------------------------------------------------------------------------
    def on_key_down(self, key: str) -> bool:
        """
        Uses the keys of the brush. Every key is used during a stroke, as nothing
        may change the skin under it.

        Args:
            key: The key in canonical form.

        Returns:
            True if the key was used.

        """
        if key == "escape":
            if self._strokes is not None:
                self._cancel()
            else:
                self.viewport.end_interaction()
            return True
        if self._strokes is not None:
            return True

        shortcuts = self.tool.application().shortcuts
        if key in shortcuts.keys(identifier=ADJUST_RADIUS) + shortcuts.keys(identifier=ADJUST_STRENGTH):
            self._held_key = key
            self._key_used = False
            return True
        for identifier, step in ((NEXT_MODE, 1), (PREVIOUS_MODE, -1)):
            if shortcuts.matches(identifier=identifier, key=key):
                self._step_mode(step=step)
                return True
        return False

    # ------------------------------------------------------------------------------------------------------------------
    def on_key_up(self, key: str) -> None:
        """
        Stops the brush once the key which starts it is let go of, unless it was held
        to change something. The release of the press which started the brush does
        nothing. A key which only starts and stops it never gets here.

        Args:
            key: The key in the form it was pressed in.

        """
        if key != self._held_key:
            return

        self._held_key = None
        if self._adjustment is not None:
            self._end_adjustment()
        if not self._key_used and self.tool.application().shortcuts.matches(identifier=TOGGLE, key=key):
            self.viewport.end_interaction()

    # ------------------------------------------------------------------------------------------------------------------
    def on_end(self) -> None:
        """
        Ends the session. A stroke under way is cancelled rather than half kept.

        """
        if self._strokes is not None:
            self._cancel()
        if self._adjustment is not None:
            self._end_adjustment()
        for surface in self._surfaces.values():
            surface.close()
        self._surfaces = {}
        preferences.Preferences.changed.disconnect(self._on_settings_changed)
        self._selection.changed.disconnect(self._on_settings_changed)
        self.tool.session_ended()

    # -- The radius and the strength
    # ------------------------------------------------------------------------------------------------------------------
    def _adjusted_preference(self, held: set[str]) -> str:
        """
        Finds what a drag changes. Shift and the like can be pressed or let go of once
        the key is held, so it goes by what is held as the drag starts.

        Args:
            held: The modifiers, in lower case.

        Returns:
            The preference.

        """
        shortcuts = self.tool.application().shortcuts
        _, name = split_key(key=self._held_key)
        now = canonical_key(
            key=name,
            modifiers=held,
        )
        for key in (now, self._held_key):
            if shortcuts.matches(identifier=ADJUST_STRENGTH, key=key):
                return self._painting.STRENGTH
            if shortcuts.matches(identifier=ADJUST_RADIUS, key=key):
                return RADIUS

        # -- Its keys were changed while it was held
        return RADIUS

    # ------------------------------------------------------------------------------------------------------------------
    def _adjust(self, x: float) -> None:
        """
        Follows a drag which changes the radius or the strength.

        Args:
            x: Where the pointer is.

        """
        preference_id, value, press_x = self._adjustment
        if preference_id == RADIUS:
            value *= 2.0 ** ((x - press_x) / PIXELS_TO_DOUBLE)
            lowest, highest = RADIUS_RANGE
        else:
            value += (x - press_x) / PIXELS_PER_STRENGTH
            lowest, highest = STRENGTH_RANGE
        self.tool.adjust(
            preference_id=preference_id,
            value=min(max(value, lowest), highest),
        )
        self._show_adjustment()

    # ------------------------------------------------------------------------------------------------------------------
    def _end_adjustment(self) -> None:
        """
        Keeps the radius or the strength.

        """
        self._adjustment = None
        self.tool.keep_adjustments()
        self.cursor.number.visible = False
        self.viewport.request_draw()

    # ------------------------------------------------------------------------------------------------------------------
    def _show_adjustment(self) -> None:
        """
        Shows the circle where the drag began, with the number to the right of it.

        """
        self._place_cursor()
        if self._hit is None:
            return

        value = self.tool.setting(preference_id=self._adjustment[0])
        right = np.asarray(self.viewport.camera.world.right, dtype=np.float64)
        self.cursor.show_number(
            text=f"{value:.3g}",
            position=self._hit[0] + right * self.tool.setting(preference_id=RADIUS),
        )

    # -- The stroke
    # ------------------------------------------------------------------------------------------------------------------
    def _start_stroke(self, held: set[str]) -> None:
        """
        Starts a stroke with a dab under the pointer, or says why it can not.

        Args:
            held: The modifiers, which count until the stroke ends.

        """
        settings = self._painting.settings()
        if "shift" in held:
            settings = self._painting.smoothing(settings=settings)
        elif "ctrl" in held or "control" in held:
            settings = self._painting.inverted(settings=settings)

        reason = self._refusal(settings=settings)
        if reason:
            self.tool.send_message(text=reason, kind=skinned_alive.MessageKind.REFUSAL)
            return

        self._settings = settings
        self._strokes = {}
        self._is_limited = False
        selection = self.tool.application().selection()
        self._selected = selection.get("vertices") if self.tool.setting(preference_id=SELECTED_ONLY) else None
        self._bone = skinned_alive.library("skinning").last_selected_bone(selection=selection)
        self._skins = [
            (mesh, skin)
            for mesh, skins in self._visible_skins()
            for skin in skins
            if self._painting.can_paint(skin=skin, settings=settings)
        ]
        self._last_point = None
        self._paint_to(point=self._hit[0])

    # ------------------------------------------------------------------------------------------------------------------
    def _paint_to(self, point: np.ndarray) -> None:
        """
        Dabs at even distances from the last dab towards the pointer.

        Args:
            point: The point on the surface under the pointer.

        """
        radius = float(self.tool.setting(preference_id=RADIUS))
        if self._last_point is None:
            points = point[np.newaxis]
        else:
            line = point - self._last_point
            length = float(np.linalg.norm(line))
            count = int(length / (SPACING * radius) + 1e-9)
            if not count:
                return
            steps = np.arange(1, count + 1) * (SPACING * radius / length)
            points = self._last_point + steps[:, np.newaxis] * line
        self._last_point = points[-1]

        self._is_limited = False
        for mesh, skin in self._skins:
            surface = self._surfaces.get(mesh)
            if surface is not None:
                self._dab(mesh=mesh, skin=skin, surface=surface, points=points, radius=radius)

    # ------------------------------------------------------------------------------------------------------------------
    def _dab(self, mesh: Any, skin: Any, surface: _Surface, points: np.ndarray, radius: float) -> None:
        """
        Paints one skin with every dab of a move.

        Args:
            mesh: The mesh item.
            skin: The skin trait.
            surface: The mesh as it is drawn.
            points: The middle of each dab.
            radius: The radius of the brush.

        """
        # -- Everything any of the dabs reaches, which is most quickly found from the
        # -- box round them
        positions = surface.positions
        near = np.flatnonzero(
            ((positions >= points.min(axis=0) - radius) & (positions <= points.max(axis=0) + radius)).all(axis=1),
        )
        near = self._paintable(mesh=mesh, surface=surface, vertices=near)
        if not len(near):
            return

        _, falloff = FALLOFFS[self.tool.setting(preference_id=FALLOFF)]
        for index, point in enumerate(points):
            distances = np.linalg.norm(positions[near] - point, axis=1) / radius
            reached = distances <= 1.0
            if not reached.any():
                continue

            if skin not in self._strokes:
                self._strokes[skin] = self._painting.stroke(
                    skin=skin,
                    bone=self._bone,
                    target=self._settings.target,
                    averages=self._neighbour_averages(mesh=mesh, surface=surface),
                )
            held_back = self._strokes[skin].dab(
                vertices=near[reached],
                falloff=falloff(distances[reached]),
                settings=self._settings,
            )
            if index == len(points) - 1 and len(held_back):
                self._is_limited = True

    # ------------------------------------------------------------------------------------------------------------------
    def _paintable(self, mesh: Any, surface: _Surface, vertices: np.ndarray) -> np.ndarray:
        """
        Leaves out the vertices which are hidden, or which the settings do not let
        the brush paint.

        Args:
            mesh: The mesh item.
            surface: The mesh as it is drawn.
            vertices: The vertex ids near the brush.

        Returns:
            Those which can be painted.

        """
        if self._selected:
            vertices = vertices[np.isin(vertices, self._selected.get(mesh, []))]

        # -- Never what is hidden, however far the brush reaches
        if surface.vertex_visibility is not None:
            vertices = vertices[surface.vertex_visibility[vertices]]
        if not len(vertices):
            return vertices

        if not self.tool.setting(preference_id=REACH_HIDDEN):
            return vertices[self._seen(surface=surface, vertices=vertices)]

        if not self.tool.setting(preference_id=BACK_FACES):
            navigation = self.viewport.navigation
            eye = None
            if not navigation.is_orthographic():
                eye = np.asarray(self.viewport.camera.world.position, dtype=np.float64)
            return vertices[surface.facing(vertices=vertices, eye=eye, direction=navigation.forward())]
        return vertices

    # ------------------------------------------------------------------------------------------------------------------
    def _seen(self, surface: _Surface, vertices: np.ndarray) -> np.ndarray:
        """
        Says which vertices can be seen, which is when one of their own triangles is
        in front at their pixel or one beside it.

        Args:
            surface: The mesh as it is drawn.
            vertices: The vertex ids.

        Returns:
            Whether each can be seen.

        """
        homogeneous = np.column_stack([surface.positions[vertices], np.ones(len(vertices))])
        clip = homogeneous @ np.asarray(self.viewport.camera.camera_matrix).T
        in_front = clip[:, 3] > 1e-9
        device = clip[:, :2] / np.where(in_front, clip[:, 3], 1.0)[:, np.newaxis]
        size = np.asarray(self.viewport.renderer.logical_size, dtype=np.float64)
        screen = (device * (1.0, -1.0) + 1.0) * 0.5 * size

        result = np.zeros(len(vertices), dtype=bool)
        inside = in_front & ((screen >= -1.0) & (screen <= size + 1.0)).all(axis=1)
        if not inside.any():
            return result

        image = seen_triangles(
            viewport=self.viewport,
            low=screen[inside].min(axis=0),
            high=screen[inside].max(axis=0),
        )
        object_id = surface.drawable.mesh.world_object.id
        for across in (-1, 0, 1):
            for down in (-1, 0, 1):
                objects, triangles = image.at(screen_positions=screen, offset=(across, down))
                is_own = inside & (objects == object_id) & (triangles < len(surface.triangles))
                corners = surface.triangles[np.where(is_own, triangles, 0)]
                result |= is_own & (corners == vertices[:, np.newaxis]).any(axis=1)
        return result

    # ------------------------------------------------------------------------------------------------------------------
    def _commit(self) -> None:
        """
        Records the stroke as one undo step.

        """
        strokes, settings = self._strokes, self._settings
        self._forget_stroke()
        count, held_back = 0, 0
        with skinned_alive.undo_chunk("Paint mask" if settings.target == "mask" else "Paint weights"):
            for stroke in strokes.values():
                changed, held = stroke.commit()
                count += changed
                held_back += held

        # -- The user can see it, so this is only for the log
        if count:
            self.tool.send_message(
                **self._painting.stroke_message(
                    text=f"Painted {count:,} {'vertex' if count == 1 else 'vertices'}",
                    held_back=held_back,
                    settings=settings,
                ),
                in_view=False,
            )

    # ------------------------------------------------------------------------------------------------------------------
    def _cancel(self) -> None:
        """
        Puts back what the stroke changed, recording nothing.

        """
        strokes = self._strokes
        self._forget_stroke()
        for stroke in strokes.values():
            stroke.cancel()

    # ------------------------------------------------------------------------------------------------------------------
    def _forget_stroke(self) -> None:
        """
        Gets ready for the next stroke.

        """
        self._strokes = None
        self._skins = []
        self._selected = None
        self._last_point = None

    # -- What is where
    # ------------------------------------------------------------------------------------------------------------------
    def _visible_skins(self) -> list[tuple]:
        """
        Gives what can be painted.

        Returns:
            A list of (mesh item, its skin traits).

        """
        return skinned_alive.library("skinning").visible_skins(scene=self.tool.application().scene())

    # ------------------------------------------------------------------------------------------------------------------
    def _refusal(self, settings: Any) -> str:
        """
        Says why nothing can be painted.

        Args:
            settings: What the paint would do.

        Returns:
            The reason, or an empty string.

        """
        return self._painting.refusal(
            skins=[
                skin
                for _, skins in self._visible_skins()
                for skin in skins
            ],
            bone=skinned_alive.library("skinning").last_selected_bone(
                selection=self.tool.application().selection(),
            ),
            settings=settings,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _neighbour_averages(self, mesh: Any, surface: _Surface) -> Any:
        """
        Gives what averages the neighbours of the vertices of a mesh, which is kept
        until its faces change.

        Args:
            mesh: The mesh item.
            surface: The mesh as it is drawn.

        Returns:
            What the painting library gives.

        """
        triangles, averages = self._averages.get(mesh, (None, None))
        if triangles is not surface.triangles:
            averages = self._painting.neighbour_averages(mesh=mesh)
            self._averages[mesh] = (surface.triangles, averages)
        return averages

    # ------------------------------------------------------------------------------------------------------------------
    def _refresh_surfaces(self) -> None:
        """
        Reads every mesh which is drawn, as it is now.

        """
        drawables = {
            mesh: drawable
            for mesh in self.tool.application().scene().items_with_traits(["mesh"])
            if (drawable := self.viewport.drawable(item=mesh, identifier="mesh")) is not None
        }
        for mesh, surface in list(self._surfaces.items()):
            if drawables.get(mesh) is not surface.drawable:
                self._surfaces.pop(mesh).close()

        for mesh, drawable in drawables.items():
            if mesh not in self._surfaces:
                self._surfaces[mesh] = _Surface(drawable=drawable)
            self._surfaces[mesh].refresh()

    # ------------------------------------------------------------------------------------------------------------------
    def _find_hit(self, event: Any) -> tuple | None:
        """
        Finds the surface under the pointer.

        Args:
            event: The pygfx pointer event.

        Returns:
            The point on it and its normal, or None.

        """
        self._refresh_surfaces()
        width, height = self.viewport.renderer.logical_size
        clip = np.linalg.inv(self.viewport.camera.camera_matrix) @ np.array(
            [
                event.x / width * 2.0 - 1.0,
                1.0 - event.y / height * 2.0,
                0.5,
                1.0,
            ],
        )
        point = clip[:3] / clip[3]
        is_orthographic = self.viewport.navigation.is_orthographic()
        if is_orthographic:
            origin, direction = point, self.viewport.navigation.forward()
        else:
            origin = np.asarray(self.viewport.camera.world.position, dtype=np.float64)
            direction = (point - origin) / np.linalg.norm(point - origin)

        hits = [
            hit
            for surface in self._surfaces.values()
            if (hit := surface.hit(origin=origin, direction=direction, only_ahead=not is_orthographic)) is not None
        ]
        if not hits:
            return None
        distance, normal = min(hits, key=lambda hit: hit[0])
        return origin + direction * distance, normal

    # ------------------------------------------------------------------------------------------------------------------
    def _place_cursor(self) -> None:
        """
        Puts the circle on the surface under the pointer, or hides it when there is
        none.

        """
        if self._hit is None:
            self.cursor.hide()
            self.settings_text.hide()
        else:
            point, normal = self._hit
            self.cursor.show(
                point=point,
                normal=normal,
                radius=float(self.tool.setting(preference_id=RADIUS)),
                is_limited=self._is_limited,
                is_refused=self._strokes is None and bool(self._refusal(settings=self._painting.settings())),
            )
            self.settings_text.show(
                point=np.asarray(point, dtype=np.float64),
                radius=float(self.tool.setting(preference_id=RADIUS)),
                settings=self._settings if self._strokes is not None else self._painting.settings(),
                strength=float(self.tool.setting(preference_id=self._painting.STRENGTH)),
            )
        self.viewport.request_draw()

    # -- The other keys
    # ------------------------------------------------------------------------------------------------------------------
    def _step_mode(self, step: int) -> None:
        """
        Goes to another mode, and round to the other end after the last.

        Args:
            step: 1 for the next mode, or -1 for the one before.

        """
        modes = list(self._painting.MODES)
        place = modes.index(self._painting.settings().mode)
        mode = modes[(place + step) % len(modes)]

        # -- Changing the preference places the text again, so it must know by then
        self.settings_text.announce_mode()
        preferences.set_preference(preference_id=self._painting.MODE, value=mode)

        # -- With no cursor there is no text to say it
        if self._hit is None:
            self.tool.send_message(
                text=f"The brush will {self._painting.MODES[mode].lower()}",
                kind=skinned_alive.MessageKind.SUCCESS,
            )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_settings_changed(self, *args: Any) -> None:
        """
        Shows the settings, and whether there is anything to paint, as they are now.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self._place_cursor()

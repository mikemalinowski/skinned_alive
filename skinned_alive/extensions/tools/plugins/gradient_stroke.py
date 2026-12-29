"""
Weights the selected vertices along a line which is drawn across the viewport, where
the selected bones are spread from its start to its end. The user draws on what they
see, so this is the one weight tool which goes by the camera and the pose.
"""
from typing import Any

import numpy as np
import pygfx as gfx
import signalling
from Qt import QtWidgets

import skinned_alive
import skinned_alive.viewport
from skinned_alive import constants, preferences, resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

CURVE = "internal.gradient_stroke.curve"
BLEND = "internal.gradient_stroke.blend"

# -- A press which moves less than this is not a stroke, in logical pixels
SHORTEST_STROKE = 3.0

# -- How far the ticks reach to either side of the line, in logical pixels
TICK_REACH = 9.0

LINE_COLOUR = "#ffcc00"

LEFT_BUTTON = 1
RIGHT_BUTTON = 2


# ----------------------------------------------------------------------------------------------------------------------
class GradientStrokeTool(skinned_alive.Tool):
    """
    Runs until one line has been drawn, and then stops by itself.
    """
    identifier = "gradient_stroke"
    required_libraries = ["skinning", "painting", "screen_space"]
    label = "Gradient Stroke"
    expose_to_domains = ["skinning"]
    order = 70

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=CURVE,
            label="Gradient Stroke Curve",
            default_value="smooth",
            ui_type="string",
        ),
        skinned_alive.preferences.Preference(
            preference_id=BLEND,
            label="Gradient Stroke Blend",
            default_value="replace",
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
            identifier="tool.gradient_stroke.toggle",
            callable_object=self.toggle,
            label="Start or stop Gradient Stroke",
        )

        # -- Emitted when it starts and stops, and when the selected bones change
        self.running_changed = signalling.Signal()
        self.bones_changed = signalling.Signal()

        self._session: _StrokeSession | None = None
        application.selection().changed.connect(self._on_selection_changed)
        application.scene_changed.connect(self._on_scene_changed)

    # -- Running
    # ------------------------------------------------------------------------------------------------------------------
    def start(self, viewport: Any = None) -> None:
        """
        Gets ready for a line to be drawn in a viewport.

        Args:
            viewport: The viewport, or None for the active one.

        """
        viewport = viewport or self.application().active_viewport()
        if viewport is None:
            return

        session = _StrokeSession(tool=self, viewport=viewport)
        viewport.begin_interaction(
            world_objects=[session.line],
            handlers={
                "pointer_down": session.on_pointer_down,
                "pointer_move": session.on_pointer_move,
                "pointer_up": session.on_pointer_up,
                "key_down": session.on_key_down,
            },
            on_end=session.on_end,
            buttons=[LEFT_BUTTON, RIGHT_BUTTON],
            keeps_bones=True,
        )
        viewport.canvas.set_cursor("crosshair")
        self._session = session
        self.running_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def stop(self) -> None:
        """
        Stops, if it is running. A line which is being drawn writes nothing.

        """
        if self._session is not None:
            self._session.viewport.end_interaction()

    # ------------------------------------------------------------------------------------------------------------------
    def toggle(self, *args: Any) -> None:
        """
        Starts, or stops if it is running.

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
        Says whether a line can be drawn.

        Returns:
            True if it can.

        """
        return self._session is not None

    # ------------------------------------------------------------------------------------------------------------------
    def session_ended(self) -> None:
        """
        Forgets the session, which calls this once it is over.

        """
        self._session = None
        self.running_changed.emit()

    # -- Weighting
    # ------------------------------------------------------------------------------------------------------------------
    def refusal(self) -> str:
        """
        Says why there is nothing to weight.

        Returns:
            The reason, or empty when there is something.

        """
        selection = self.application().selection()
        if not skinned_alive.library("skinning").skins_in_selection(selection=selection):
            return "Select skinned vertices to draw a gradient over"
        if len(selection.items("bones")) < 2:
            return "Select two or more bones, in order along the line"
        return ""

    # ------------------------------------------------------------------------------------------------------------------
    def apply(self, viewport: Any, start: np.ndarray, end: np.ndarray) -> None:
        """
        Weights the selected vertices by where they are along a line on the screen.

        Args:
            viewport: The viewport it was drawn in.
            start: Where the line starts, which is where the first bone is.
            end: Where it ends, which is where the last bone is.

        """
        reason = self.refusal()
        if reason:
            self.send_message(text=reason, kind=skinned_alive.MessageKind.REFUSAL)
            return

        painting = skinned_alive.library("painting")
        skinning = skinned_alive.library("skinning")
        selection = self.application().selection()
        bones = selection.items("bones")
        written, held_back, unweighted, hidden, behind = 0, 0, 0, 0, 0
        with skinned_alive.undo_chunk("Gradient stroke"):
            for skin, vertices in skinning.skins_in_selection(selection=selection):
                mesh = skin.item().trait("deformer").mesh()
                if not mesh.trait(constants.DEFAULT_TRAIT).is_drawable():
                    hidden += len(vertices)
                    continue

                places, in_front = self._places(
                    viewport=viewport,
                    mesh=mesh,
                    vertices=vertices,
                    start=start,
                    end=end,
                )
                behind += int(np.count_nonzero(~in_front))
                if not in_front.any():
                    continue
                result = painting.write_gradient(
                    skin=skin,
                    vertices=vertices[in_front],
                    bones=bones,
                    places=places[in_front],
                    curve=preferences.get_preference(preference_id=CURVE),
                    blend=preferences.get_preference(preference_id=BLEND),
                )
                written += result.written
                held_back += result.held_back
                unweighted += result.unweighted

        skipped = [
            f"{count:,} {reason} left alone"
            for count, reason in (
                (hidden, "on hidden meshes"),
                (behind, "behind the camera"),
                (unweighted, "with no weight on the bones"),
            )
            if count
        ]
        if not written:
            self.send_message(
                text=", ".join(["Nothing was weighted", *skipped]),
                kind=skinned_alive.MessageKind.REFUSAL,
            )
            return
        self.send_message(
            **skinning.edit_message(
                text=f"Weighted {written:,} {'vertex' if written == 1 else 'vertices'} along {len(bones)} bones",
                held_back=held_back,
                warnings=skipped,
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
        container = library.tool_container(label="Gradient", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "gradient_stroke")
        stroke = library.ColourButton(
            label="Gradient Stroke",
            colour=colour,
            icon_path=resources.icon("gradient_stroke"),
            is_switch=True,
        )
        stroke.setProperty("skinned_alive_tooltip", "gradient_stroke")
        stroke.clicked.connect(self.toggle)
        stroke.follow_shortcut(
            shortcuts=self.application().shortcuts,
            identifier="tool.gradient_stroke.toggle",
        )
        stroke.follow(is_active=self.is_running, changed=self.running_changed)
        container.add_widget(stroke, label="Gradient Stroke")
        container.add_widget(
            library.choice_setting(
                preference_id=CURVE,
                label="Stroke Curve",
                choices=painting.CURVES,
                colour=colour,
                icon_paths={
                    curve: resources.icon(f"curve_{curve}")
                    for curve in painting.CURVES
                },
                tool_tip="How each bone gives way to the next",
                help_page="flood_curve",
            ),
            label="Stroke Curve",
        )
        container.add_widget(
            library.choice_setting(
                preference_id=BLEND,
                label="Stroke Blend",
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
            label="Stroke Blend",
        )

        def update_tool_tip(*args: Any) -> None:
            """
            Lists the bones.

            Args:
                *args: Whatever the signal passes, which is not used.

            """
            stroke.set_tool_tip(
                "Drag a line over the selected vertices to spread the selected bones\n"
                "along it, in the order they were selected. Right-click cancels, and\n"
                f"the middle button selects bones\nBones: {self._bones_text()}",
            )
            stroke.setProperty("skinned_alive_status", f"Bones: {self._bones_text()}")

        update_tool_tip()
        self.bones_changed.connect(update_tool_tip)
        container.destroyed.connect(lambda *args: self.bones_changed.disconnect(update_tool_tip))
        return container

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _places(
        viewport: Any,
        mesh: Any,
        vertices: np.ndarray,
        start: np.ndarray,
        end: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Finds how far along a line on the screen the nearest point to each vertex is,
        as the mesh is posed.

        Args:
            viewport: The viewport.
            mesh: The mesh item.
            vertices: The vertex ids.
            start: Where the line starts.
            end: Where it ends.

        Returns:
            How far along each is, from 0.0 to 1.0, and whether it is in front of the
            camera.

        """
        matrix = mesh.trait("transform").world_matrix().raw()
        positions = mesh.trait("mesh").get_deformed_data().positions[vertices]
        screen, in_front = skinned_alive.library("screen_space").to_screen(
            viewport=viewport,
            positions=positions @ matrix[:3, :3].T + matrix[:3, 3],
        )
        line = np.asarray(end, dtype=np.float64) - start
        return np.clip((screen - start) @ line / (line @ line), 0.0, 1.0), in_front

    # ------------------------------------------------------------------------------------------------------------------
    def _bones_text(self) -> str:
        """
        Lists the selected bones, with those which are locked on a selected mesh.

        Returns:
            The text.

        """
        selection = self.application().selection()
        return skinned_alive.library("painting").bones_text(
            bones=selection.items("bones"),
            skins=[
                skin
                for skin, _ in skinned_alive.library("skinning").skins_in_selection(selection=selection)
            ],
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_selection_changed(self, *args: Any) -> None:
        """
        Passes on that the bones may have changed.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self.bones_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_scene_changed(self, *args: Any) -> None:
        """
        Watches the selection of the new scene.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self.application().selection().changed.connect(self._on_selection_changed)
        self.bones_changed.emit()


# ----------------------------------------------------------------------------------------------------------------------
class _StrokeSession:
    """
    The tool while it runs in a viewport.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, tool: GradientStrokeTool, viewport: Any):
        """
        Builds the line, which is hidden until the button goes down.

        Args:
            tool: The tool.
            viewport: The viewport.

        """
        self.tool = tool
        self.viewport = viewport

        # -- Where the left button went down
        self._start: np.ndarray | None = None

        self.line = gfx.Line(
            gfx.Geometry(positions=np.zeros((2, 3), dtype=np.float32)),
            gfx.LineSegmentMaterial(thickness=2, color=LINE_COLOUR, depth_test=False),
        )
        self.line.render_order = skinned_alive.viewport.layers.ANNOTATION
        self.line.visible = False

    # ------------------------------------------------------------------------------------------------------------------
    def on_pointer_down(self, event: Any) -> None:
        """
        Starts a line, or cancels with the right button.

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
        elif event.button == LEFT_BUTTON and self._start is None:
            reason = self.tool.refusal()
            if reason:
                self.tool.send_message(text=reason, kind=skinned_alive.MessageKind.REFUSAL)
                return
            self._start = np.array([event.x, event.y], dtype=np.float64)

    # ------------------------------------------------------------------------------------------------------------------
    def on_pointer_move(self, event: Any) -> None:
        """
        Draws the line up to the pointer.

        Args:
            event: The pygfx pointer event.

        """
        if self._start is not None:
            self._draw(end=np.array([event.x, event.y], dtype=np.float64))

    # ------------------------------------------------------------------------------------------------------------------
    def on_pointer_up(self, event: Any) -> None:
        """
        Weights along the line and stops.

        Args:
            event: The pygfx pointer event.

        """
        position = np.array([event.x, event.y], dtype=np.float64)
        if event.button != LEFT_BUTTON or self._start is None:
            return

        start, self._start = self._start, None
        self.line.visible = False
        self.viewport.request_draw()
        if np.linalg.norm(position - start) < SHORTEST_STROKE:
            return

        self.viewport.end_interaction()
        self.tool.apply(
            viewport=self.viewport,
            start=start,
            end=position,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def on_key_down(self, key: str) -> bool:
        """
        Cancels with escape. Every other key is used while a line is being drawn, as
        nothing may change under it.

        Args:
            key: The key in canonical form.

        Returns:
            True if the key was used.

        """
        if key == "escape":
            self.viewport.end_interaction()
            return True
        return self._start is not None

    # ------------------------------------------------------------------------------------------------------------------
    def on_end(self) -> None:
        """
        Ends the session, writing nothing.

        """
        self._start = None

        # -- The canvas may already be gone once the viewport is closed
        if not self.viewport.is_closed():
            self.viewport.canvas.set_cursor("default")
        self.tool.session_ended()

    # ------------------------------------------------------------------------------------------------------------------
    def _draw(self, end: np.ndarray) -> None:
        """
        Draws the line, with a tick across it for each bone.

        Args:
            end: Where the pointer is.

        """
        line = end - self._start
        length = float(np.linalg.norm(line))
        if length < SHORTEST_STROKE:
            self.line.visible = False
            self.viewport.request_draw()
            return

        bone_count = len(self.tool.application().selection().items("bones"))
        middles = self._start + np.linspace(0.0, 1.0, bone_count)[:, np.newaxis] * line
        across = np.array([-line[1], line[0]]) / length * TICK_REACH
        ticks = np.stack([middles - across, middles + across], axis=1).reshape(-1, 2)
        self.line.geometry = gfx.Geometry(
            positions=skinned_alive.library("screen_space").from_screen(
                viewport=self.viewport,
                positions=np.vstack([self._start, end, ticks]),
            ).astype(np.float32),
        )
        self.line.visible = True
        self.viewport.request_draw()

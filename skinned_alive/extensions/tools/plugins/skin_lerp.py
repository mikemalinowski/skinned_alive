"""
Blends the selected vertices between the weights of two others, as a slider is
dragged. Good for a crease: mark a vertex either side of a joint, select those
between them, and drag until it looks right.
"""
import functools
import weakref
from typing import Any

import numpy as np
import signalling
from Qt import QtWidgets

import skinned_alive
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

# -- The two marks, by what the menu calls them
FIRST = "First"
SECOND = "Second"

# -- How far to drag from the middle to have all of one of them
DRAG_PIXELS = 100.0


# ----------------------------------------------------------------------------------------------------------------------
class SkinLerpTool(skinned_alive.Tool):
    """
    Marks two vertices, and gives the selected ones a mix of their weights. A mark is
    which vertex it is and not its weights, so painting one is picked up.
    """
    identifier = "skin_lerp"
    required_libraries = ["skinning"]
    label = "Skin Lerp"
    expose_to_domains = ["skinning"]
    order = 30

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any):
        """
        Starts with nothing marked.

        Args:
            application: The App.

        """
        super().__init__(application)

        # -- With no keys until the user chooses some
        for identifier, function, label in (
            ("tool.skin_lerp.set_first", functools.partial(self.set_vertex, which=FIRST), "Set First Vertex"),
            ("tool.skin_lerp.set_second", functools.partial(self.set_vertex, which=SECOND), "Set Second Vertex"),
            ("tool.skin_lerp.clear", self.clear_vertices, "Clear Both Vertices"),
        ):
            self.application().shortcuts.register_shortcut(
                identifier=identifier,
                callable_object=function,
                label=label,
            )

        # -- Emitted when a vertex is marked or forgotten
        self.marks_changed = signalling.Signal()

        # -- {FIRST or SECOND: (weak reference to the mesh item, vertex id)}
        self._marks: dict[str, tuple] = {}

        # -- What is being blended: (skin, vertices, preview) for each skin, along
        # -- with the bones and the weights of the two marks
        self._destinations: list[tuple] = []
        self._bones: list = []
        self._rows = np.zeros((2, 0))
        application.scene_changed.connect(self._on_scene_changed)

    # -- Marking
    # ------------------------------------------------------------------------------------------------------------------
    def set_vertex(self, which: str) -> None:
        """
        Marks the selected vertex.

        Args:
            which: FIRST or SECOND.

        """
        vertices = self._selected_vertices()
        if len(vertices) != 1:
            self.send_message(
                text=f"Select one skinned vertex to mark, not {len(vertices):,}",
                kind=skinned_alive.MessageKind.REFUSAL,
            )
            return

        mesh, vertex = vertices[0]
        self._marks[which] = (weakref.ref(mesh), vertex)
        self.marks_changed.emit()
        self.send_message(
            text=f"{which} vertex set to {self.mark_text(which=which)}",
            kind=skinned_alive.MessageKind.SUCCESS,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def clear_vertices(self, *args: Any) -> None:
        """
        Forgets both marks.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        if not self._marks:
            self.send_message(
                text="No vertices are set to clear",
                kind=skinned_alive.MessageKind.REFUSAL,
            )
            return

        self._marks.clear()
        self.marks_changed.emit()
        self.send_message(
            text="First and second vertices cleared",
            kind=skinned_alive.MessageKind.SUCCESS,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def mark(self, which: str) -> tuple | None:
        """
        Gives a marked vertex.

        Args:
            which: FIRST or SECOND.

        Returns:
            The mesh item and the vertex id, or None if there is none or it is no
            longer in the scene.

        """
        reference, vertex = self._marks.get(which, (None, 0))
        mesh = reference() if reference is not None else None
        if mesh is None or self.application().scene().find_item(mesh.guid()) is not mesh:
            return None
        return (mesh, vertex) if vertex < mesh.trait("mesh").vertex_count() else None

    # ------------------------------------------------------------------------------------------------------------------
    def mark_text(self, which: str) -> str:
        """
        Says where a mark is.

        Args:
            which: FIRST or SECOND.

        Returns:
            Such as "vertex 12 of body", or "not set".

        """
        mark = self.mark(which=which)
        return f"vertex {mark[1]} of {mark[0].name() or 'an unnamed mesh'}" if mark is not None else "not set"

    # -- Blending
    # ------------------------------------------------------------------------------------------------------------------
    def begin(self) -> bool:
        """
        Reads the weights to blend, which then stay as they are until the end.

        Returns:
            True if there is something to blend. Otherwise it says why not.

        """
        self.cancel()
        skinning = skinned_alive.library("skinning")
        reason = self._refusal()
        if reason:
            self.send_message(text=reason, kind=skinned_alive.MessageKind.REFUSAL)
            return False

        rows = [
            self._mark_row(which=which)
            for which in (FIRST, SECOND)
        ]
        self._bones = list({**rows[0], **rows[1]})
        self._rows = np.array(
            [
                [
                    row.get(bone, 0.0)
                    for bone in self._bones
                ]
                for row in rows
            ],
        )
        self._destinations = [
            (skin, vertices, skinning.preview(skin=skin, bones=self._bones))
            for skin, vertices in skinning.skins_in_selection(selection=self.application().selection())
        ]
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def update(self, first_share: float) -> None:
        """
        Shows a mix, which is not recorded.

        Args:
            first_share: How much of the first vertex to use, from 0 to 1.

        """
        for skin, vertices, preview in self._destinations:
            with preview.showing(vertices=vertices):
                self._write(skin=skin, vertices=vertices, first_share=first_share)

    # ------------------------------------------------------------------------------------------------------------------
    def finish(self, first_share: float) -> None:
        """
        Keeps a mix, as one undo step.

        Args:
            first_share: How much of the first vertex to use, from 0 to 1.

        """
        destinations = self._destinations
        if not destinations:
            return

        self.cancel()
        held_back = 0
        with skinned_alive.undo_chunk("Skin lerp"):
            for skin, vertices, _ in destinations:
                held_back += len(self._write(skin=skin, vertices=vertices, first_share=first_share))

        percent = round(first_share * 100.0)
        self.send_message(
            **skinned_alive.library("skinning").edit_message(
                text=f"Skin lerp at first {percent}% second {100 - percent}%",
                held_back=held_back,
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def cancel(self) -> None:
        """
        Puts the weights back as they were when it began.

        """
        for _, _, preview in self._destinations:
            preview.finish()
        self._destinations = []

    # -- Ui
    # ------------------------------------------------------------------------------------------------------------------
    def ui(self, domain: type[skinned_alive.Domain] | None = None) -> QtWidgets.QWidget:
        """
        Builds the widget for this tool, which is a slider with the marks in a
        right-click menu.

        Args:
            domain: The domain it is shown in, or None.

        Returns:
            The widget.

        """
        colour = theme.domain_colour([domain.identifier] if domain else self.expose_to_domains)
        container = library.tool_container(label="Lerp", colour=colour)
        container.setProperty("skinned_alive_tooltip", "skin_lerp")
        slider = library.VerticalSnapSlider(
            min_value=0.0,
            max_value=1.0,
            rest_value=0.5,
            drag_pixels=DRAG_PIXELS * 2.0,
            top_label="1",
            bottom_label="2",
            colour=colour,
        )
        slider.setAccessibleName("Skin Lerp")
        slider.drag_started.connect(lambda value: self.begin())
        slider.value_changed.connect(lambda value: self.update(first_share=value))
        slider.drag_finished.connect(lambda value: self.finish(first_share=value))

        # -- A click is a drag which went nowhere, so half of each
        slider.clicked.connect(lambda *args: self.begin() and self.finish(first_share=0.5))
        library.add_context_menu(widget=slider, create_menu=self._create_menu)
        container.add_widget(slider, label="Skin Lerp")

        def update_tool_tip() -> None:
            """
            Says which vertices are marked.

            """
            marks = f"First: {self.mark_text(which=FIRST)}\nSecond: {self.mark_text(which=SECOND)}"
            slider.setToolTip(
                "Skin Lerp\n"
                "Drag up for the weights of the first vertex, and down for the second\n"
                f"{marks}\n"
                "Right-click to set them",
            )
            slider.setProperty("skinned_alive_status", marks)

        update_tool_tip()
        self.marks_changed.connect(update_tool_tip)
        container.destroyed.connect(lambda *args: self.marks_changed.disconnect(update_tool_tip))
        return container

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _create_menu(self) -> library.ContextMenu:
        """
        Makes the menu which marks vertices.

        Returns:
            The menu.

        """
        menu = library.ContextMenu()
        is_one = len(self._selected_vertices()) == 1
        for which in (FIRST, SECOND):
            menu.add_item(
                label=f"Set {which} Vertex",
                callback=lambda which=which: self.set_vertex(which=which),
                disabled_reason="" if is_one else "select one skinned vertex",
            )
        menu.addSeparator()
        for which in (FIRST, SECOND):
            is_set = self.mark(which=which) is not None
            menu.add_item(
                label=f"Clear {which} Vertex",
                callback=lambda which=which: self._clear(which=which),
                disabled_reason="" if is_set else "none is set",
            )
        return menu

    # ------------------------------------------------------------------------------------------------------------------
    def _clear(self, which: str) -> None:
        """
        Forgets a mark.

        Args:
            which: FIRST or SECOND.

        """
        self._marks.pop(which, None)
        self.marks_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def _selected_vertices(self) -> list[tuple]:
        """
        Gives the selected vertices of skinned meshes, each once.

        Returns:
            A list of (mesh item, vertex id).

        """
        found = skinned_alive.library("skinning").skins_in_selection(selection=self.application().selection())
        by_mesh = {
            skin.item().trait("deformer").mesh(): vertices
            for skin, vertices in found
        }
        return [
            (mesh, vertex)
            for mesh, vertices in by_mesh.items()
            for vertex in vertices.tolist()
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def _refusal(self) -> str:
        """
        Says why nothing can be blended. A mark which has gone is forgotten.

        Returns:
            The reason, or empty when it can be.

        """
        missing = [
            which
            for which in (FIRST, SECOND)
            if self.mark(which=which) is None
        ]
        gone = [
            which
            for which in missing
            if which in self._marks
        ]
        for which in gone:
            self._clear(which=which)

        if missing:
            names = " and ".join(missing).lower()
            noun = "vertex" if len(missing) == 1 else "vertices"
            if gone:
                return f"The {names} {noun} can no longer be used, so right-click the slider to set the {names} {noun}"
            return f"Right-click the slider to set the {names} {noun}"

        for which in (FIRST, SECOND):
            if not self._mark_row(which=which):
                return f"The {which.lower()} vertex has no weights"
        return "" if self._selected_vertices() else "Select the skinned vertices to blend"

    # ------------------------------------------------------------------------------------------------------------------
    def _mark_row(self, which: str) -> dict:
        """
        Reads the weights of a marked vertex, with every layer combined.

        Args:
            which: FIRST or SECOND.

        Returns:
            {bone: weight}, without those which have none.

        """
        skinning = skinned_alive.library("skinning")
        mesh, vertex = self.mark(which=which)
        for skin in skinning.skins_on_mesh(mesh=mesh)[:1]:
            bones, rows = skinning.resolved_rows(skin=skin, vertices=np.array([vertex]))
            return {
                bone: float(weight)
                for bone, weight in zip(bones, rows[0])
                if weight > 0.0
            }
        return {}

    # ------------------------------------------------------------------------------------------------------------------
    def _write(self, skin: Any, vertices: np.ndarray, first_share: float) -> np.ndarray:
        """
        Gives some vertices a mix of the two rows.

        Args:
            skin: The skin trait.
            vertices: The vertices.
            first_share: How much of the first row, from 0 to 1.

        Returns:
            The vertices which were held back.

        """
        row = first_share * self._rows[0] + (1.0 - first_share) * self._rows[1]
        return skinned_alive.library("skinning").write_rows(
            skin=skin,
            vertices=vertices,
            bones=self._bones,
            rows=np.tile(row, (len(vertices), 1)),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_scene_changed(self, *args: Any) -> None:
        """
        Forgets the marks, which are in a scene which is gone.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        self._destinations = []
        self._marks = {}
        self.marks_changed.emit()

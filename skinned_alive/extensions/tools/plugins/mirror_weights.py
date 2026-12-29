"""
Copies the weights of one side of a mesh to the other, swapping left and right bones. The
vertices of the two sides do not need to match.
"""
import weakref
from typing import Any, NamedTuple

import numpy as np
import signalling
from Qt import QtWidgets

import skinned_alive
from skinned_alive import preferences, resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

PLANE = "internal.mirror_weights.plane"
DIRECTION = "internal.mirror_weights.direction"
SPACE = "internal.mirror_weights.space"

# -- Which side gives its weights
DIRECTIONS = {
    "positive": "Positive to Negative",
    "negative": "Negative to Positive",
}

# -- What the plane goes through the middle of
SPACES = {
    "world": "World",
    "mesh": "Mesh",
    "object": "Object",
}


# ----------------------------------------------------------------------------------------------------------------------
class Mirrored(NamedTuple):
    """
    What was found for one skin, before anything is written.
    """
    vertices: np.ndarray
    bones: list
    rows: np.ndarray

    # -- How many vertices were given nothing, and the names of bones which do not exist
    without: int
    missing: list[str]


# ----------------------------------------------------------------------------------------------------------------------
class MirrorWeightsTool(skinned_alive.Tool):
    """
    Mirrors the active layer of each skin on its own, so the layers below are neither
    read nor changed. Everything is measured at rest.
    """
    identifier = "mirror_weights"
    required_libraries = ["skinning", "surface_sampling", "transforms"]
    label = "Mirror Weights"
    expose_to_domains = ["skinning"]
    order = 90

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=PLANE,
            label="Mirror Weights Plane",
            default_value="YZ",
            ui_type="string",
        ),
        skinned_alive.preferences.Preference(
            preference_id=DIRECTION,
            label="Mirror Weights Direction",
            default_value="positive",
            ui_type="string",
        ),
        skinned_alive.preferences.Preference(
            preference_id=SPACE,
            label="Mirror Weights Space",
            default_value="world",
            ui_type="string",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any):
        """
        Starts with no mirror object.

        Args:
            application: The App.

        """
        super().__init__(application)

        # -- With no keys until the user chooses some
        for identifier, function, label in (
            ("tool.mirror_weights.all", self.mirror_all, "Mirror Weights"),
            ("tool.mirror_weights.selected", self.mirror_selected, "Mirror Selected"),
        ):
            self.application().shortcuts.register_shortcut(
                identifier=identifier,
                callable_object=function,
                label=label,
            )

        # -- Emitted when the mirror object is set or cleared
        self.object_changed = signalling.Signal()
        self._object = None
        application.scene_changed.connect(self.clear_object)

    # -- Mirroring
    # ------------------------------------------------------------------------------------------------------------------
    def mirror_all(self, *args: Any) -> None:
        """
        Mirrors the whole of each mesh with selected vertices, or of every visible one
        when there are none.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        skinning = skinned_alive.library("skinning")
        found = skinning.skins_in_selection(selection=self.application().selection())
        skins = [
            skin
            for skin, _ in found
        ]
        if not skins:
            for _, mesh_skins in skinning.visible_skins(scene=self.application().scene()):
                skins.extend(mesh_skins)
        self._mirror(
            selected=[
                (skin, None)
                for skin in skins
            ],
            nothing_text="There are no skinned meshes to mirror",
        )

    # ------------------------------------------------------------------------------------------------------------------
    def mirror_selected(self, *args: Any) -> None:
        """
        Mirrors only the selected vertices, whichever side they are on.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        self._mirror(
            selected=skinned_alive.library("skinning").skins_in_selection(
                selection=self.application().selection(),
            ),
            nothing_text="Select the skinned vertices to mirror",
        )

    # -- The mirror object
    # ------------------------------------------------------------------------------------------------------------------
    def set_object(self, *args: Any) -> None:
        """
        Remembers the active item, for the Object space. With nothing active it is
        cleared.

        Args:
            *args: Whatever a menu passes, which is not used.

        """
        items = skinned_alive.library("transforms").selected_items(selection=self.application().selection())
        self._object = weakref.ref(items[-1]) if items else None
        self.object_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def clear_object(self, *args: Any) -> None:
        """
        Forgets the mirror object.

        Args:
            *args: Whatever a menu or a signal passes, which is not used.

        """
        self._object = None
        self.object_changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def mirror_object(self) -> Any:
        """
        Gives the mirror object.

        Returns:
            The item, or None when there is none or it has been deleted.

        """
        item = self._object() if self._object is not None else None
        if item is None or self.application().scene().find_item(item.guid()) is not item:
            return None
        return item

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
        transforms = skinned_alive.library("transforms")
        colour = theme.domain_colour([domain.identifier] if domain else self.expose_to_domains)
        container = library.tool_container(label="Mirror", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "mirror_weights")
        for label, icon, tool_tip, operation, shortcut_identifier in (
            (
                "Mirror Weights",
                "mirror_across",
                "Mirror the whole of each mesh with selected vertices, or of every\n"
                "visible mesh when there are none",
                self.mirror_all,
                "tool.mirror_weights.all",
            ),
            (
                "Mirror Selected",
                "mirror_selected",
                "Mirror only the selected vertices, whichever side they are on",
                self.mirror_selected,
                "tool.mirror_weights.selected",
            ),
        ):
            button = library.ColourButton(
                label=label,
                colour=colour,
                icon_path=resources.icon(icon),
                tool_tip=tool_tip,
                create_menu=self._object_menu,
            )
            button.clicked.connect(operation)
            button.follow_shortcut(
                shortcuts=self.application().shortcuts,
                identifier=shortcut_identifier,
            )
            container.add_widget(button, label=label)

        for preference_id, label, choices, icon_paths, tool_tip, page in (
            (
                PLANE,
                "Mirror Weights Plane",
                dict(zip(transforms.PLANES, transforms.PLANES)),
                None,
                "The plane to mirror across",
                "",
            ),
            (
                DIRECTION,
                "Mirror Weights Direction",
                DIRECTIONS,
                {
                    choice: resources.icon(f"mirror_from_{choice}")
                    for choice in DIRECTIONS
                },
                "Which side gives its weights",
                "",
            ),
            (
                SPACE,
                "Mirror Weights Space",
                SPACES,
                {
                    "world": resources.icon("space_global"),
                    "mesh": resources.icon("mesh"),
                    "object": resources.icon("bone"),
                },
                "What the plane goes through. For Object, right-click Mirror Weights\n"
                "to set a bone or a transform",
                "mirror_weights_space",
            ),
        ):
            container.add_widget(
                library.choice_setting(
                    preference_id=preference_id,
                    label=label,
                    choices=choices,
                    colour=colour,
                    icon_paths=icon_paths,
                    tool_tip=tool_tip,
                    help_page=page,
                ),
                label=label,
            )
        return container

    # ------------------------------------------------------------------------------------------------------------------
    def _object_menu(self) -> library.ContextMenu:
        """
        Creates the menu which sets and clears the mirror object.

        Returns:
            The menu.

        """
        items = skinned_alive.library("transforms").selected_items(selection=self.application().selection())
        item = self.mirror_object()
        name = skinned_alive.library("transforms").name_of(item=item) if item is not None else ""
        menu = library.ContextMenu()
        menu.add_item(
            label="Set Mirror Object",
            callback=self.set_object,
            disabled_reason="" if items else "Select a bone or a transform first",
        )
        menu.add_item(
            label=f"Clear Mirror Object ({name})" if name else "Clear Mirror Object",
            callback=self.clear_object,
            disabled_reason="" if name else "There is no mirror object",
        )
        return menu

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _mirror(self, selected: list[tuple], nothing_text: str) -> None:
        """
        Mirrors some skins, in one step.

        Args:
            selected: The skin traits, each with the vertices to keep to, or None for
                all of them.
            nothing_text: What to say when there are no skins.

        """
        skinning = skinned_alive.library("skinning")
        problem = "" if selected else nothing_text
        if not problem and preferences.get_preference(preference_id=SPACE) == "object":
            problem = self._object_problem()
        if problem:
            self.send_message(text=problem, kind=skinned_alive.MessageKind.REFUSAL)
            return

        # -- Everything is worked out before anything is written
        results = []
        for skin, vertices in selected:
            result = self._mirrored(skin=skin, selected=vertices)
            if result is not None:
                results.append((skin, result))
        if not results:
            self.send_message(
                text="There are no vertices to mirror onto, so check the direction and the plane",
                kind=skinned_alive.MessageKind.REFUSAL,
            )
            return

        written, held_back, without, missing = 0, 0, 0, []
        with skinned_alive.undo_chunk("Mirror weights"):
            for skin, result in results:
                written += len(result.vertices)
                without += result.without
                missing.extend(result.missing)
                held_back += len(
                    skinning.write_rows(
                        skin=skin,
                        vertices=result.vertices,
                        bones=result.bones,
                        rows=result.rows,
                    ),
                )

        warnings = []
        if without:
            warnings.append(f"{without:,} left alone where the other side has no weights")
        if missing:
            names = ", ".join(dict.fromkeys(missing))
            warnings.append(f"there is no {names}, so the other side's bone was used")
        self.send_message(
            **skinning.edit_message(
                text=f"Mirrored onto {written:,} {'vertex' if written == 1 else 'vertices'}",
                held_back=held_back,
                warnings=warnings,
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _object_problem(self) -> str:
        """
        Says why the mirror object can not be used, and forgets one which was deleted.

        Returns:
            The reason, or empty when it can.

        """
        if self._object is None:
            return "Set a mirror object first, by right-clicking Mirror Weights"
        if self.mirror_object() is None:
            self.clear_object()
            return "The mirror object has been deleted, so set another"
        return ""

    # ------------------------------------------------------------------------------------------------------------------
    def _frame(self, mesh: Any) -> tuple[np.ndarray, np.ndarray]:
        """
        Gives what the plane goes through, at rest.

        Args:
            mesh: The mesh being mirrored.

        Returns:
            Its position, and the direction across the plane towards its positive side.

        """
        axis = skinned_alive.library("transforms").PLANES[preferences.get_preference(preference_id=PLANE)]
        space = preferences.get_preference(preference_id=SPACE)
        if space == "world":
            return np.zeros(3), np.eye(3)[axis]
        item = mesh if space == "mesh" else self.mirror_object()
        matrix = item.trait("transform").base_world_matrix().raw()

        # -- Across the other two axes, so that the plane still holds them both when a
        # -- parent has sheared this one
        normal = np.cross(matrix[:3, (axis + 1) % 3], matrix[:3, (axis + 2) % 3])
        return matrix[:3, 3].copy(), normal / np.linalg.norm(normal)

    # ------------------------------------------------------------------------------------------------------------------
    def _mirrored(self, skin: Any, selected: np.ndarray | None) -> Mirrored | None:
        """
        Works out the weights of the receiving side of one skin.

        Args:
            skin: The skin trait.
            selected: The vertices to keep to, or None for all of them.

        Returns:
            What to write, or None when there is nothing on one of the sides.

        """
        skinning = skinned_alive.library("skinning")
        sampling = skinned_alive.library("surface_sampling")
        mesh = skin.item().trait("deformer").mesh()
        whole = sampling.mesh_source(mesh=mesh)
        origin, normal = self._frame(mesh=mesh)
        heights = (whole.positions - origin) @ normal
        if preferences.get_preference(preference_id=DIRECTION) == "negative":
            heights = -heights

        # -- Only triangles which do not reach the receiving side give weights, so that
        # -- a vertex can never take from its own side
        tolerance = 1e-9 * max(whole.diagonal, 1.0)
        corners = heights[whole.triangles]
        gives = (corners >= -tolerance).all(axis=1) & (corners > tolerance).any(axis=1)
        receiving = np.flatnonzero(heights < -tolerance)
        if not len(receiving) or not gives.any():
            return None

        reflection = np.eye(3) - 2.0 * np.outer(normal, normal)
        samples = sampling.sample(
            source=sampling.source(positions=whole.positions, triangles=whole.triangles[gives]),
            points=(whole.positions[receiving] - origin) @ reflection + origin,
            normals=sampling.vertex_normals(source=whole)[receiving] @ reflection,
        )
        if selected is not None:
            is_selected = np.zeros(len(whole.positions), dtype=bool)
            is_selected[selected[selected < len(is_selected)]] = True
            is_wanted = is_selected[receiving]
            is_wanted |= (is_selected[samples.vertices] & (samples.factors > 1e-6)).any(axis=1)
            if not is_wanted.any():
                return None
            receiving = receiving[is_wanted]
            samples = type(samples)(*[
                values[is_wanted]
                for values in samples
            ])

        # -- The layer's own weights, and only the bones which have any
        bones = [
            bone
            for bone in skin.bones()
            if bone is not None
        ]
        layer_rows = skin.weights_for(
            vertices=np.arange(len(whole.positions)),
            bones=bones,
        )
        rows = samples.blended(rows=layer_rows)
        bones, rows, missing = self._swapped(bones=bones, rows=rows)

        # -- Weights which need not add up to one are copied as they are, even none, as
        # -- what is missing shows the layers below
        without = 0
        if skin.layer_sums_to_one(layer_name=skin.active_layer()):
            rows, has_weight = sampling.normalised(rows=rows)
            without = int(np.count_nonzero(~has_weight))
            receiving, rows = receiving[has_weight], rows[has_weight]
        return Mirrored(
            vertices=receiving,
            bones=bones,
            rows=rows,
            without=without,
            missing=missing,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _swapped(bones: list, rows: np.ndarray) -> tuple[list, np.ndarray, list[str]]:
        """
        Gives the weights of left bones to right ones, and the other way round. A bone
        with no side keeps its own, as does one with nothing on the other side.

        Args:
            bones: The bones.
            rows: The weights, with one column per bone.

        Returns:
            The bones and the weights after swapping, and the names of the bones which
            were looked for and do not exist.

        """
        transforms = skinned_alive.library("transforms")
        columns, missing = {}, []
        for bone, weights in zip(bones, rows.T):
            if not weights.any():
                continue
            receiver = transforms.counterpart(item=bone)
            if receiver is None:
                receiver = bone
                name = transforms.counterpart_name(name=bone.name())
                if name is not None:
                    missing.append(name)
            columns[receiver] = columns.get(receiver, 0.0) + weights
        if not columns:
            return bones, np.zeros_like(rows), missing
        return list(columns), np.column_stack(list(columns.values())), missing

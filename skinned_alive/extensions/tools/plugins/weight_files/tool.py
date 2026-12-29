"""
Saves weights to a file, and loads them onto meshes of the same names. This is for
backups, for other scenes, and for carrying weights across a changed mesh.
"""
import os
from typing import Any

import numpy as np
from Qt import QtWidgets

import skinned_alive
from skinned_alive import preferences, resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme

METHOD = "internal.weight_files.method"

# -- Auto goes by the order of the vertices when that is the same, and otherwise by where
# -- they are. Vertex Id always goes by the order.
METHODS = {
    "auto": "Auto",
    "vertex_id": "Forced Vertex Id",
}

FILE_FILTER = "Weights (*.weights)"


# ----------------------------------------------------------------------------------------------------------------------
class WeightFilesTool(skinned_alive.Tool):
    """
    Saves the weights which move each mesh, with every layer combined. They are loaded
    onto a new layer, so they can be faded, compared or removed.
    """
    identifier = "weight_files"
    required_libraries = ["skinning", "surface_sampling", "weight_files"]
    label = "Weight Files"
    expose_to_domains = ["skinning"]
    order = 100

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=METHOD,
            label="Load Method",
            default_value="auto",
            ui_type="string",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any):
        """
        Starts with no file.

        Args:
            application: The App.

        """
        super().__init__(application)

        # -- With no keys until the user chooses some
        for identifier, function, label in (
            ("tool.weight_files.save", self.save_with_prompt, "Save Weights File"),
            ("tool.weight_files.load", self.load_with_prompt, "Load Weights File"),
        ):
            self.application().shortcuts.register_shortcut(
                identifier=identifier,
                callable_object=function,
                label=label,
            )

        # -- The last file which was saved or loaded, to start the next window from
        self._last_path = ""

    # -- Saving
    # ------------------------------------------------------------------------------------------------------------------
    def save_with_prompt(self, *args: Any) -> None:
        """
        Asks for a file, and saves to it.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        problem = self._save_problem()
        if problem:
            self._refuse(text=problem)
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            QtWidgets.QApplication.activeWindow(),
            "Save Weights File",
            self._start_path(),
            FILE_FILTER,
        )
        if path:
            self.save(path=path)

    # ------------------------------------------------------------------------------------------------------------------
    def save(self, path: str) -> bool:
        """
        Saves the skinned meshes with selected vertices, or every visible one when there
        are none.

        Args:
            path: The file path.

        Returns:
            True if it was saved.

        """
        problem = self._save_problem()
        if problem:
            self._refuse(text=problem)
            return False

        meshes = self.meshes_to_save()
        try:
            skinned_alive.library("weight_files").save(path=path, meshes=meshes)
        except OSError as error:
            self._refuse(text=f"The weights could not be saved: {error.strerror or error}")
            return False

        self._last_path = path
        several = [
            mesh.name()
            for mesh in meshes
            if len(skinned_alive.library("skinning").skins_on_mesh(mesh=mesh)) > 1
        ]
        text = f"Saved the weights of {_count_text(count=len(meshes))} to {os.path.basename(path)}"
        if several:
            text = f"{text}, but only of the first skin on {', '.join(several)}"
        self.send_message(
            text=text,
            kind=skinned_alive.MessageKind.PARTIAL if several else skinned_alive.MessageKind.SUCCESS,
        )
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def meshes_to_save(self) -> list:
        """
        Gives the meshes which would be saved.

        Returns:
            The mesh items.

        """
        skinning = skinned_alive.library("skinning")
        found = skinning.skins_in_selection(selection=self.application().selection())
        if found:
            return list(dict.fromkeys(
                skin.item().trait("deformer").mesh()
                for skin, _ in found
            ))
        return [
            mesh
            for mesh, _ in skinning.visible_skins(scene=self.application().scene())
        ]

    # -- Loading
    # ------------------------------------------------------------------------------------------------------------------
    def load_with_prompt(self, *args: Any) -> None:
        """
        Asks for a file, and loads it.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            QtWidgets.QApplication.activeWindow(),
            "Load Weights File",
            self._start_path(),
            FILE_FILTER,
        )
        if path:
            self.load(path=path)

    # ------------------------------------------------------------------------------------------------------------------
    def load(self, path: str) -> bool:
        """
        Puts the weights of a file on a new layer of every skinned mesh it has the name
        of. All of the file is checked before anything changes.

        Args:
            path: The file path.

        Returns:
            True if anything was loaded.

        """
        files = skinned_alive.library("weight_files")
        try:
            file_meshes = files.read(path=path)
        except (files.error, OSError) as error:
            text = getattr(error, "strerror", None) or str(error)
            self._refuse(text=text)
            return False

        skinning = skinned_alive.library("skinning")
        scene = self.application().scene()
        bones = {}
        for item in scene.items_with_traits("bone"):
            bones.setdefault(item.name(), item)

        targets, skipped = [], []
        for file_mesh in file_meshes:
            skins = [
                skinning.skins_on_mesh(mesh=mesh)[0]
                for mesh in scene.items_with_traits(["mesh", "transform"])
                if mesh.name() == file_mesh.name and skinning.skins_on_mesh(mesh=mesh)
            ]
            targets.extend(
                (file_mesh, skin)
                for skin in skins
            )
            if not skins:
                skipped.append(file_mesh.name)

        used = {}
        for file_mesh, _ in targets:
            is_used = file_mesh.rows.any(axis=0)
            used.update(dict.fromkeys(
                name
                for name, has_weight in zip(file_mesh.bones, is_used)
                if has_weight
            ))
        missing = [
            name
            for name in used
            if name not in bones
        ]
        if not targets or len(missing) == len(used):
            no_meshes = "None of its meshes are in the scene with a skin"
            self._refuse(text="None of its bones are in the scene" if targets else no_meshes)
            return False

        layer_name = self._layer_name(
            path=path,
            skins=[
                skin
                for _, skin in targets
            ],
        )
        left_out, without, held_back = 0, 0, 0
        with skinned_alive.undo_chunk("Load weights file"):
            for file_mesh, skin in targets:
                counts = self._load_mesh(
                    file_mesh=file_mesh,
                    skin=skin,
                    bones=bones,
                    layer_name=layer_name,
                )
                left_out += counts[0]
                without += counts[1]
                held_back += counts[2]

        self._last_path = path
        warnings = []
        if missing:
            more = f" and {len(missing) - 3} more" if len(missing) > 3 else ""
            warnings.append(f"without {', '.join(missing[:3])}{more}, which the scene does not have")
        if skipped:
            warnings.append(f"skipping {', '.join(skipped[:3])}, as no skinned mesh has that name")
        if left_out:
            warnings.append(f"{left_out:,} vertices left out, as the counts are different")
        if without:
            warnings.append(f"{without:,} left alone, as they have no weights in the file")
        self.send_message(
            **skinning.edit_message(
                text=f"Loaded the weights of {_count_text(count=len(targets))} onto the layer {layer_name}",
                held_back=held_back,
                warnings=warnings,
            ),
        )
        return True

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
        container = library.tool_container(label="Files", colour=colour, depth=2)
        container.setProperty("skinned_alive_tooltip", "weight_files")
        for label, icon, tool_tip, operation, shortcut_identifier in (
            (
                "Save Weights File",
                "weights_save",
                "Save each mesh with selected vertices, or every visible one when there\n"
                "are none",
                self.save_with_prompt,
                "tool.weight_files.save",
            ),
            (
                "Load Weights File",
                "weights_load",
                "Load onto a new layer of the meshes with the same names",
                self.load_with_prompt,
                "tool.weight_files.load",
            ),
        ):
            button = library.ColourButton(
                label=label,
                colour=colour,
                icon_path=resources.icon(icon),
                tool_tip=tool_tip,
            )
            button.clicked.connect(operation)
            button.follow_shortcut(
                shortcuts=self.application().shortcuts,
                identifier=shortcut_identifier,
            )
            container.add_widget(button, label=label)
        container.add_widget(
            library.choice_setting(
                preference_id=METHOD,
                label="Load Method",
                choices=METHODS,
                colour=colour,
                icon_paths={
                    method: resources.icon(f"load_{method}")
                    for method in METHODS
                },
                tool_tip="Auto goes by position when the mesh has changed. Forced Vertex Id\n"
                         "always goes by the order of the vertices",
                help_page="weight_files_method",
            ),
            label="Load Method",
        )
        return container

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _save_problem(self) -> str:
        """
        Says why nothing can be saved.

        Returns:
            The reason, or empty when it can.

        """
        names = [
            mesh.name()
            for mesh in self.meshes_to_save()
        ]
        if not names:
            return "There are no skinned meshes to save"
        if not all(names):
            return "One of the meshes has no name, and weights are loaded by name"
        return ""

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _load_mesh(
        file_mesh: Any,
        skin: Any,
        bones: dict[str, Any],
        layer_name: str,
    ) -> tuple[int, int, int]:
        """
        Puts the weights of one mesh of the file on a new layer.

        Args:
            file_mesh: The mesh of the file.
            skin: The skin trait.
            bones: {name: bone item} of the scene.
            layer_name: What to call the layer.

        Returns:
            How many vertices were left out as the counts are different, had no weights,
            and were held back.

        """
        skinning = skinned_alive.library("skinning")
        sampling = skinned_alive.library("surface_sampling")
        mesh = skin.item().trait("deformer").mesh()
        positions = skinning.rest_positions(mesh=mesh)

        # -- Two names in the file may be one bone here, so they are added up
        found, kept = {}, []
        for column, name in enumerate(file_mesh.bones):
            if name in bones:
                found.setdefault(bones[name], []).append(column)
        for columns in found.values():
            kept.append(file_mesh.rows[:, columns].sum(axis=1))
        rows = np.column_stack(kept) if kept else np.zeros((len(file_mesh.rows), 0))

        topology = skinned_alive.library("weight_files").topology(mesh=mesh)
        is_same = len(positions) == len(rows) and topology == file_mesh.topology
        if is_same or preferences.get_preference(preference_id=METHOD) == "vertex_id":
            count = min(len(positions), len(rows))
            left_out = len(positions) - count
            rows = rows[:count]
        elif len(rows):
            # -- It is the same object and not a layer over it, so nothing faces away
            left_out = 0
            rows = sampling.sample(
                source=sampling.source(positions=file_mesh.positions, triangles=file_mesh.triangles),
                points=positions,
            ).blended(rows=rows)
        else:
            left_out = len(positions)
        rows, has_weight = sampling.normalised(rows=rows)
        vertices = np.flatnonzero(has_weight)

        skinning.add_layer(
            skins=[skin],
            layer_name=layer_name,
            layer_type="override",
        )

        # -- A locked weight keeps the value it has on a layer, which on a new one is none.
        # -- So wherever there is a lock the layer starts as what is below it.
        used = [
            bone
            for bone in skin.bones()
            if bone is not None
        ]
        is_locked = skin.locked_weights_for(vertices=vertices, bones=used).any(axis=1)
        snapshot = skin.weights_snapshot()
        started = snapshot.weights
        locked = vertices[is_locked]
        locked = locked[locked < len(started)]
        if len(locked):
            started[locked] = skin.resolved_weights_array()[locked]
            skin.restore_weights(snapshot=snapshot, vertices=locked)

        held_back = skinning.write_rows(
            skin=skin,
            vertices=vertices,
            bones=list(found),
            rows=rows[vertices],
        )
        return left_out, int(np.count_nonzero(~has_weight)), len(held_back)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _layer_name(path: str, skins: list) -> str:
        """
        Names the new layer after the file.

        Args:
            path: The file path.
            skins: The skin traits which get the layer.

        Returns:
            A name none of them have a layer of.

        """
        name = os.path.splitext(os.path.basename(path))[0] or "weights"
        result, number = name, 2
        while any(
            skin.has_layer(result)
            for skin in skins
        ):
            result, number = f"{name}_{number}", number + 1
        return result

    # ------------------------------------------------------------------------------------------------------------------
    def _start_path(self) -> str:
        """
        Gives where a file window starts.

        Returns:
            The last file, or one beside the scene.

        """
        if self._last_path:
            return self._last_path
        scene_path = self.application().filepath()
        extension = skinned_alive.library("weight_files").extension
        return f"{os.path.splitext(scene_path)[0]}{extension}" if scene_path else ""

    # ------------------------------------------------------------------------------------------------------------------
    def _refuse(self, text: str) -> None:
        """
        Says why nothing was done.

        Args:
            text: The reason.

        """
        self.send_message(text=text, kind=skinned_alive.MessageKind.REFUSAL)


# ----------------------------------------------------------------------------------------------------------------------
def _count_text(count: int) -> str:
    """
    Says how many meshes there are.

    Args:
        count: How many.

    Returns:
        Such as "1 mesh".

    """
    return "1 mesh" if count == 1 else f"{count} meshes"

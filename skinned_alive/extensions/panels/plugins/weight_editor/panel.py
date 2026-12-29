"""
The Weight Editor panel: a table of the weights of the selected vertices, with a
row per vertex and a column per bone, on the active layer of each skin.

The table is weight_table.WeightTableWidget, which knows nothing of skins. What
it shows and what an edit does comes from weight_source.SkinWeightSource. This
file joins the two and keeps the table up to date.
"""
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
from Qt import QtCore, QtGui, QtWidgets

import skinned_alive
from skinned_alive import constants, preferences, resources
from skinned_alive.ui.widgets.supporting import theme
from . import weight_table
from .weight_source import SkinWeightSource


# ----------------------------------------------------------------------------------------------------------------------
class WeightEditorPanel(skinned_alive.Panel):
    """
    Shows the weights of the selected vertices as numbers which can be changed.
    With none selected it shows every vertex of every skin.

    Its locks are those of the skins, so they are the same as in the Bone List
    and the viewport, and can be undone.
    """

    identifier = "weight_editor"
    label = "Weight Editor"
    icon = resources.icon("table")
    menu_path = "Window/Panels/Weight Editor"
    expose_to_domains = ["skinning"]
    required_libraries = ["skinning"]

    default_area = QtCore.Qt.BottomDockWidgetArea
    starts_floating = True
    floating_size = QtCore.QSize(900, 600)

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application, parent=None):
        """
        Builds the table for the scene of the application.

        Args:
            application: The App whose scene to show.
            parent: The parent widget.

        """
        super().__init__(
            application=application,
            parent=parent,
        )
        self._source = SkinWeightSource()

        # -- What the rows and columns shown stand for, or None before any are
        self._structure: list[tuple] | None = None

        # -- True while this changes the skins itself, which it does not need to
        # -- be told of
        self._writing = False

        self._table = weight_table.WeightTableWidget(
            accent=theme.domain_colour(self.expose_to_domains),
            heat_ramp=self._heat_ramp(),
            row_noun=("vertex", "vertices"),
            parent=self,
        )
        self._table.edit_started.connect(self._on_edit_started)
        self._table.values_previewed.connect(self._on_previewed)
        self._table.values_committed.connect(self._on_committed)
        self._table.edit_cancelled.connect(self._on_cancelled)
        self._table.locks_changed.connect(self._on_locks_changed)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._table)

        # -- One change can emit many signals, so refresh once they are over
        self._refresh_timer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self._refresh)

        self.listen(
            signal=preferences.Preferences.changed,
            slot=self._on_preference_changed,
        )
        self._refresh()

    # -- The heatmap
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _heat_ramp() -> list[QtGui.QColor]:
        """
        Gives the colours of the heatmap, which are those the viewport shows weights
        with.

        Returns:
            The colours from no weight to all of it.

        """
        return [
            QtGui.QColor.fromRgbF(*colour)
            for colour in skinned_alive.library("skinning").heat_ramp()
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def _on_preference_changed(self, preference_id: str, *args: Any) -> None:
        """
        Shows a change to one of the colours of the heatmap.

        Args:
            preference_id: The id of the preference which changed.
            *args: Anything else the signal passes, which is not used.

        """
        if skinned_alive.library("skinning").is_heat_ramp_preference(preference_id=preference_id):
            self._table.set_heat_ramp(ramp=self._heat_ramp())

    # -- State
    # ------------------------------------------------------------------------------------------------------------------
    def state(self) -> dict:
        """
        Gives the switches of the table.

        Returns:
            A dictionary which can be saved as JSON.

        """
        return self._table.view_state()

    # ------------------------------------------------------------------------------------------------------------------
    def restore_state(self, state: dict) -> None:
        """
        Puts back what state gave. Anything missing or unknown is left as it is.

        Args:
            state: The dictionary given by state.

        """
        self._table.set_view_state(state)

    # -- What is shown
    # ------------------------------------------------------------------------------------------------------------------
    def _refresh(self) -> None:
        """
        Reads the weights and locks, and shows them. The selected cells stay
        selected unless the rows or columns are others.

        """
        self._refresh_timer.stop()

        scene = self.application().scene()
        skinning = skinned_alive.library("skinning")
        found = skinning.skins_in_selection(selection=scene.selection())
        is_everything = not found
        if is_everything:
            found = skinning.skins_in_selection(
                selection=scene.selection(),
                everything_when_empty=True,
            )

        data = self._source.read(found=found)
        shown = self._table.data()
        structure = self._source.structure()
        if structure == self._structure and self._labels(data=data) == self._labels(data=shown):
            shown.row_locks[:] = data.row_locks
            shown.column_locks[:] = data.column_locks
            shown.cell_locks[:] = data.cell_locks
            self._table.model().everything_changed()
            self._table.update_values(values=data.values)
        else:
            self._table.set_data(data=data)
        self._structure = structure

        self._show_status(
            data=data,
            skin_count=len(found),
            is_everything=is_everything,
        )
        self._follow_scene(scene=scene)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _labels(data: weight_table.WeightTableData) -> tuple:
        """
        Gives the names a table shows, and how its bones are arranged.

        Args:
            data: What the table shows.

        Returns:
            Something to compare with that of another.

        """
        return data.column_labels, data.row_groups, data.column_parents.tolist()

    # ------------------------------------------------------------------------------------------------------------------
    def _show_status(self, data: weight_table.WeightTableData, skin_count: int, is_everything: bool) -> None:
        """
        Says what the rows are, in the title and below the table.

        Args:
            data: What the table shows.
            skin_count: How many skins the rows are of.
            is_everything: True when no vertices are selected.

        """
        if not skin_count:
            self._table.set_status("There are no skins")
            self.set_subtitle("no skins")
            return

        vertices = f"{data.row_count()} {'vertex' if data.row_count() == 1 else 'vertices'}"
        skins = f"{skin_count} skin{'' if skin_count == 1 else 's'}"
        prefix = "Nothing selected, so showing all " if is_everything else ""
        self._table.set_status(f"{prefix}{vertices} of {skins}")
        self.set_subtitle(vertices)

    # ------------------------------------------------------------------------------------------------------------------
    def _follow_scene(self, scene: skinned_alive.Scene) -> None:
        """
        Listens to everything which changes what is shown.

        Args:
            scene: The scene.

        """
        self.follow(
            signals=[scene.item_added, scene.item_removed],
            slot=self._on_item_changed,
        )
        self.follow(
            signals=[scene.selection().changed],
            slot=self._on_selection_changed,
        )

        # -- Any skin can be one to show, and the names are those of the bones,
        # -- the meshes and the skins
        signals = [self.application().scene_changed]
        named = set()
        for item in scene.all_with_trait("skin"):
            skin = item.trait("skin")
            deformer = item.trait("deformer")
            signals += [skin.changed, skin.locks_changed, deformer.changed]
            named.update([item, deformer.mesh(), *skin.bones()])

        for item in named - {None}:
            signals.append(item.trait(constants.DEFAULT_TRAIT).name_changed)
            if item.has_trait("bone"):
                signals.append(item.trait("hierarchical").parent_changed)

        self.follow(
            signals=signals,
            slot=self._on_changed,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_changed(self, *args: Any) -> None:
        """
        Refreshes when something shown has changed, unless the table did it.

        Args:
            *args: Whatever the signal passes, which is not used.

        """
        if not self._writing:
            self._refresh_timer.start()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_item_changed(self, item: skinned_alive.Item) -> None:
        """
        Refreshes when a skin joins or leaves the scene.

        Args:
            item: The item which did.

        """
        if item.has_trait("skin"):
            self._refresh_timer.start()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_selection_changed(self, type_identifier: str) -> None:
        """
        Shows the vertices which are now selected.

        Args:
            type_identifier: The type of the selection which changed.

        """
        if type_identifier == "vertices":
            self._refresh_timer.start()

    # -- What the user does
    # ------------------------------------------------------------------------------------------------------------------
    @contextmanager
    def _own_changes(self) -> Iterator[None]:
        """
        Changes made to the skins inside this do not refresh the table.

        Yields:
            Nothing.

        """
        self._writing = True
        try:
            yield
        finally:
            self._writing = False

    # ------------------------------------------------------------------------------------------------------------------
    def _on_edit_started(self) -> None:
        """
        Notes the weights as they are, before the selected cells change.

        """
        rows, columns = self._table.selected_cells()
        self._source.begin(
            rows=rows,
            columns=columns,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_previewed(self, rows: np.ndarray) -> None:
        """
        Gives a step of an edit to the skins, and shows what became of it.

        Args:
            rows: The rows being edited.

        """
        model = self._table.model()
        with self._own_changes():
            values, limited = self._source.preview(wanted=self._table.values()[rows])
        model.limited[rows] |= limited
        self._table.update_values(
            values=values,
            rows=rows,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_committed(self, rows: np.ndarray, before: np.ndarray, after: np.ndarray) -> None:
        """
        Records an edit which is finished.

        Args:
            rows: The rows which were edited.
            before: What they were.
            after: What they are now.

        """
        with self._own_changes():
            self._source.commit(after=after)

    # ------------------------------------------------------------------------------------------------------------------
    def _on_cancelled(self, rows: np.ndarray) -> None:
        """
        Puts the weights back when an edit is cancelled.

        Args:
            rows: The rows which were being edited.

        """
        with self._own_changes():
            self._source.cancel()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_locks_changed(self, kind: str, indices: Any, locked: bool) -> None:
        """
        Locks or unlocks what the user did in the table. A bone is locked on
        every skin in the scene, as it is from the Bone List.

        Args:
            kind: What was locked: "row", "column" or "cell".
            indices: The rows or the columns, or the (rows, columns) of cells.
            locked: True if it was locked.

        """
        if kind == "row":
            self._source.set_rows_locked(
                rows=indices,
                locked=locked,
            )
        elif kind == "column":
            self._source.set_columns_locked(
                columns=indices,
                locked=locked,
                skins=[
                    item.trait("skin")
                    for item in self.application().scene().all_with_trait("skin")
                ],
            )
        else:
            rows, columns = indices
            self._source.set_cells_locked(
                rows=rows,
                columns=columns,
                locked=locked,
            )

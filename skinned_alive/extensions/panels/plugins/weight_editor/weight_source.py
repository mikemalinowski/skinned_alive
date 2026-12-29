"""
Reads the weights and locks of skins as a table, and writes edits of that table
back. It knows nothing of widgets or signals, which belong to the panel.

What an edit does to the rest of a row is decided by the Four Rules of the skin
trait, as it is for every other way of changing weights.
"""
import weakref
from collections.abc import Iterator, Sequence
from typing import Any, NamedTuple

import numpy as np

import skinned_alive
from . import weight_table

# -- How far apart two weights are before they count as different
EPSILON = 1e-6


# ----------------------------------------------------------------------------------------------------------------------
class Block(NamedTuple):
    """
    The rows of one skin.
    """

    # -- A weakref to the skin trait
    skin: weakref.ref
    layer_name: str

    # -- The vertex on each row
    vertices: np.ndarray
    start: int
    stop: int

    # -- The column in the table of each bone the skin has
    columns: np.ndarray


# ----------------------------------------------------------------------------------------------------------------------
class Edit(NamedTuple):
    """
    An edit which is being made, with everything as it was before.
    """

    # -- The rows being edited, their weights, and which of their cells are being
    # -- set
    rows: np.ndarray
    before: np.ndarray
    edited: np.ndarray

    # -- Every weight of each block, as [(skin trait, snapshot), ...]
    originals: list[tuple]


# ----------------------------------------------------------------------------------------------------------------------
class SkinWeightSource:
    """
    The table of some vertices of some skins: a row for each vertex of each skin
    and a column for each bone those skins use, on the active layer of each. A
    cell for a bone the skin of that row does not use is not available.

    Skins and bones are held weakly.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self):
        """
        Starts with no rows and no columns.

        """
        self._blocks: list[Block] = []
        self._bones: list[weakref.ref] = []
        self._edit: Edit | None = None

    # -- Reading
    # ------------------------------------------------------------------------------------------------------------------
    def read(self, found: list[tuple]) -> weight_table.WeightTableData:
        """
        Changes which vertices the table is of, and reads it.

        Args:
            found: The (skin trait, vertex ids) pairs to show, as given by
                skins_in_selection.

        Returns:
            Everything the table shows.

        """
        # -- The columns are in the order the bones are first met
        column_of: dict[skinned_alive.Item, int] = {}
        self._blocks = []
        start = 0
        for skin, vertices in found:
            columns = [
                column_of.setdefault(bone, len(column_of))
                for bone in skin.bones()
                if bone is not None
            ]
            self._blocks.append(
                Block(
                    skin=weakref.ref(skin),
                    layer_name=skin.active_layer(),
                    vertices=vertices,
                    start=start,
                    stop=start + len(vertices),
                    columns=np.asarray(columns, dtype=np.int64),
                ),
            )
            start += len(vertices)

        bones = list(column_of)
        self._bones = [
            weakref.ref(bone)
            for bone in bones
        ]

        available = np.zeros((start, len(bones)), dtype=bool)
        for block in self._blocks:
            available[block.start:block.stop, block.columns] = True

        row_locks, column_locks, cell_locks = self._locks()

        # -- There is no row_sum, as the skin trait decides what an edit does to
        # -- the rest of the row
        return weight_table.WeightTableData(
            values=self.values(rows=np.arange(start)),
            row_labels=[
                str(vertex)
                for block in self._blocks
                for vertex in block.vertices
            ],
            column_labels=[
                bone.name() or bone.guid()
                for bone in bones
            ],
            row_groups=self._row_groups(),
            column_parents=np.array(
                [
                    column_of.get(bone.trait("hierarchical").parent(), -1)
                    for bone in bones
                ],
                dtype=np.int64,
            ),
            row_locks=row_locks,
            column_locks=column_locks,
            cell_locks=cell_locks,
            available=available,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def structure(self) -> list[tuple]:
        """
        Gives what the rows and columns stand for. While this is equal, only the
        values and locks of the table can have changed.

        Returns:
            The skin, layer, vertices and bones of each block.

        """
        return [
            (
                block.skin,
                block.layer_name,
                block.vertices.tobytes(),
                [
                    self._bones[column]
                    for column in block.columns
                ],
            )
            for block in self._blocks
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def values(self, rows: np.ndarray) -> np.ndarray:
        """
        Reads the weights of some rows from the skins.

        Args:
            rows: The rows, sorted.

        Returns:
            One row for each of them and one column per bone.

        """
        values = np.zeros((len(rows), len(self._bones)), dtype=np.float64)
        for skin, block, inside in self._blocks_of(rows=rows):
            bones = self._bones_of(block=block)
            values[np.ix_(inside, block.columns)] = skin.weights_for(
                vertices=block.vertices[rows[inside] - block.start],
                bones=bones,
                layer_name=block.layer_name,
            )
        return values

    # ------------------------------------------------------------------------------------------------------------------
    def _blocks_of(self, rows: np.ndarray) -> Iterator[tuple[Any, Block, np.ndarray]]:
        """
        Goes through the skins some rows belong to.

        Args:
            rows: The rows, sorted.

        Yields:
            The skin trait, its block, and which places in rows are in it.

        """
        for block in self._blocks:
            skin = block.skin()
            inside = np.flatnonzero((rows >= block.start) & (rows < block.stop))
            if skin is not None and len(inside):
                yield skin, block, inside

    # ------------------------------------------------------------------------------------------------------------------
    def _bones_of(self, block: Block) -> list[skinned_alive.Item]:
        """
        Gives the bones of a block, in the order of its columns.

        Args:
            block: The block.

        Returns:
            The bones.

        """
        return [
            self._bones[column]()
            for column in block.columns
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def _row_groups(self) -> list[tuple[str, int, int]]:
        """
        Gives the label of each block: its mesh and its layer. The skin is named
        too when the mesh has several.

        Returns:
            The (label, first row, row after the last) of each block.

        """
        items = [
            block.skin().item()
            for block in self._blocks
        ]
        meshes = [
            item.trait("deformer").mesh()
            for item in items
        ]
        groups = []
        for block, item, mesh in zip(self._blocks, items, meshes):
            label = mesh.name() or mesh.guid()
            if meshes.count(mesh) > 1:
                label = f"{label} · {item.name() or item.guid()}"
            groups.append((f"{label}  ({block.layer_name})", block.start, block.stop))
        return groups

    # -- Editing
    # ------------------------------------------------------------------------------------------------------------------
    def begin(self, rows: np.ndarray, columns: np.ndarray) -> None:
        """
        Starts an edit of some cells, noting the weights as they are.

        Args:
            rows: The row of each cell.
            columns: The column of each cell.

        """
        touched, place = np.unique(rows, return_inverse=True)
        edited = np.zeros((len(touched), len(self._bones)), dtype=bool)
        edited[place, columns] = True

        self._edit = Edit(
            rows=touched,
            before=self.values(rows=touched),
            edited=edited,
            originals=[
                (skin, skin.weights_snapshot(layer_name=block.layer_name))
                for skin, block, _ in self._blocks_of(rows=touched)
            ],
        )

    # ------------------------------------------------------------------------------------------------------------------
    def preview(self, wanted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Changes the skins to one step of the edit, without recording it. Each
        step starts from the weights before the edit, so dragging a cell up to
        one and back again gives the other bones their weights back.

        Args:
            wanted: What the rows being edited should become, with one column
                per bone. Only the cells of the edit are used.

        Returns:
            The weights the rows now have, and which rows could not be given
            what was wanted.

        """
        edit = self._edit
        wanted = np.clip(wanted, 0.0, 1.0)

        with skinned_alive.undo_suspended():
            for (skin, snapshot), (_, block, inside) in zip(edit.originals, self._blocks_of(rows=edit.rows)):
                skin.restore_weights(
                    snapshot=snapshot,
                    vertices=block.vertices[edit.rows[inside] - block.start],
                )
            self._write(
                rows=edit.rows,
                values=wanted,
                is_set=edit.edited,
            )

        result = self.values(rows=edit.rows)
        limited = (edit.edited & (np.abs(result - wanted) > EPSILON)).any(axis=1)
        return result, limited

    # ------------------------------------------------------------------------------------------------------------------
    def commit(self, after: np.ndarray) -> None:
        """
        Finishes the edit, as one undo step.

        Args:
            after: What the rows being edited should become, with one column per
                bone.

        """
        edit = self._edit
        self.cancel()

        changed = (after != edit.before).any(axis=1)
        with skinned_alive.undo_chunk("Edit weights"):
            self._write(rows=edit.rows[changed], values=after[changed])

    # ------------------------------------------------------------------------------------------------------------------
    def cancel(self) -> None:
        """
        Ends the edit and puts back the weights from before it, exactly.

        """
        with skinned_alive.undo_suspended():
            for skin, snapshot in self._edit.originals:
                skin.restore_weights(snapshot=snapshot)
        self._edit = None

    # ------------------------------------------------------------------------------------------------------------------
    def _write(self, rows: np.ndarray, values: np.ndarray, is_set: np.ndarray | None = None) -> None:
        """
        Gives some rows to the skins.

        Args:
            rows: The rows, sorted.
            values: Their weights, with one column per bone.
            is_set: Which of those weights to set, or None for all of them.

        """
        for skin, block, inside in self._blocks_of(rows=rows):
            skin.edit_weights(
                vertices=block.vertices[rows[inside] - block.start],
                bones=self._bones_of(block=block),
                weights=values[np.ix_(inside, block.columns)],
                layer_name=block.layer_name,
                is_set=None if is_set is None else is_set[np.ix_(inside, block.columns)],
            )

    # -- Locks
    # ------------------------------------------------------------------------------------------------------------------
    def set_rows_locked(self, rows: np.ndarray, locked: bool) -> None:
        """
        Locks or unlocks the vertices of some rows on their skins, as one undo
        step.

        Args:
            rows: The rows.
            locked: True to lock them.

        """
        rows = np.unique(rows)
        with skinned_alive.undo_chunk("Lock vertices" if locked else "Unlock vertices"):
            for skin, block, inside in self._blocks_of(rows=rows):
                skin.set_vertices_locked(
                    vertices=block.vertices[rows[inside] - block.start],
                    locked=locked,
                )

    # ------------------------------------------------------------------------------------------------------------------
    def set_columns_locked(self, columns: np.ndarray, locked: bool, skins: Sequence[Any]) -> None:
        """
        Locks or unlocks the bones of some columns, as one undo step.

        Args:
            columns: The columns.
            locked: True to lock them.
            skins: The skin traits to lock them on.

        """
        with skinned_alive.undo_chunk("Lock bones" if locked else "Unlock bones"):
            for column in columns:
                bone = self._bones[column]()
                if bone is None:
                    continue
                for skin in skins:
                    skin.set_bone_locked(
                        bone=bone,
                        locked=locked,
                    )

    # ------------------------------------------------------------------------------------------------------------------
    def set_cells_locked(self, rows: np.ndarray, columns: np.ndarray, locked: bool) -> None:
        """
        Locks or unlocks single weights on their skins, as one undo step.

        Args:
            rows: The row of each cell.
            columns: The column of each cell.
            locked: True to lock them.

        """
        rows, columns = np.asarray(rows), np.asarray(columns)
        with skinned_alive.undo_chunk("Lock weights" if locked else "Unlock weights"):
            for column in np.unique(columns):
                bone = self._bones[column]()
                if bone is None:
                    continue

                rows_of_bone = np.unique(rows[columns == column])
                for skin, block, inside in self._blocks_of(rows=rows_of_bone):
                    skin.set_cells_locked(
                        vertices=block.vertices[rows_of_bone[inside] - block.start],
                        bone=bone,
                        locked=locked,
                    )

    # ------------------------------------------------------------------------------------------------------------------
    def _locks(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Reads what is locked. A bone which is locked on only some of the skins
        which use it has the cells of those skins locked, and not its column.

        Returns:
            Which rows, which columns and which cells are locked.

        """
        row_count = self._blocks[-1].stop if self._blocks else 0
        rows = np.zeros(row_count, dtype=bool)
        cells = np.zeros((row_count, len(self._bones)), dtype=bool)
        used_by = np.zeros(len(self._bones), dtype=np.int64)
        locked_by = np.zeros(len(self._bones), dtype=np.int64)

        for block in self._blocks:
            skin = block.skin()
            bones = self._bones_of(block=block)
            rows[block.start:block.stop] = np.isin(block.vertices, skin.locked_vertices())

            is_locked = np.array(
                [
                    skin.is_bone_locked(bone)
                    for bone in bones
                ],
                dtype=bool,
            )
            used_by[block.columns] += 1
            locked_by[block.columns] += is_locked
            cells[block.start:block.stop, block.columns] = is_locked

        columns = (used_by > 0) & (locked_by == used_by)
        cells[:, columns] = False

        for block in self._blocks:
            skin = block.skin()
            for bone, column in zip(self._bones_of(block=block), block.columns):
                cells[block.start:block.stop, column] |= np.isin(block.vertices, skin.locked_cells(bone=bone))

        return rows, columns, cells

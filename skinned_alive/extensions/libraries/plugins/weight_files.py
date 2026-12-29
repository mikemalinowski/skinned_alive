"""
Reads and writes weights files, which are JSON, and gathers what goes in them.
"""
import contextlib
import hashlib
import json
import os
import tempfile
from typing import Any, NamedTuple

import numpy as np

import skinned_alive

EXTENSION = ".weights"

# -- What the file says it is, and the version which is written and read
FORMAT = "skinned_alive_weights"
VERSION = 1

# -- How many decimals are kept
WEIGHT_DECIMALS = 7
POSITION_DECIMALS = 6


# ----------------------------------------------------------------------------------------------------------------------
class WeightsFileError(ValueError):
    """
    Raised with what to tell the user about a file which can not be used.
    """


# ----------------------------------------------------------------------------------------------------------------------
class MeshWeights(NamedTuple):
    """
    The weights of one mesh, and enough of its shape to put them on another.
    """
    name: str
    topology: str
    bones: list[str]

    # -- One row per vertex and one column per bone
    rows: np.ndarray

    # -- Where the vertices are in the world at rest, and the triangles between them
    positions: np.ndarray
    triangles: np.ndarray


# ----------------------------------------------------------------------------------------------------------------------
def topology_fingerprint(vertex_count: int, face_sizes: np.ndarray, face_vertices: np.ndarray) -> str:
    """
    Makes something which is the same for two meshes when their vertices are in the same
    order. Where the vertices are makes no difference.

    Args:
        vertex_count: How many vertices there are.
        face_sizes: How many corners each face has.
        face_vertices: The vertex of each corner.

    Returns:
        The fingerprint.

    """
    fingerprint = hashlib.sha256()
    for numbers in ([vertex_count], face_sizes, face_vertices):
        fingerprint.update(np.asarray(numbers, dtype="<i8").tobytes())
    return fingerprint.hexdigest()


# ----------------------------------------------------------------------------------------------------------------------
def write(path: str, meshes: list[MeshWeights]) -> None:
    """
    Writes a file. It is written beside the old one and then swapped with it, so a
    failure never damages what was there.

    Args:
        path: The file path.
        meshes: What to write.

    """
    data = {
        "format": FORMAT,
        "version": VERSION,
        "meshes": [
            _mesh_to_data(mesh=mesh)
            for mesh in meshes
        ],
    }
    handle, temporary_path = tempfile.mkstemp(
        dir=os.path.dirname(os.path.abspath(path)),
        suffix=".tmp",
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            json.dump(data, file, separators=(",", ":"), allow_nan=False)
        os.replace(temporary_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(temporary_path)
        raise


# ----------------------------------------------------------------------------------------------------------------------
def read(path: str) -> list[MeshWeights]:
    """
    Reads a file, and checks all of it.

    Args:
        path: The file path.

    Returns:
        The meshes. A WeightsFileError is raised when it can not be used, and an OSError
        when it can not be read.

    """
    try:
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
    except (ValueError, RecursionError) as error:
        raise WeightsFileError("That is not a weights file, or it is damaged") from error

    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise WeightsFileError("That is not a weights file")
    if data.get("version") != VERSION:
        raise WeightsFileError("That weights file is from another version, which can not be read")
    try:
        return [
            _mesh_from_data(data=mesh_data)
            for mesh_data in data["meshes"]
        ]
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise WeightsFileError("That weights file is damaged, as its contents do not agree") from error


# ----------------------------------------------------------------------------------------------------------------------
def _mesh_to_data(mesh: MeshWeights) -> dict:
    """
    Makes what is written for a mesh.

    Args:
        mesh: The mesh.

    Returns:
        What can be written as JSON.

    """
    # -- As lists first, as numpy's numbers are slow to go through one at a time
    vertices, columns = np.nonzero(mesh.rows)
    weights = np.round(mesh.rows[vertices, columns].astype(np.float64), WEIGHT_DECIMALS)
    pairs = [
        []
        for _ in range(len(mesh.rows))
    ]
    for vertex, column, weight in zip(vertices.tolist(), columns.tolist(), weights.tolist()):
        pairs[vertex].append([column, weight])
    return {
        "name": mesh.name,
        "vertex_count": len(mesh.rows),
        "topology": mesh.topology,
        "bones": mesh.bones,
        "weights": pairs,
        "positions": np.round(mesh.positions, POSITION_DECIMALS).tolist(),
        "triangles": mesh.triangles.tolist(),
    }


# ----------------------------------------------------------------------------------------------------------------------
def _mesh_from_data(data: dict) -> MeshWeights:
    """
    Reads one mesh, raising an error if any of it does not fit the rest.

    Args:
        data: What was written for it.

    Returns:
        The mesh.

    """
    name, topology, bones = data["name"], data["topology"], data["bones"]
    _require(isinstance(name, str) and isinstance(topology, str) and isinstance(bones, list))
    _require(all(
        isinstance(bone, str)
        for bone in bones
    ))

    count = data["vertex_count"]
    positions = np.array(data["positions"], dtype=np.float64).reshape(-1, 3)
    _require(isinstance(count, int) and len(positions) == count == len(data["weights"]))
    _require(np.isfinite(positions).all())

    triangles = _whole_numbers(values=data["triangles"]).reshape(-1, 3)
    _require(((triangles >= 0) & (triangles < count)).all())

    vertices, columns, weights = [], [], []
    for vertex, pairs in enumerate(data["weights"]):
        for column, weight in pairs:
            vertices.append(vertex)
            columns.append(column)
            weights.append(weight)
    columns = _whole_numbers(values=columns)
    weights = np.array(weights, dtype=np.float64)
    _require(((columns >= 0) & (columns < len(bones))).all())
    _require((np.isfinite(weights) & (weights >= 0.0)).all())

    rows = np.zeros((count, len(bones)))
    np.add.at(rows, (np.array(vertices, dtype=np.int64), columns), weights)
    return MeshWeights(
        name=name,
        topology=topology,
        bones=bones,
        rows=rows,
        positions=positions,
        triangles=triangles,
    )


# ----------------------------------------------------------------------------------------------------------------------
def _whole_numbers(values: list) -> np.ndarray:
    """
    Makes an array of numbers which must be whole.

    Args:
        values: The numbers.

    Returns:
        The array.

    """
    numbers = np.array(values)
    _require(not numbers.size or np.issubdtype(numbers.dtype, np.integer))
    return numbers.astype(np.int64)


# ----------------------------------------------------------------------------------------------------------------------
def _require(condition: Any) -> None:
    """
    Raises an error unless something is true.

    Args:
        condition: What must be.

    """
    if not condition:
        raise ValueError("The contents do not agree")


# ----------------------------------------------------------------------------------------------------------------------
class WeightFilesLibrary(skinned_alive.Library):
    """
    Saves weights by the names of meshes and bones, for whatever needs them outside of the
    scene: the Weight Files tool, and Pull Skin in Maya.
    """
    identifier = "weight_files"
    required_libraries = ["skinning", "surface_sampling"]

    # -- Here as well, as a plugin only has the library and not its module
    extension = EXTENSION
    error = WeightsFileError

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def read(path: str) -> list[MeshWeights]:
        """
        Reads a file, and checks all of it.

        Args:
            path: The file path.

        Returns:
            The meshes. The error of this library is raised when it can not be used, and
            an OSError when it can not be read.

        """
        return read(path=path)

    # ------------------------------------------------------------------------------------------------------------------
    def save(self, path: str, meshes: list) -> None:
        """
        Saves meshes to a file. An OSError is raised when it can not be written, which
        leaves what was there as it is.

        Args:
            path: The file path.
            meshes: The mesh items, which must have a skin and a name.

        """
        write(
            path=path,
            meshes=[
                self.mesh_weights(mesh=mesh)
                for mesh in meshes
            ],
        )

    # ------------------------------------------------------------------------------------------------------------------
    def mesh_weights(self, mesh: Any) -> MeshWeights:
        """
        Gathers what is saved for a mesh: the weights of its first skin, with every layer
        combined.

        Args:
            mesh: The mesh item.

        Returns:
            Its weights and its shape.

        """
        skinning = skinned_alive.library("skinning")
        positions = skinning.rest_positions(mesh=mesh)
        bones, rows = skinning.resolved_rows(
            skin=skinning.skins_on_mesh(mesh=mesh)[0],
            vertices=np.arange(len(positions)),
        )
        is_used = rows.any(axis=0)
        return MeshWeights(
            name=mesh.name(),
            topology=self.topology(mesh=mesh),
            bones=[
                bone.name()
                for bone, used in zip(bones, is_used)
                if used
            ],
            rows=rows[:, is_used],
            positions=positions,
            triangles=skinned_alive.library("surface_sampling").triangles(mesh=mesh),
        )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def topology(mesh: Any) -> str:
        """
        Gives the fingerprint of a mesh.

        Args:
            mesh: The mesh item.

        Returns:
            The fingerprint.

        """
        mesh_data = mesh.trait("mesh").get_mesh_data()
        return topology_fingerprint(
            vertex_count=len(mesh_data.positions),
            face_sizes=mesh_data.face_vertex_counts,
            face_vertices=mesh_data.face_vertex_indices,
        )

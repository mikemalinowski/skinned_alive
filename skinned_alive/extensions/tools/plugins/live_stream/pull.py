"""
Answers an application which asks for the skins, with a file in the folder it looks in. The
connection is only ever used to ask, see protocol.py.
"""
import logging
import os
from typing import Any

import skinned_alive
from . import exchange, protocol

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------------------------------------------------
def skinned_meshes(scene: Any) -> list:
    """
    Finds every mesh with a skin, whether or not it is visible or selected.

    Args:
        scene: The scene.

    Returns:
        The mesh items.

    """
    skinning = skinned_alive.library("skinning")
    return [
        mesh
        for mesh in scene.items_with_traits(["mesh", "transform"])
        if skinning.skins_on_mesh(mesh=mesh)
    ]


# ----------------------------------------------------------------------------------------------------------------------
def answer(request: str, meshes: list) -> str:
    """
    Writes the weights of some meshes, or why that can not be done.

    Args:
        request: What the application knows the answer by.
        meshes: The mesh items.

    Returns:
        Why there are no weights, or empty when they were written.

    """
    files = skinned_alive.library("weight_files")
    path = os.path.join(protocol.exchange_folder(), request)
    problem = _problem(meshes=meshes)
    try:
        os.makedirs(protocol.exchange_folder(), exist_ok=True)
        exchange.remove_old_files()
        if not problem:
            files.save(path=f"{path}{files.extension}", meshes=meshes)
            return ""
    except Exception as error:
        # -- Whatever it is, the application is still waiting for an answer
        log.exception("The skins could not be written")
        problem = f"The skins could not be written: {getattr(error, 'strerror', None) or error}"

    try:
        _write_reason(path=path, reason=problem)
    except OSError:
        log.exception("The application could not be told why there are no skins")
    return problem


# ----------------------------------------------------------------------------------------------------------------------
def _problem(meshes: list) -> str:
    """
    Says why some meshes can not be written.

    Args:
        meshes: The mesh items.

    Returns:
        The reason, or empty when they can.

    """
    if not meshes:
        return "There are no skinned meshes in the scene"
    if not all(
        mesh.name()
        for mesh in meshes
    ):
        return "One of the skinned meshes has no name, and weights are matched by name"
    return ""


# ----------------------------------------------------------------------------------------------------------------------
def _write_reason(path: str, reason: str) -> None:
    """
    Writes why there are no weights. It gets its name once it is whole, as the application
    may look at any time.

    Args:
        path: The path of the answer, without an extension.
        reason: The reason.

    """
    with open(f"{path}.tmp", "w", encoding="utf-8") as file:
        file.write(reason)
    os.replace(f"{path}.tmp", f"{path}{protocol.REASON_EXTENSION}")

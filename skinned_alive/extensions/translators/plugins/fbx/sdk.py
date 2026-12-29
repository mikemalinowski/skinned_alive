"""
Finds the Autodesk FBX module. Everything in this plugin gets it from here:

    from .sdk import fbx

The modules are in vendor/, one for each version of Python, and Python picks the
one which matches. If there is none, this raises and only this translator is left
out.
"""
import gc
import os
import sys

import skinned_alive

_VENDOR_FOLDER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(skinned_alive.__file__))),
    "vendor",
)

# -- At the end of the path, so that an fbx module which is already installed is
# -- used instead
if _VENDOR_FOLDER not in sys.path:
    sys.path.append(_VENDOR_FOLDER)

import fbx


# ----------------------------------------------------------------------------------------------------------------------
class FbxFileError(Exception):
    """
    Raised when a file cannot be read or written, with a message for the user.
    """


# ----------------------------------------------------------------------------------------------------------------------
def create_manager() -> fbx.FbxManager:
    """
    Makes the manager which owns everything else the SDK makes. Call Destroy on
    it when done, after which nothing made with it can be used.

    Returns:
        The manager.

    """
    # -- The Python objects of an earlier file can outlive it, until Python looks
    # -- for objects which only refer to each other. The SDK would then hand one
    # -- of them back for something new which has the same address in memory, and
    # -- we would read a texture and be given a material.
    gc.collect()

    manager = fbx.FbxManager.Create()
    manager.SetIOSettings(fbx.FbxIOSettings.Create(manager, "IOSRoot"))
    return manager


# ----------------------------------------------------------------------------------------------------------------------
def read_file(manager: fbx.FbxManager, filepath: str) -> fbx.FbxScene:
    """
    Reads a file into an SDK scene.

    Args:
        manager: The manager to make the scene with.
        filepath: The file to read.

    Returns:
        The scene. An FbxFileError is raised if the file cannot be read.

    """
    importer = fbx.FbxImporter.Create(manager, "")
    scene = fbx.FbxScene.Create(manager, "")
    try:
        if not importer.Initialize(filepath, -1, manager.GetIOSettings()) or not importer.Import(scene):
            raise FbxFileError(f"{filepath} could not be read: {importer.GetStatus().GetErrorString()}")
    finally:
        importer.Destroy()
    return scene


# ----------------------------------------------------------------------------------------------------------------------
def write_file(manager: fbx.FbxManager, scene: fbx.FbxScene, filepath: str) -> None:
    """
    Writes an SDK scene to a file, as binary FBX.

    Args:
        manager: The manager the scene was made with.
        scene: The scene to write.
        filepath: The file to write. An FbxFileError is raised if it cannot be.

    """
    exporter = fbx.FbxExporter.Create(manager, "")
    try:
        if not exporter.Initialize(filepath, -1, manager.GetIOSettings()) or not exporter.Export(scene):
            raise FbxFileError(f"The file could not be written: {exporter.GetStatus().GetErrorString()}")
    finally:
        exporter.Destroy()

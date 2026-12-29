"""
Opens, imports and exports .fbx files, using the Autodesk SDK. See sdk.py for
where that is found.
"""
import os
import tempfile

import skinned_alive

from .fbx_to_scene import FbxToScene
from .scene_to_fbx import SceneToFbx
from .sdk import FbxFileError, create_manager, read_file, write_file


# ----------------------------------------------------------------------------------------------------------------------
class FbxTranslator(skinned_alive.Translator):
    """
    Reads and writes skeletons, transforms, meshes, skins, blendshapes and basic
    materials. Animation, constraints, cameras, lights, vertex colours and
    smoothing groups are not carried across in either direction.

    Files are opened at their bind pose, Y up and in centimetres.
    """

    identifier = "fbx"

    supported_read_filetypes: list[str] = [".fbx"]
    supported_write_filetypes: list[str] = [".fbx"]

    # -- Layers, locks and more are not in the file, so they are still unsaved
    remove_scene_dirty_flag = False

    # ------------------------------------------------------------------------------------------------------------------
    def load(self, filepath: str, scene: skinned_alive.Scene, **kwargs) -> bool:
        """
        Adds the contents of the file to the scene.

        Args:
            filepath: The file to read.
            scene: The scene to add the items to.

        Returns:
            True if the file was loaded, False if it could not be read.

        """
        filepath = os.path.abspath(filepath)
        if not os.path.isfile(filepath):
            self.messages.append(f"{filepath} does not exist")
            return False

        manager = create_manager()
        try:
            importer = FbxToScene(
                sdk_scene=read_file(manager=manager, filepath=filepath),
                scene=scene,
                folder=os.path.dirname(filepath),
            )
            importer.build()

        except FbxFileError as error:
            self.messages.append(str(error))
            return False

        finally:
            manager.Destroy()

        self.messages.extend(importer.messages)
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def save(
            self,
            filepath: str,
            scene: skinned_alive.Scene,
            save_only: list[skinned_alive.Item] | None = None,
            **kwargs,
    ) -> bool:
        """
        Writes the scene to the file. An existing file is only replaced once the
        new one has been written in full.

        Args:
            filepath: The file to write.
            scene: The scene to export.
            save_only: If given, only these items are written, along with the
                items above them and the bones of any skin.

        Returns:
            True if the file was written, False if it could not be.

        """
        filepath = os.path.abspath(filepath)
        temporary_path = None
        manager = create_manager()
        try:
            exporter = SceneToFbx(
                manager=manager,
                items=scene.all_items() if save_only is None else save_only,
            )
            sdk_scene = exporter.build()

            # -- In the same folder, so that swapping it in is only a rename
            handle, temporary_path = tempfile.mkstemp(
                suffix=".fbx",
                prefix=".exporting_",
                dir=os.path.dirname(filepath),
            )
            os.close(handle)
            write_file(manager=manager, scene=sdk_scene, filepath=temporary_path)
            os.replace(temporary_path, filepath)

        except (FbxFileError, OSError) as error:
            self.messages.append(f"{filepath} was not exported: {error}")
            return False

        finally:
            manager.Destroy()
            if temporary_path is not None and os.path.exists(temporary_path):
                os.remove(temporary_path)

        self.messages.extend(exporter.messages)
        return True

import skinned_alive
from skinned_alive import constants, resources


# ----------------------------------------------------------------------------------------------------------------------
class TextureTrait(skinned_alive.ItemTrait):
    """
    Describes a texture by the path of its image file.
    """

    identifier = 'texture'
    icon = resources.icon("texture")

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args, **kwargs):
        """
        Creates the texture with no file path.

        Args:
            *args: Passed on to ItemTrait.
            **kwargs: Passed on to ItemTrait.

        """
        super(TextureTrait, self).__init__(*args, **kwargs)
        self.item().trait(constants.DEFAULT_TRAIT).set_never_draw()

        self._filepath = ""

    # ------------------------------------------------------------------------------------------------------------------
    def filepath(self):
        """
        Returns the file path of the texture.

        Returns:
            The file path, or an empty string if it has not been set.

        """
        return self._filepath

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("set texture path")
    def set_filepath(self, filepath):
        """
        Sets the file path of the texture.

        Args:
            filepath: The new file path.

        Returns:
            True, as the texture always ends up with the path, and the previous
            file path as the undo data.

        """
        # -- If the path is already the same we dont need to make
        # -- any change, but we return true as the result is what
        # -- the user wanted.
        if self._filepath == filepath:
            return True, skinned_alive.IgnoreUndo

        original_filepath = self._filepath
        self._filepath = filepath

        # -- Emit the fact that we changed
        self.changed.emit()

        return True, original_filepath

    # ------------------------------------------------------------------------------------------------------------------
    @set_filepath.undoer
    def undo_set_filepath(self, filepath, undo_data):
        """
        Puts back the file path which set_filepath replaced.

        Args:
            filepath: The file path which was set.
            undo_data: The previous file path.

        """
        self._filepath = undo_data
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def serialise(self) -> dict:
        """
        This function is expected to serialise everything about this trait into a json
        serialisable dictionary.

        Returns:
            A dictionary which can be saved as JSON.

        """
        return {
            "filepath": self._filepath,
        }

    # ------------------------------------------------------------------------------------------------------------------
    def deserialise(self, data: dict) -> list[str]:
        """
        This is expected to update the state of this trait based on the data
        provided.

        Args:
            data: A dictionary given by serialise.

        Returns:
            An empty list, as nothing here can be left out.

        """
        if "filepath" in data:
            self._filepath = data["filepath"]

        return []

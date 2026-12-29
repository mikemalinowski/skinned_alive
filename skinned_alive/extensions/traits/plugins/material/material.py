import skinned_alive
from skinned_alive import constants, resources
from . import ui


# ----------------------------------------------------------------------------------------------------------------------
class MaterialTrait(skinned_alive.ItemTrait):
    """
    Describes a material through its diffuse, normal and specular textures.
    Each starts as its own empty texture item.
    """

    identifier = 'material'
    icon = resources.icon("material")

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args, **kwargs):
        """
        Creates the material, with a new texture item for each of its maps.

        Args:
            *args: Passed on to ItemTrait.
            **kwargs: Passed on to ItemTrait.

        """
        super(MaterialTrait, self).__init__(*args, **kwargs)
        self.item().trait(constants.DEFAULT_TRAIT).set_never_draw()

        self._diffuse_texture = self.item().scene().add_item("texture")
        self._normal_texture = self.item().scene().add_item("texture")
        self._specular_texture = self.item().scene().add_item("texture")

    # ------------------------------------------------------------------------------------------------------------------
    def ui(self) -> ui.MaterialTexturesWidget:
        """
        Gives the file paths of the textures as a widget.

        Returns:
            A new MaterialTexturesWidget for this material.

        """
        return ui.MaterialTexturesWidget(material=self)

    # ------------------------------------------------------------------------------------------------------------------
    def diffuse_texture(self):
        """
        Returns the diffuse texture.

        Returns:
            The texture item.

        """
        return self._diffuse_texture

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Set diffuse texture")
    def set_diffuse_texture(self, texture):
        """
        Sets the diffuse texture. A file path changes the path of the current
        texture, while a texture item replaces it.

        Args:
            texture: A file path, or a texture item.

        Returns:
            None for the caller, and the previous texture item as the undo
            data. Nothing is recorded here when given a path or the current
            texture.

        """
        if isinstance(texture, str):
            # -- The texture records its own undo for this
            self._diffuse_texture.set_filepath(filepath=texture)
            return None, skinned_alive.IgnoreUndo

        if texture is self._diffuse_texture:
            return None, skinned_alive.IgnoreUndo

        original_texture = self._diffuse_texture
        self._diffuse_texture = texture
        self.changed.emit()
        return None, original_texture

    # ------------------------------------------------------------------------------------------------------------------
    @set_diffuse_texture.undoer
    def undo_set_diffuse_texture(self, texture, undo_data):
        """
        Puts back the diffuse texture which set_diffuse_texture replaced.

        Args:
            texture: The texture which was set.
            undo_data: The previous texture item.

        """
        self._diffuse_texture = undo_data
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def normal_texture(self):
        """
        Returns the normal texture.

        Returns:
            The texture item.

        """
        return self._normal_texture

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Set normal texture")
    def set_normal_texture(self, texture):
        """
        Sets the normal texture. A file path changes the path of the current
        texture, while a texture item replaces it.

        Args:
            texture: A file path, or a texture item.

        Returns:
            None for the caller, and the previous texture item as the undo
            data. Nothing is recorded here when given a path or the current
            texture.

        """
        if isinstance(texture, str):
            # -- The texture records its own undo for this
            self._normal_texture.set_filepath(filepath=texture)
            return None, skinned_alive.IgnoreUndo

        if texture is self._normal_texture:
            return None, skinned_alive.IgnoreUndo

        original_texture = self._normal_texture
        self._normal_texture = texture
        self.changed.emit()
        return None, original_texture

    # ------------------------------------------------------------------------------------------------------------------
    @set_normal_texture.undoer
    def undo_set_normal_texture(self, texture, undo_data):
        """
        Puts back the normal texture which set_normal_texture replaced.

        Args:
            texture: The texture which was set.
            undo_data: The previous texture item.

        """
        self._normal_texture = undo_data
        self.changed.emit()

    # ------------------------------------------------------------------------------------------------------------------
    def specular_texture(self):
        """
        Returns the specular texture.

        Returns:
            The texture item.

        """
        return self._specular_texture

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undoable("Set specular texture")
    def set_specular_texture(self, texture):
        """
        Sets the specular texture. A file path changes the path of the current
        texture, while a texture item replaces it.

        Args:
            texture: A file path, or a texture item.

        Returns:
            None for the caller, and the previous texture item as the undo
            data. Nothing is recorded here when given a path or the current
            texture.

        """
        if isinstance(texture, str):
            # -- The texture records its own undo for this
            self._specular_texture.set_filepath(filepath=texture)
            return None, skinned_alive.IgnoreUndo

        if texture is self._specular_texture:
            return None, skinned_alive.IgnoreUndo

        original_texture = self._specular_texture
        self._specular_texture = texture
        self.changed.emit()
        return None, original_texture

    # ------------------------------------------------------------------------------------------------------------------
    @set_specular_texture.undoer
    def undo_set_specular_texture(self, texture, undo_data):
        """
        Puts back the specular texture which set_specular_texture replaced.

        Args:
            texture: The texture which was set.
            undo_data: The previous texture item.

        """
        self._specular_texture = undo_data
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
            "diffuse": self._diffuse_texture.filepath(),
            "normal": self._normal_texture.filepath(),
            "specular": self._specular_texture.filepath(),
            "texture_items": {
                "diffuse": self._diffuse_texture.guid(),
                "normal": self._normal_texture.guid(),
                "specular": self._specular_texture.guid(),
            },
        }

    # ------------------------------------------------------------------------------------------------------------------
    def deserialise(self, data: dict) -> list[str]:
        """
        Goes back to using the texture items which were saved along with the
        material, in place of the empty ones it was made with. Where one is not
        in the scene, such as when only the material was saved, the empty one is
        given the file path instead. So it is for a file which does not say
        which texture items it used.

        Args:
            data: A dictionary given by serialise.

        Returns:
            An empty list, as nothing here can be left out.

        """
        self._diffuse_texture = self._loaded_texture(
            made_texture=self._diffuse_texture,
            data=data,
            label="diffuse",
        )
        self._normal_texture = self._loaded_texture(
            made_texture=self._normal_texture,
            data=data,
            label="normal",
        )
        self._specular_texture = self._loaded_texture(
            made_texture=self._specular_texture,
            data=data,
            label="specular",
        )
        return []

    # ------------------------------------------------------------------------------------------------------------------
    def _loaded_texture(self, made_texture, data, label):
        """
        Finds the texture item to use for one map when loading. If the saved
        one is there then the one this material was made with is deleted, as
        otherwise there would be one more each time a scene is opened.

        Args:
            made_texture: The texture item this material was made with.
            data: The dictionary given by serialise.
            label: Which map it is: "diffuse", "normal" or "specular".

        Returns:
            The texture item.

        """
        saved_texture = self.item().scene().find_item(guid=data.get("texture_items", {}).get(label))
        if saved_texture is not None and saved_texture.has_trait("texture"):
            made_texture.delete()
            return saved_texture

        if label in data:
            made_texture.set_filepath(filepath=data[label])
        return made_texture

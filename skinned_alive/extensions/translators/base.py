"""
Contains the base class for the file translators. A file translator
is a plugin which is capable of taking a file formant and translating it
into a skinned alive scene.
"""
import os
import typing

import factories

from ...core.item import Item
from ...core.scene import Scene
from ... import constants
from ... import preferences
from ..libraries.base import disable_unsupported


# ----------------------------------------------------------------------------------------------------------------------
class TranslatorFactory(factories.Factory):
    """
    The factory holds all the translator plugins
    """

    # -- Quite often we will interface with this through a singleton pattern
    instance = None

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args, **kwargs):
        """
        Sets up the factory to look for Translator plugins, identified by their
        identifier attribute.

        Args:
            *args: Not used.
            **kwargs: Not used.

        """
        super().__init__(
            abstract=Translator,
            plugin_identifier="identifier",
            paths=[
                os.path.join(
                    os.path.dirname(__file__),
                    "plugins",
                ),
            ],
            envvar=constants.PLUGIN_ENVVAR,
            regex_filter=constants.PLUGIN_FILENAME_FILTER,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def resolve_translator(self, filepath: str, read_or_write="read") -> Translator | None:
        """
        Finds the translator to use for the given filepath, from its file
        extension. Higher priority translators are checked first.

        Args:
            filepath: The file to be read or written.
            read_or_write: "read" or "write", depending on what is to be done.

        Returns:
            A new instance of the translator, or None if none supports the file.

        """
        suffix = os.path.splitext(filepath)[1].lower()

        # -- Cycle the translators in order of priority. This allows for more important
        # -- studio plugins to override builtin ones etc.
        for translator in sorted(self.plugins(), key=lambda plugin: plugin.priority, reverse=True):

            # -- Not all plugins can read and write. Some only read and some only write, so
            # -- based on what we're asked to do, we select the correct data from the translator
            supported_filetypes = getattr(
                translator,
                f"supported_{read_or_write}_filetypes",
            )

            # -- If the normalised suffix is supported we return an instance of the
            # -- translator.
            supported_suffixes = [
                supported_filetype.lower()
                for supported_filetype in supported_filetypes
            ]

            if suffix in supported_suffixes:
                return translator()
        return None

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def as_singular(cls):
        """
        Returns the shared factory, creating it the first time this is called.
        When it is created, the preferences of every translator it found are
        declared.

        Returns:
            The TranslatorFactory instance.

        """
        if cls.instance is None:
            cls.instance = cls()
            preferences.declare_from_factory(factory=cls.instance)
            disable_unsupported(factory=cls.instance)
        return cls.instance


# ----------------------------------------------------------------------------------------------------------------------
class Translator:
    """
    The base class for every translator. A translator reads a file format into
    a scene, writes a scene out to a file format, or both.
    """

    identifier = ""
    priority = 0

    # -- The identifiers of the libraries this uses. Without them it is
    # -- disabled. See skinned_alive/extensions/libraries/base.py.
    required_libraries: list[str] = []

    # -- This should list supported filetypes
    supported_read_filetypes: list[str] = []
    supported_write_filetypes: list[str] = []

    # -- Whether a full save with this translator leaves the scene with nothing
    # -- unsaved. Only for a format which holds everything in the scene.
    remove_scene_dirty_flag = False

    # -- The preferences this translator reads, as a list of Preference. See
    # -- skinned_alive.preferences.
    preferences: list = []

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self):
        """
        Creates the translator with no messages.

        """
        # -- The translator can add messages into here to be output to the
        # -- user
        self.messages = []

    # ------------------------------------------------------------------------------------------------------------------
    def load(self, filepath: str, scene: Scene, **kwargs) -> bool:
        """
        This should read the given filepath and import the contents into
        the scene. Returning False or raising rolls back everything this
        added to the scene, so a translator need not tidy up after itself.

        Args:
            filepath: The file to read.
            scene: The scene to add the contents to.
            **kwargs: Options particular to the translator.

        Returns:
            True if the file was loaded, False otherwise.

        """
        return False

    # ------------------------------------------------------------------------------------------------------------------
    def save(self, filepath: str, scene: Scene, save_only: list[Item] | None = None, **kwargs) -> bool:
        """
        This should export the given skinned alive scene to the given filepath.

        Args:
            filepath: The file to write.
            scene: The scene to save.
            save_only: If given, only these items are saved.
            **kwargs: Options particular to the translator.

        Returns:
            True if the file was written, False otherwise.

        """
        return False


# ----------------------------------------------------------------------------------------------------------------------
def translator_factory() -> TranslatorFactory:
    """
    Returns the shared factory of translators.

    Returns:
        The TranslatorFactory instance.

    """
    return TranslatorFactory.as_singular()

"""
The base class and factory for libraries, which are how plugins share code.

A feature is rarely one plugin. Skinning is a trait, some tools and a few
drawables, and they need the same functions. A library holds those:

    class SkinningLibrary(skinned_alive.Library):
        identifier = "skinning"

        def skins_on_mesh(self, mesh):
            ...

A plugin which uses it says so, and asks for it when it needs it:

    class SmoothTool(skinned_alive.Tool):
        identifier = "smooth"
        required_libraries = ["skinning"]

        def smooth(self):
            skinning = skinned_alive.library("skinning")

Always ask inside a method, never at the top of a file or in a class body, so
that the order plugins load in does not matter.

A plugin whose required libraries are not all there is disabled, with a warning
in the log. For the same reason nothing outside the extensions folder may ask
for a library: code which is always there cannot rely on one which might not be.

What plugins share is the library's one instance, not its module. Each factory
can load its own copy of a file in a shared plugin folder, so the variables of a
module are not shared.
"""
import logging
import os

import factories

from ... import constants
from ... import preferences

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------------------------------------------------
class LibraryNotFoundError(LookupError):
    """
    Raised when a library is asked for which does not exist or is disabled.
    """


# ----------------------------------------------------------------------------------------------------------------------
class LibraryFactory(factories.Factory):
    """
    The factory which finds every Library plugin, both in the plugins folder
    next to this file and in the folders given by the plugin environment
    variable. It also holds the one instance of each library. Use as_singular
    (or library_factory) to get the shared instance.
    """
    instance = None

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, *args, **kwargs):
        """
        Sets up the factory to look for Library plugins, identified by their
        identifier attribute. When two libraries share an identifier, the one
        with the highest priority is used.

        Args:
            *args: Not used.
            **kwargs: Not used.

        """
        super().__init__(
            abstract=Library,
            plugin_identifier="identifier",
            versioning_identifier="priority",
            paths=[
                os.path.join(
                    os.path.dirname(__file__),
                    "plugins",
                ),
            ],
            envvar=constants.PLUGIN_ENVVAR,
            regex_filter=constants.PLUGIN_FILENAME_FILTER,
        )

        # -- The one instance of each library, by its class rather than its
        # -- identifier, so a replacement loaded later gets its own
        self._instances = {}

        self._report_clashes()

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def as_singular(cls):
        """
        Returns the shared factory, creating it the first time this is called.
        When it is created, the preferences of every library it found are
        declared, and libraries which need one that is missing are disabled.

        Returns:
            The LibraryFactory instance.

        """
        if cls.instance is None:
            cls.instance = cls()
            preferences.declare_from_factory(factory=cls.instance)
            disable_unsupported(factory=cls.instance)
        return cls.instance

    # ------------------------------------------------------------------------------------------------------------------
    def library(self, identifier: str) -> "Library":
        """
        Gives the one instance of a library, creating it the first time.

        Args:
            identifier: The identifier of the library.

        Returns:
            The library. A LibraryNotFoundError is raised if there is no such
            library, or if it is disabled.

        """
        if identifier not in self.identifiers():
            raise LibraryNotFoundError(
                f"There is no library '{identifier}'. "
                f"A plugin which uses it should list it in required_libraries"
            )

        library_class = self.request(identifier)
        if library_class not in self._instances:
            self._instances[library_class] = library_class()

        return self._instances[library_class]

    # ------------------------------------------------------------------------------------------------------------------
    def _report_clashes(self):
        """
        Logs which library is used wherever several share an identifier. It is
        a warning when they also share the highest priority, as nothing then
        says which one was meant.

        """
        by_identifier = {}
        for plugin in self._plugins:
            candidates = by_identifier.setdefault(plugin.identifier, [])
            if plugin not in candidates:
                candidates.append(plugin)

        for identifier, candidates in by_identifier.items():
            if len(candidates) < 2:
                continue

            chosen = self.request(identifier)
            tied = [
                candidate
                for candidate in candidates
                if candidate.priority == chosen.priority
            ]
            log.log(
                logging.WARNING if len(tied) > 1 else logging.INFO,
                "%s libraries are called '%s'. Using %s, with priority %s%s",
                len(candidates),
                identifier,
                chosen.__name__,
                chosen.priority,
                ", though another has the same priority" if len(tied) > 1 else "",
            )


# ----------------------------------------------------------------------------------------------------------------------
class Library:
    """
    The base class for every library plugin: functions, constants and caches
    shared by the plugins of a feature. See the top of this module for how to
    write and use one.

    A library is created once, with no arguments, and shared by everything. It
    must hold nothing about a scene, such as a skin or a selection. That belongs
    on a trait, where it is saved and can be undone.
    """
    identifier = ""

    # -- To replace a built in library, use the same identifier and a higher
    # -- priority
    priority = 0

    # -- The identifiers of the other libraries this one uses
    required_libraries = []

    # -- The preferences this library reads, as a list of Preference. See
    # -- skinned_alive.preferences.
    preferences: list = []


# ----------------------------------------------------------------------------------------------------------------------
def disable_unsupported(factory: factories.Factory) -> None:
    """
    Disables every plugin of a factory which needs a library that is not there.
    Each plugin factory calls this when it is created. A disabled plugin is
    left out of the factory's identifiers() and plugins(), but request() still
    gives it.

    Args:
        factory: The factory to check.

    """
    # -- Disabling a library can leave another without what it needs, so this
    # -- repeats until nothing more is disabled
    found_missing = True
    while found_missing:
        found_missing = False
        available = library_factory().identifiers()

        for plugin in factory.plugins():
            missing = [
                identifier
                for identifier in plugin.required_libraries
                if identifier not in available
            ]
            if not missing:
                continue

            log.warning(
                "%s ('%s') is disabled, as it needs libraries which were not found: %s",
                plugin.__name__,
                plugin.identifier,
                ", ".join(missing),
            )
            factory.set_disabled(plugin.identifier, True)
            found_missing = True


# ----------------------------------------------------------------------------------------------------------------------
def library_factory() -> LibraryFactory:
    """
    Returns the shared factory of libraries.

    Returns:
        The LibraryFactory instance.

    """
    return LibraryFactory.as_singular()


# ----------------------------------------------------------------------------------------------------------------------
def library(identifier: str) -> Library:
    """
    Gives a library, for a plugin to use.

    Args:
        identifier: The identifier of the library, such as "skinning".

    Returns:
        The one shared instance of the library. A LibraryNotFoundError is raised
        if it is not there.

    """
    return library_factory().library(identifier=identifier)

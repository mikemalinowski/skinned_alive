"""
The pages of the rich tool tips, which show while shift is held over a widget.

A page is a folder, and needs no Python:

    forward_flood/
        help.md         the text, in Markdown
        clip.webp       a video, if there is one. It can also be clip.mp4 or clip.gif

The name of the folder is the name of the page. A widget says which it wants with a
property:

    container.setProperty("skinned_alive_tooltip", "forward_flood")

The built in pages are in the plugins folder next to this file. In the folders given
by the plugin environment variable, they are in any folder called "help", however
deep, so they can be beside the tool they are for:

    studio_plugins/
        wing_builder/
            tool.py
            help/
                wing_builder/
                    help.md

A page from one of those folders replaces a built in one of the same name, all of it.
Where two of those folders have the same page, the one listed first is used.

This only finds and reads the pages. See skinned_alive/ui/rich_tool_tips.py for how
they are shown.
"""
import logging
import os
from dataclasses import dataclass

from ... import constants

log = logging.getLogger(__name__)

# -- The text of a page, without which a folder is not one
TEXT_FILE = "help.md"

# -- The names a video can have, with the one to try first at the front
CLIP_FILES = (
    "clip.mp4",
    "clip.webp",
    "clip.gif",
)

# -- What a folder which holds pages is called, among the other plugins of a studio
PAGES_FOLDER = "help"

# -- Folders which start with this are not pages, such as the template
IGNORED_PREFIX = "_"

BUILT_IN_FOLDER = os.path.join(
    os.path.dirname(__file__),
    "plugins",
)


# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class HelpPage:
    """
    What is in the folder of a page.
    """
    name: str
    folder: str

    # -- The first line of the text when that is a heading, and otherwise empty
    heading: str

    # -- The rest, as Markdown
    text: str

    # -- The file paths of the videos, with the one to try first at the front
    clips: tuple[str, ...] = ()

    # -- Whether it is used in place of a built in page
    is_replacement: bool = False


# ----------------------------------------------------------------------------------------------------------------------
class HelpPages:
    """
    Finds the pages. Use as_singular (or help_pages) to get the shared instance.

    The folders are only looked through once, and again by reload. A page is read each
    time it is asked for, so an edit to one shows at once.
    """
    instance = None

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self) -> None:
        """
        Looks for the pages.

        """
        # -- {name of the page: its folder}
        self._folders: dict[str, str] = {}
        self._built_in: set[str] = set()
        self.reload()

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def as_singular(cls) -> "HelpPages":
        """
        Returns the shared instance, creating it the first time this is called.

        Returns:
            The HelpPages.

        """
        if cls.instance is None:
            cls.instance = cls()
        return cls.instance

    # ------------------------------------------------------------------------------------------------------------------
    def reload(self) -> None:
        """
        Looks through the folders again, for pages which have been added or removed.

        """
        built_in = _pages_in(folder=BUILT_IN_FOLDER)
        self._built_in = set(built_in)
        self._folders = {}

        for path in os.environ.get(constants.PLUGIN_ENVVAR, "").split(";"):
            if not path.strip():
                continue
            for folder in _help_folders(path=path.strip()):
                for name, page_folder in _pages_in(folder=folder).items():
                    if name in self._folders:
                        log.warning(
                            "The help page '%s' in %s is not used, as %s has it too",
                            name,
                            page_folder,
                            self._folders[name],
                        )
                        continue
                    self._folders[name] = page_folder
                    if name in built_in:
                        log.info("The built in help page '%s' is replaced by %s", name, page_folder)

        # -- Only those which have not been replaced
        self._folders = {**built_in, **self._folders}

    # ------------------------------------------------------------------------------------------------------------------
    def names(self) -> list[str]:
        """
        Gives every page there is.

        Returns:
            Their names, in alphabetical order.

        """
        return sorted(self._folders)

    # ------------------------------------------------------------------------------------------------------------------
    def has_page(self, name: str) -> bool:
        """
        Says whether there is a page, without reading it.

        Args:
            name: The name of the page.

        Returns:
            True if there is.

        """
        return name in self._folders

    # ------------------------------------------------------------------------------------------------------------------
    def page(self, name: str) -> HelpPage | None:
        """
        Reads a page.

        Args:
            name: The name of the page.

        Returns:
            The page, or None when there is none or it can not be read.

        """
        folder = self._folders.get(name)
        if folder is None:
            return None

        # -- Some editors on Windows add a byte order mark, which is not text
        try:
            with open(os.path.join(folder, TEXT_FILE), encoding="utf-8-sig") as file:
                text = file.read().strip()
        except (OSError, UnicodeDecodeError) as error:
            log.warning("The help page '%s' in %s could not be read: %s", name, folder, error)
            return None

        heading = ""
        first, _, rest = text.partition("\n")
        if first.startswith("# "):
            heading, text = first[2:].strip(), rest.strip()

        return HelpPage(
            name=name,
            folder=folder,
            heading=heading,
            text=text,
            clips=tuple(
                os.path.join(folder, clip)
                for clip in CLIP_FILES
                if os.path.isfile(os.path.join(folder, clip))
            ),
            is_replacement=name in self._built_in and os.path.dirname(folder) != BUILT_IN_FOLDER,
        )


# ----------------------------------------------------------------------------------------------------------------------
def help_pages() -> HelpPages:
    """
    Returns the shared pages.

    Returns:
        The HelpPages instance.

    """
    return HelpPages.as_singular()


# ----------------------------------------------------------------------------------------------------------------------
def _pages_in(folder: str) -> dict[str, str]:
    """
    Finds the pages directly inside a folder.

    Args:
        folder: The folder.

    Returns:
        {name of the page: its folder}. It is empty when there is no such folder.

    """
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return {}

    return {
        name: os.path.join(folder, name)
        for name in names
        if not name.startswith(IGNORED_PREFIX) and os.path.isfile(os.path.join(folder, name, TEXT_FILE))
    }


# ----------------------------------------------------------------------------------------------------------------------
def _help_folders(path: str) -> list[str]:
    """
    Finds the folders of pages in a folder of plugins.

    Args:
        path: The folder of plugins, which can also be a folder of pages itself.

    Returns:
        The folders, in the same order each time.

    """
    found = []
    for folder, below, _ in os.walk(path):
        if os.path.basename(folder) == PAGES_FOLDER:
            found.append(folder)

            # -- What is inside it is pages and not more folders of them
            below.clear()
            continue
        below.sort()
    return found

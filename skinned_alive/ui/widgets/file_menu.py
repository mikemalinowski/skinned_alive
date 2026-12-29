"""
The File menu, which opens, imports, saves and exports through the App:

    app_button.root.addMenu(FileMenu(app=app, parent=self))

The types of file it offers are those the translators can read and write, so one
which a studio adds appears by itself.
"""
import functools
import logging
import os
from collections.abc import Callable
from typing import Any

from Qt import QtCore, QtWidgets

from .supporting import theme
from ... import application, preferences
from ...extensions.translators.base import translator_factory

log = logging.getLogger(__name__)

# -- The name suggested for a scene which has no file
UNTITLED_NAME = "scene"

# -- Added to the name suggested for an export, so that saying yes to it does not
# -- replace the file the scene came from. An FBX loses anything we do not carry.
EXPORT_SUFFIX = "_export"

# -- The files opened and saved last, newest first, and how many are kept
RECENT_FILES = "internal.files.recent"
RECENT_COUNT = 5

preferences.declare_preference(
    preference_id=RECENT_FILES,
    label="Recent Files",
    default_value=[],
    ui_type=None,
    owner=__name__,
)


# ----------------------------------------------------------------------------------------------------------------------
class FileMenu(QtWidgets.QMenu):
    """
    New, Open, Open Recent, Import, Save, Save As, Export All and Export Selected.

    Save and Save As write the scene's own file, so they only offer types which hold
    the whole scene. The exports offer every type, always ask where, and leave the
    scene as unsaved as it was.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, app: application.App, parent: QtWidgets.QWidget):
        """
        Fills the menu.

        Args:
            app: The App whose scene it works on.
            parent: The widget which its dialogs are shown over.

        """
        super().__init__("File", parent)
        self._app = app

        # -- The last file opened, imported or saved in here, which is where the
        # -- next dialog starts
        self._last_path = ""
        app.scene_changed.connect(self._on_scene_changed)

        # -- For whatever else replaces the scene, such as one sent by Maya
        app.set_unsaved_changes_question(self._ask_about_unsaved_changes)

        # -- A menu is a window, which does not take the palette of its parent
        self.setPalette(theme.dark_palette())

        self.addAction("New", self.new)
        self.addAction("Open...", self.open)
        self.recent_menu = self.addMenu("Open Recent")
        self.recent_menu.setPalette(theme.dark_palette())
        self.recent_menu.setToolTipsVisible(True)
        self.addAction("Import...", self.import_file)
        self.addSeparator()
        self.addAction("Save", self.save)
        self.addAction("Save As...", self.save_as)
        self.addSeparator()
        self.addAction("Export All...", self.export_all)
        self.export_selected_action = self.addAction("Export Selected...", self.export_selected)
        self.aboutToShow.connect(self._on_about_to_show)
        self._fill_recent_menu()

    # -- What the menu does
    # ------------------------------------------------------------------------------------------------------------------
    def new(self) -> None:
        """
        Starts an empty scene, once the user has said what to do with unsaved
        changes.

        """
        if self._app.can_replace_scene():
            self._app.new()

    # ------------------------------------------------------------------------------------------------------------------
    def open(self) -> None:
        """
        Asks for a file and opens it in place of the scene.

        """
        if not self._app.can_replace_scene():
            return

        path = self._ask_for_file_to_read(title="Open")
        if path:
            self._open_path(path=path)

    # ------------------------------------------------------------------------------------------------------------------
    def open_recent(self, path: str) -> None:
        """
        Opens a file from Open Recent in place of the scene.

        Args:
            path: The file.

        """
        if self._app.can_replace_scene():
            self._open_path(path=path)

    # ------------------------------------------------------------------------------------------------------------------
    def import_file(self) -> None:
        """
        Asks for a file and adds what is in it to the scene.

        """
        path = self._ask_for_file_to_read(title="Import")
        if not path:
            return

        # -- Items which are already in the scene are added again as new ones, so
        # -- that the same file can be imported twice
        self._run(
            title="Import",
            action=lambda: self._app.open(
                path,
                merge=True,
                remap_guids=True,
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def save(self) -> bool:
        """
        Saves to the scene's own file, asking for one if it has none.

        Returns:
            True if the scene was saved.

        """
        path = self._app.filepath()
        if path is None:
            return self.save_as()
        if not self._run(title="Save", action=lambda: self._app.save(path)):
            return False
        add_recent_file(path=path)
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def save_as(self) -> bool:
        """
        Asks for a file and saves to it, which makes it the scene's own file.

        Returns:
            True if the scene was saved.

        """
        path = self._ask_for_file_to_write(
            title="Save As",
            filetypes=scene_filetypes(),
            name_suffix="",
        )
        if not path or not self._run(title="Save As", action=lambda: self._app.save(path)):
            return False
        self._last_path = path
        add_recent_file(path=path)
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def export_all(self) -> None:
        """
        Asks for a file and writes everything in the scene to it.

        """
        self._export(title="Export All", items=self._app.scene().all_items())

    # ------------------------------------------------------------------------------------------------------------------
    def export_selected(self) -> None:
        """
        Asks for a file and writes what is selected to it.

        """
        self._export(title="Export Selected", items=self._app.selection().last_items())

    # -- Helpers
    # ------------------------------------------------------------------------------------------------------------------
    def _open_path(self, path: str) -> None:
        """
        Opens a file in place of the scene, and remembers it if that worked.

        Args:
            path: The file.

        """
        if self._run(title="Open", action=lambda: self._app.open(path)):
            self._last_path = path
            add_recent_file(path=path)

    # ------------------------------------------------------------------------------------------------------------------
    def _fill_recent_menu(self) -> None:
        """
        Lists the recent files which are still there. With none it is greyed out.

        """
        self.recent_menu.clear()
        paths = [
            path
            for path in recent_files()
            if os.path.exists(path)
        ]
        for path in paths:
            # -- An & would otherwise underline the letter after it
            action = self.recent_menu.addAction(os.path.basename(path).replace("&", "&&"))
            action.setToolTip(path)
            action.triggered.connect(functools.partial(self._on_recent_chosen, path))
        self.recent_menu.menuAction().setEnabled(bool(paths))

    # ------------------------------------------------------------------------------------------------------------------
    def _on_recent_chosen(self, path: str, *args: Any) -> None:
        """
        Opens the recent file which was chosen.

        Args:
            path: The file.
            *args: Whatever the action passes, which is not used.

        """
        self.open_recent(path=path)

    # ------------------------------------------------------------------------------------------------------------------
    def _export(self, title: str, items: list) -> None:
        """
        Asks for a file and writes items to it.

        Args:
            title: The title of the dialog.
            items: The items to write.

        """
        # -- What an export is for goes first, as Save As is there for the others
        kept_types = scene_filetypes()
        filetypes = sorted(supported_filetypes(read_or_write="write"), key=lambda filetype: filetype in kept_types)
        path = self._ask_for_file_to_write(
            title=title,
            filetypes=filetypes,
            name_suffix=EXPORT_SUFFIX,
        )
        if not path:
            return

        # -- Even everything is given as a list of items, as that never counts as
        # -- saving the scene, whichever type of file is chosen
        self._run(title=title, action=lambda: self._app.save(path, save_only=items))

    # ------------------------------------------------------------------------------------------------------------------
    def _on_about_to_show(self) -> None:
        """
        Greys out Export Selected when nothing is selected, and lists the recent
        files again.

        """
        self._fill_recent_menu()
        self.export_selected_action.setEnabled(bool(self._app.selection().last_items()))

    # ------------------------------------------------------------------------------------------------------------------
    def _on_scene_changed(self, scene: Any) -> None:
        """
        Forgets the last file, so that its name is not suggested for another
        scene. Opening one from here sets it again.

        Args:
            scene: The new scene, which is not used.

        """
        self._last_path = ""

    # ------------------------------------------------------------------------------------------------------------------
    def _ask_about_unsaved_changes(self) -> bool:
        """
        Asks what to do with unsaved changes.

        Returns:
            True to go on, False if the user cancelled or the scene could not
            be saved.

        """
        buttons = QtWidgets.QMessageBox
        answer = QtWidgets.QMessageBox.question(
            self.parentWidget(),
            "Unsaved changes",
            "The scene has unsaved changes. Save them first?",
            buttons.Save | buttons.Discard | buttons.Cancel,
            buttons.Save,
        )
        if answer == buttons.Save:
            return self.save()
        return answer == buttons.Discard

    # ------------------------------------------------------------------------------------------------------------------
    def _run(self, title: str, action: Callable[[], bool]) -> bool:
        """
        Reads or writes a file, then shows anything the translator said.

        Args:
            title: The title for a message.
            action: The function which does it, giving True if it worked.

        Returns:
            True if it worked.

        """
        messages = []
        self._app.translator_messages.connect(messages.extend)
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            success = bool(action())
        except Exception as error:
            log.exception(f"{title} failed")
            messages.append(f"{type(error).__name__}: {error}")
            success = False
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
            self._app.translator_messages.disconnect(messages.extend)

        if not success:
            QtWidgets.QMessageBox.warning(self.parentWidget(), title, "\n\n".join(messages) or f"{title} failed.")
        elif messages:
            QtWidgets.QMessageBox.information(self.parentWidget(), title, "\n\n".join(messages))
        return success

    # ------------------------------------------------------------------------------------------------------------------
    def _ask_for_file_to_read(self, title: str) -> str:
        """
        Asks for an existing file which a translator can read.

        Args:
            title: The title of the dialog.

        Returns:
            The path, or an empty string if the user cancelled.

        """
        filetypes = supported_filetypes(read_or_write="read")
        patterns = " ".join(
            f"*{filetype}"
            for filetype in filetypes
        )
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self.parentWidget(),
            title,
            os.path.dirname(self._current_path()),
            ";;".join([f"All supported files ({patterns})", *_filters(filetypes=filetypes)]),
        )
        return path

    # ------------------------------------------------------------------------------------------------------------------
    def _ask_for_file_to_write(self, title: str, filetypes: list[str], name_suffix: str) -> str:
        """
        Asks where to write a file.

        Args:
            title: The title of the dialog.
            filetypes: The types to offer, the first being the one suggested.
            name_suffix: What to add to the name of the scene for the name which
                is suggested.

        Returns:
            The path, or an empty string if the user cancelled.

        """
        current_path = self._current_path()
        name = os.path.splitext(os.path.basename(current_path))[0] or UNTITLED_NAME
        filters = _filters(filetypes=filetypes)
        path, chosen_filter = QtWidgets.QFileDialog.getSaveFileName(
            self.parentWidget(),
            title,
            os.path.join(os.path.dirname(current_path), f"{name}{name_suffix}{filetypes[0]}"),
            ";;".join(filters),
        )
        if not path or os.path.splitext(path)[1].lower() in filetypes:
            return path

        # -- Not every dialog adds the type to a name which was typed without it.
        # -- The dialog has not asked about replacing the file that then gives.
        path += filetypes[filters.index(chosen_filter)] if chosen_filter in filters else filetypes[0]
        if not os.path.exists(path):
            return path

        answer = QtWidgets.QMessageBox.question(
            self.parentWidget(),
            title,
            f"{os.path.basename(path)} already exists. Replace it?",
        )
        return path if answer == QtWidgets.QMessageBox.Yes else ""

    # ------------------------------------------------------------------------------------------------------------------
    def _current_path(self) -> str:
        """
        Gives the file which dialogs start from.

        Returns:
            The scene's own file, or the last used here, or an empty string.

        """
        return self._app.filepath() or self._last_path


# ----------------------------------------------------------------------------------------------------------------------
def recent_files() -> list[str]:
    """
    Gives the files which were opened or saved last, whether or not they are still
    there.

    Returns:
        The absolute paths, newest first.

    """
    return list(preferences.get_preference(preference_id=RECENT_FILES) or [])


# ----------------------------------------------------------------------------------------------------------------------
def add_recent_file(path: str) -> None:
    """
    Puts a file first in the recent files, and drops the oldest if there are now
    too many.

    Args:
        path: The file.

    """
    path = os.path.abspath(path)
    others = [
        other
        for other in recent_files()
        if os.path.normcase(other) != os.path.normcase(path)
    ]
    preferences.set_preference(
        preference_id=RECENT_FILES,
        value=[path, *others][:RECENT_COUNT],
    )


# ----------------------------------------------------------------------------------------------------------------------
def supported_filetypes(read_or_write: str) -> list[str]:
    """
    Gives every type of file there is a translator for.

    Args:
        read_or_write: "read" or "write", depending on what is to be done.

    Returns:
        The types, such as ".sa", in alphabetical order.

    """
    return sorted(
        {
            filetype.lower()
            for translator in translator_factory().plugins()
            for filetype in getattr(translator, f"supported_{read_or_write}_filetypes")
        },
    )


# ----------------------------------------------------------------------------------------------------------------------
def scene_filetypes() -> list[str]:
    """
    Gives the types of file which hold the whole scene, so can be saved to.

    Returns:
        Those whose translator has remove_scene_dirty_flag set.

    """
    return [
        filetype
        for filetype in supported_filetypes(read_or_write="write")
        if translator_factory().resolve_translator(f"scene{filetype}", "write").remove_scene_dirty_flag
    ]


# ----------------------------------------------------------------------------------------------------------------------
def _filters(filetypes: list[str]) -> list[str]:
    """
    Gives the filter a file dialog takes for each type of file.

    Args:
        filetypes: The types, such as ".fbx".

    Returns:
        The filters, such as "FBX files (*.fbx)".

    """
    return [
        f"{filetype[1:].upper()} files (*{filetype})"
        for filetype in filetypes
    ]

"""
The File menu of the app button. The dialogs are replaced, so that nothing waits
for a person.
"""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from Qt import QtWidgets

import skinned_alive
from skinned_alive.extensions.translators.base import translator_factory
from skinned_alive.ui.widgets import file_menu


# ----------------------------------------------------------------------------------------------------------------------
class Dialogs:
    """
    Stands in for the dialogs, giving set answers and noting what was asked.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self):
        """
        Starts with every file dialog cancelled.

        """
        self.path = ""
        self.answer = QtWidgets.QMessageBox.Cancel
        self.file_dialogs = []
        self.questions = []
        self.warnings = []
        self.notes = []

    # ------------------------------------------------------------------------------------------------------------------
    def ask_for_file(self, parent, title, start, filters):
        """
        Stands in for both file dialogs.

        """
        self.file_dialogs.append((title, start, filters))
        return self.path, filters.split(";;")[0]


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def dialogs(monkeypatch):
    """
    Replaces every dialog the menu shows.

    """
    dialogs = Dialogs()
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", dialogs.ask_for_file)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", dialogs.ask_for_file)
    message_box = QtWidgets.QMessageBox
    monkeypatch.setattr(message_box, "question", lambda *args: dialogs.questions.append(args) or dialogs.answer)
    monkeypatch.setattr(message_box, "warning", lambda *args: dialogs.warnings.append(args[2]))
    monkeypatch.setattr(message_box, "information", lambda *args: dialogs.notes.append(args[2]))
    return dialogs


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def menu(app, dialogs):
    """
    Gives a File menu for the app.

    """
    q_app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    parent = QtWidgets.QWidget()
    yield file_menu.FileMenu(app=app, parent=parent)
    parent.deleteLater()
    q_app.processEvents()


# ----------------------------------------------------------------------------------------------------------------------
def choose(menu, label):
    """
    Chooses an entry of the menu by its label.

    """
    action = next(
        action
        for action in menu.actions()
        if action.text() == label
    )
    action.trigger()


# ----------------------------------------------------------------------------------------------------------------------
def test_what_is_in_the_menu(menu):
    """
    The entries, in order.

    """
    labels = [
        action.text()
        for action in menu.actions()
        if not action.isSeparator()
    ]
    assert labels == [
        "New",
        "Open...",
        "Open Recent",
        "Import...",
        "Save",
        "Save As...",
        "Export All...",
        "Export Selected...",
    ]


# ----------------------------------------------------------------------------------------------------------------------
def test_save_asks_only_when_there_is_no_file(app, menu, dialogs, tmp_path):
    """
    The first save asks for a file, and the next writes straight to it. Only
    types which hold the whole scene are offered.

    """
    app.scene().add_item("bone")
    choose(menu, "Save")
    assert len(dialogs.file_dialogs) == 1
    assert dialogs.file_dialogs[0][2] == "SA files (*.sa)"
    assert app.is_dirty()

    # -- The type is added when it was not typed
    dialogs.path = str(tmp_path / "a")
    choose(menu, "Save")
    assert app.filepath() == str(tmp_path / "a.sa")
    assert not app.is_dirty()

    app.scene().add_item("bone")
    choose(menu, "Save")
    assert len(dialogs.file_dialogs) == 2
    assert not app.is_dirty()

    dialogs.path = str(tmp_path / "b.sa")
    choose(menu, "Save As...")
    assert app.filepath() == str(tmp_path / "b.sa")


# ----------------------------------------------------------------------------------------------------------------------
def test_replacing_a_file_whose_type_was_not_typed_asks(app, menu, dialogs, tmp_path):
    """
    The dialog cannot have asked about it, so the menu does.

    """
    (tmp_path / "a.sa").write_text("old")
    dialogs.path = str(tmp_path / "a")
    choose(menu, "Save As...")
    assert len(dialogs.questions) == 1
    assert (tmp_path / "a.sa").read_text() == "old"


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("filetype", sorted(translator_factory().identifiers()))
def test_exporting_leaves_the_scene_alone(app, menu, dialogs, tmp_path, filetype):
    """
    Whichever type is exported to, the scene is as unsaved as it was and keeps
    its own file. The name suggested is not that of the file.

    """
    app.scene().add_item("bone")
    app.save(str(tmp_path / "hero.sa"))
    app.scene().add_item("bone")

    path = tmp_path / f"out{translator_factory().request(filetype).supported_write_filetypes[0]}"
    dialogs.path = str(path)
    choose(menu, "Export All...")
    assert path.exists()
    assert app.is_dirty()
    assert app.filepath() == str(tmp_path / "hero.sa")
    assert os.path.basename(dialogs.file_dialogs[0][1]).startswith("hero_export.")
    assert not dialogs.warnings


# ----------------------------------------------------------------------------------------------------------------------
def test_export_selected(app, menu, dialogs, tmp_path):
    """
    Only what is selected is written, and there is nothing to choose with
    nothing selected.

    """
    menu.aboutToShow.emit()
    assert not menu.export_selected_action.isEnabled()

    first = app.scene().add_item("bone")
    app.scene().add_item("bone")
    app.selection().select_items([first])
    menu.aboutToShow.emit()
    assert menu.export_selected_action.isEnabled()

    dialogs.path = str(tmp_path / "one.sa")
    choose(menu, "Export Selected...")
    assert app.open(dialogs.path)
    assert [item.guid() for item in app.scene().items_with_traits("bone")] == [first.guid()]


# ----------------------------------------------------------------------------------------------------------------------
def test_import_can_be_done_twice(app, menu, dialogs, tmp_path):
    """
    Importing adds to the scene, also when the same items are already there.

    """
    app.scene().add_item("bone")
    dialogs.path = str(tmp_path / "a.sa")
    app.save(dialogs.path)
    choose(menu, "Import...")
    choose(menu, "Import...")
    assert len(app.scene().all_items()) == 3
    assert not dialogs.warnings
    assert "*.sa" in dialogs.file_dialogs[0][2]


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("label", ["New", "Open..."])
def test_unsaved_changes_are_asked_about(app, menu, dialogs, tmp_path, label):
    """
    Cancel keeps the scene, Discard replaces it, and Save saves it first.

    """
    dialogs.path = str(tmp_path / "other.sa")
    app.save(dialogs.path)
    choose(menu, label)
    assert not dialogs.questions

    app.scene().add_item("bone")
    scene = app.scene()
    choose(menu, label)
    assert app.scene() is scene

    dialogs.answer = QtWidgets.QMessageBox.Discard
    choose(menu, label)
    assert app.scene() is not scene
    assert not app.is_dirty()

    app.scene().add_item("bone")
    app.save(str(tmp_path / "mine.sa"))
    app.scene().add_item("bone")
    scene = app.scene()
    dialogs.answer = QtWidgets.QMessageBox.Save
    choose(menu, label)
    assert app.scene() is not scene
    assert app.open(str(tmp_path / "mine.sa"))
    assert len(app.scene().all_items()) == len(scene.all_items())


# ----------------------------------------------------------------------------------------------------------------------
def test_a_scene_which_is_replaced_from_elsewhere(app, menu, dialogs, tmp_path):
    """
    Whatever else replaces the scene can have the same question asked, and saving then
    does not suggest the file of the scene before.

    """
    assert app.can_replace_scene() and not dialogs.questions
    dialogs.path = str(tmp_path / "a.sa")
    choose(menu, "Save As...")
    app.scene().add_item("bone")
    assert not app.can_replace_scene()
    dialogs.answer = QtWidgets.QMessageBox.Discard
    assert app.can_replace_scene()
    assert len(dialogs.questions) == 2

    app.new()
    choose(menu, "Save As...")
    assert dialogs.file_dialogs[-1][1] == "scene.sa"


# ----------------------------------------------------------------------------------------------------------------------
def test_problems_are_shown(app, menu, dialogs, tmp_path, monkeypatch):
    """
    What a translator says is shown, and so is an error. Nothing is shown twice
    or once the menu is done.

    """
    dialogs.path = str(tmp_path / "missing.sa")
    choose(menu, "Open...")
    assert len(dialogs.warnings) == 1
    assert "missing.sa" in dialogs.warnings[0]

    dialogs.path = str(tmp_path / "no_folder" / "a.sa")
    choose(menu, "Save As...")
    assert len(dialogs.warnings) == 2
    assert "FileNotFoundError" in dialogs.warnings[1]

    app.translator_messages.emit(["from a script"])
    assert len(dialogs.warnings) == 2
    assert not dialogs.notes
    assert QtWidgets.QApplication.overrideCursor() is None


# ----------------------------------------------------------------------------------------------------------------------
def recent_entries(menu):
    """
    Gives what Open Recent shows once the menu is opened.

    """
    menu.aboutToShow.emit()
    return [
        (action.text(), action.toolTip())
        for action in menu.recent_menu.actions()
    ]


# ----------------------------------------------------------------------------------------------------------------------
def test_recent_files(app, menu, dialogs, tmp_path):
    """
    Saving and opening put a file first, with no more than five and none twice.
    Importing and exporting do not count.

    """
    assert recent_entries(menu) == []
    assert not menu.recent_menu.menuAction().isEnabled()

    paths = [
        str(tmp_path / f"{name}.sa")
        for name in "abcdef"
    ]
    for path in paths:
        dialogs.path = path
        choose(menu, "Save As...")
    assert file_menu.recent_files() == paths[:0:-1]
    assert recent_entries(menu)[0] == ("f.sa", paths[5])
    assert menu.recent_menu.menuAction().isEnabled()

    dialogs.path = paths[2]
    choose(menu, "Open...")
    expected = [paths[index] for index in (2, 5, 4, 3, 1)]
    assert file_menu.recent_files() == expected

    dialogs.path = paths[0]
    choose(menu, "Import...")
    dialogs.path = str(tmp_path / "out.sa")
    choose(menu, "Export All...")
    assert file_menu.recent_files() == expected


# ----------------------------------------------------------------------------------------------------------------------
def test_opening_a_recent_file(app, menu, dialogs, tmp_path):
    """
    It asks about unsaved changes like Open does. One which is gone is not shown,
    but is again once it is back.

    """
    first, second = tmp_path / "first.sa", tmp_path / "second.sa"
    for path in (first, second):
        dialogs.path = str(path)
        choose(menu, "Save As...")

    app.scene().add_item("bone")
    menu.aboutToShow.emit()
    menu.recent_menu.actions()[1].trigger()
    assert len(dialogs.questions) == 1
    assert app.filepath() == str(second)

    dialogs.answer = QtWidgets.QMessageBox.Discard
    menu.recent_menu.actions()[1].trigger()
    assert app.filepath() == str(first)
    assert [text for text, _ in recent_entries(menu)] == ["first.sa", "second.sa"]

    content = second.read_bytes()
    second.unlink()
    assert [text for text, _ in recent_entries(menu)] == ["first.sa"]
    second.write_bytes(content)
    assert [text for text, _ in recent_entries(menu)] == ["first.sa", "second.sa"]


# ----------------------------------------------------------------------------------------------------------------------
def test_a_file_which_does_not_open_is_not_recent(app, menu, dialogs, tmp_path):
    """
    Nothing is remembered about it.

    """
    dialogs.path = str(tmp_path / "missing.sa")
    choose(menu, "Open...")
    assert file_menu.recent_files() == []


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.skipif(os.name != "nt", reason="only Windows ignores the case of a path")
def test_the_case_of_a_recent_file_does_not_matter(app, tmp_path):
    """
    The same file typed in another way is not listed twice.

    """
    file_menu.add_recent_file(path=str(tmp_path / "Hero.sa"))
    file_menu.add_recent_file(path=str(tmp_path / "hero.sa"))
    assert file_menu.recent_files() == [str(tmp_path / "hero.sa")]

"""
The version of the package, and the About entry of the menu. The web browser is
replaced, so that none opens.
"""
import os
import tomllib
import webbrowser

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from Qt import QtCore, QtWidgets

import skinned_alive
from skinned_alive import constants

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ----------------------------------------------------------------------------------------------------------------------
def process_events():
    """
    Lets Qt do what is waiting, deleting widgets included.

    """
    for _ in range(3):
        QtWidgets.QApplication.processEvents()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def opened(monkeypatch):
    """
    Gives the addresses which would have been opened in the web browser.

    """
    addresses = []
    monkeypatch.setattr(webbrowser, "open", addresses.append)
    return addresses


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def widget(opened):
    """
    Gives the interface, in a window which is not shown.

    """
    # -- Held on to, as Qt can not make a widget once it has gone
    qt_application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = skinned_alive.SkinnedAliveWindow()
    yield window.centralWidget()
    window.deleteLater()
    process_events()


# ----------------------------------------------------------------------------------------------------------------------
def entry(menu, text):
    """
    Finds an entry of a menu.

    """
    return next(
        action
        for action in menu.actions()
        if action.text() == text
    )


# ----------------------------------------------------------------------------------------------------------------------
def test_the_version_is_only_in_the_package():
    """
    pyproject.toml reads the version from the package rather than having its own.

    """
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as stream:
        settings = tomllib.load(stream)
    assert "version" not in settings["project"]
    assert settings["project"]["dynamic"] == ["version"]
    assert settings["tool"]["setuptools"]["dynamic"]["version"] == {"attr": "skinned_alive.__version__"}


# ----------------------------------------------------------------------------------------------------------------------
def test_about_shows_the_version_and_the_link(widget, opened):
    """
    About has an entry which opens a dialog, and the link in it opens the web browser.

    """
    about = entry(menu=widget.app_button.root, text="About").menu()
    entry(menu=about, text="About Skinned Alive").trigger()
    dialog = widget.panel_host._dialogs[0]
    panel = dialog.panel
    assert skinned_alive.__version__ in panel.version_label.text()
    assert constants.GITHUB_URL in panel.link_label.text()

    panel.link_label.linkActivated.emit(constants.GITHUB_URL)
    assert opened == [constants.GITHUB_URL]

    panel.button_box.rejected.emit()
    assert not widget.panel_host._dialogs

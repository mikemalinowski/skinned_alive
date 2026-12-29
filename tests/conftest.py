"""
Shared setup for every test. pytest loads this before any test file.

Preferences are kept in a temporary folder, so the tests never read or write
the user's real preferences. This has to happen before scribble is imported,
as scribble reads where to store its files only once, when it is imported.
"""
import os
import tempfile

# -- Before anything imports scribble
os.environ["PYSCRIBBLE_STORAGE_DIR"] = tempfile.mkdtemp(prefix="skinned_alive_tests_")

import pytest
import scribble

from skinned_alive import preferences
from skinned_alive import App, Scene, undo_stack


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def clean_preferences():
    """
    Starts every test with no stored preferences, so one test cannot change
    the result of another. Declared defaults are kept, as plugins declare them
    once when they load.

    """
    # -- If scribble was imported before this file, it would be using the
    # -- real folder, so stop rather than touch the user's preferences
    assert scribble.STORAGE_DIRECTORY == os.environ["PYSCRIBBLE_STORAGE_DIR"], (
        "scribble was imported before tests/conftest.py, so it is using the real preferences folder"
    )

    preferences.clear_stored_preferences()
    yield
    preferences.clear_stored_preferences()


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def app():
    """
    Gives a new App with no viewports, and a scene which holds nothing at all, not
    even transform layers. Creating it empties the undo history,
    so each test starts with nothing to undo, and the history is emptied
    again afterwards so nothing the test did is held on to.

    """
    application = App(scene=Scene())
    yield application

    application.close()
    undo_stack().clear()

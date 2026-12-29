"""
Preferences: declared defaults, storing, resetting, loading only when needed,
and recovering from a broken file. tests/conftest.py keeps every test in a
temporary folder with no stored preferences.
"""
import os
import subprocess
import sys

import scribble

from skinned_alive import preferences


# ----------------------------------------------------------------------------------------------------------------------
def _location():
    """
    Gives the path of the preferences file in the temporary folder.

    Returns:
        The absolute path of the preferences file.

    """
    return os.path.join(scribble.STORAGE_DIRECTORY, f"{preferences.scribble_id}.json")


# ----------------------------------------------------------------------------------------------------------------------
def test_the_real_preferences_folder_is_not_used():
    """
    The folder must be the temporary one from conftest.py, not the user's.

    """
    assert scribble.STORAGE_DIRECTORY == os.environ["PYSCRIBBLE_STORAGE_DIR"]
    assert "pyscribble" not in scribble.STORAGE_DIRECTORY


# ----------------------------------------------------------------------------------------------------------------------
def test_set_get_and_reset():
    """
    A stored value wins over the declared default until it is reset.

    """
    preferences.declare_preference(preference_id="test.size", default_value=1.0, ui_type=None, owner="test")
    assert preferences.get_preference(preference_id="test.size") == 1.0

    preferences.set_preference(preference_id="test.size", value=2.0)
    assert preferences.get_preference(preference_id="test.size") == 2.0
    assert os.path.exists(_location())

    preferences.reset_preference(preference_id="test.size")
    assert preferences.get_preference(preference_id="test.size") == 1.0


# ----------------------------------------------------------------------------------------------------------------------
def test_declare_preference_records_label_and_ui_type():
    """
    A declared preference gives its default through get_preference, and its
    label and ui_type through preference_declarations.

    """
    preferences.declare_preference(
        preference_id="test.declared.mode",
        label="Mode",
        default_value="Lit",
        ui_type="item",
        options=["Lit", "Flat"],
        owner="test",
    )
    assert preferences.get_preference(preference_id="test.declared.mode") == "Lit"

    declaration = preferences.preference_declarations()["test.declared.mode"]
    assert declaration.label == "Mode"
    assert declaration.ui_type == "item"
    assert declaration.options == ["Lit", "Flat"]


# ----------------------------------------------------------------------------------------------------------------------
def test_the_first_declaration_wins():
    """
    Declaring an id a second time keeps the first declaration.

    """
    preferences.declare_preference(
        preference_id="test.declared.twice",
        label="First",
        default_value=1,
        ui_type="int",
        owner="first",
    )
    kept = preferences.declare_preference(
        preference_id="test.declared.twice",
        label="Second",
        default_value=2,
        ui_type="int",
        owner="second",
    )
    assert kept.label == "First"
    assert preferences.default_preference(preference_id="test.declared.twice") == 1


# ----------------------------------------------------------------------------------------------------------------------
def test_plugins_declare_their_preferences():
    """
    declare_from_factory reads the list of each plugin, filling in the plugin as
    the owner. A plugin does not have to have any.

    """

    class WithPreferences:
        preferences = [
            preferences.Preference(
                preference_id="test.plugin.new",
                label="New",
                default_value=0.5,
                ui_type="float",
            ),
        ]

    class WithoutPreferences:
        pass

    class FakeFactory:
        class plugins_changed:
            connect = staticmethod(lambda callback: None)

        plugins = staticmethod(lambda: [WithPreferences, WithoutPreferences])

    preferences.declare_from_factory(factory=FakeFactory)
    declarations = preferences.preference_declarations()

    assert declarations["test.plugin.new"].owner == "WithPreferences"
    assert declarations["test.plugin.new"].ui_type == "float"


# ----------------------------------------------------------------------------------------------------------------------
def test_each_test_starts_empty():
    """
    The fixture cleared whatever the test above stored.

    """
    assert preferences.snapshot() == {}
    assert not os.path.exists(_location())


# ----------------------------------------------------------------------------------------------------------------------
def test_clear_tells_listeners():
    """
    Clearing emits changed for each preference which was stored.

    """
    preferences.set_preference(preference_id="test.a", value=1)
    preferences.set_preference(preference_id="test.b", value=2)

    heard = []
    preferences.Preferences.changed.connect(heard.append)
    try:
        preferences.clear_stored_preferences()
    finally:
        preferences.Preferences.changed.disconnect(heard.append)

    assert sorted(heard) == ["test.a", "test.b"]
    assert preferences.snapshot() == {}


# ----------------------------------------------------------------------------------------------------------------------
def test_a_broken_file_is_moved_aside():
    """
    A file which is not valid JSON resets the preferences rather than raising,
    and is kept with a .broken extension.

    """
    with open(_location(), "w") as handle:
        handle.write("{ this is not json")

    preferences.Preferences.store = None
    assert preferences.get_preference(preference_id="test.broken", fallback=5) == 5
    assert preferences.snapshot() == {}

    with open(f"{_location()}.broken") as handle:
        assert handle.read() == "{ this is not json"

    # -- Saving works again afterwards
    preferences.set_preference(preference_id="test.broken", value=3)
    assert preferences.get_preference(preference_id="test.broken") == 3
    os.remove(f"{_location()}.broken")


# ----------------------------------------------------------------------------------------------------------------------
def test_importing_does_not_read_the_file(tmp_path):
    """
    A broken file must not stop skinned_alive from importing, which it would if
    the file were read on import. Run in a fresh Python so the import is real.

    """
    (tmp_path / f"{preferences.scribble_id}.json").write_text("{ this is not json")

    script = (
        "import skinned_alive\n"
        "from skinned_alive import preferences\n"
        "print(preferences.Preferences.store is None)\n"
    )
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", script],
        env={**os.environ, "PYSCRIBBLE_STORAGE_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "True"

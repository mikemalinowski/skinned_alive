"""
This is the main accessor for preferences

Plugins declare the preferences they use as a class attribute. Each one has an
id, a label to show the user, a default, and the ui_type, which is the
identifier of the PreferenceWidget which edits it. Use ids of the form
area.plugin.name so they do not collide:

    class LabelDraw(skinned_alive.Drawable):
        preferences = [
            skinned_alive.preferences.Preference(
                preference_id="viewport.label.size",
                label="Label Size",
                default_value=0.1,
                ui_type="float",
            ),
        ]

Every plugin factory registers these when it loads its plugins, so the default
is defined in one place and get_preference returns it until the user stores a
value of their own. Code which is not a plugin calls declare_preference
instead. preference_declarations() lists them all, for building a preferences
window.

Values are stored as JSON, so use lists rather than tuples.

The file is only read when a preference is first needed, never on import. A
file which cannot be read is moved aside and the preferences start empty, so a
broken file never stops skinned_alive from loading.
"""
import copy
import dataclasses
import logging
import math
import os
import typing

import scribble
import signalling

log = logging.getLogger(__name__)


scribble_id = "skinned_alive_01"


# -- We always write directly to file, but we read from a cache
# -- to keep performance as fast as possible
# ----------------------------------------------------------------------------------------------------------------------
class Preferences:
    """
    Holds the preferences in memory, along with the declared defaults and the
    signal emitted when a preference changes.
    """

    # -- Triggered when a preference value changes
    changed: signalling.Signal = signalling.Signal()

    # -- The stored preferences, or None until they are first needed. Read
    # -- them through _store().
    store: dict | None = None

    # -- The declared preferences, as {preference_id: Preference}. These are
    # -- never written to disk.
    declarations: dict = {}

    # -- Callbacks connected to factories. Factory signals only hold weak
    # -- references, so these are kept alive here.
    factory_callbacks: list = []


# ----------------------------------------------------------------------------------------------------------------------
def snapshot() -> dict:
    """
    Returns a snapshot of all the preferences the user has stored. Declared
    defaults which have not been changed are not included.

    Returns:
        A copy of the stored preferences, as {preference_id: value}.

    """
    # -- Note that we return a copy of the preferences, as we do not
    # -- want anything to alter the preferences without going thorugh
    # -- the set_preference function.
    return copy.deepcopy(_store())


# ----------------------------------------------------------------------------------------------------------------------
def get_preference(preference_id: str, fallback: typing.Any = None) -> typing.Any:
    """
    Reads a preference based on a preference id. This is the stored value if
    there is one, otherwise the declared default, otherwise the fallback.

    Args:
        preference_id: The id of the preference to read.
        fallback: Returned when the preference is neither stored nor declared.

    Returns:
        A copy of the preference value.

    """
    store = _store()
    if preference_id in store:
        value = store[preference_id]

    elif preference_id in Preferences.declarations:
        value = Preferences.declarations[preference_id].default_value

    else:
        value = fallback

    # -- Return a copy so that changing the result does not change the cache
    return copy.deepcopy(value)


# ----------------------------------------------------------------------------------------------------------------------
def number_preference(preference_id: str) -> float:
    """
    Reads a preference which is a number, using its default when what is stored
    is not one.

    Args:
        preference_id: The id of the preference.

    Returns:
        The number.

    """
    try:
        number = float(get_preference(preference_id=preference_id))
    except (TypeError, ValueError):
        number = math.nan

    if math.isfinite(number):
        return number
    return default_preference(preference_id=preference_id)


# ----------------------------------------------------------------------------------------------------------------------
def set_preference(preference_id: str, value: typing.Any):
    """
    This will store the preference in a persistent manor.

    Args:
        preference_id: The id of the preference to store.
        value: The value to store. This must be JSON serialisable.

    """
    # -- If the value is already the same, we do not need ot do anything
    if get_preference(preference_id=preference_id) == value:
        return

    # -- Read from disk - updating the cache
    store = _store(reload=True)

    # -- Add the value and save it to disk
    store[preference_id] = value
    store.save()

    # -- Emit the fact that this preference id has changed
    Preferences.changed.emit(preference_id)


# ----------------------------------------------------------------------------------------------------------------------
def reset_preference(preference_id: str):
    """
    Removes the stored value, so the preference goes back to its declared
    default.

    Args:
        preference_id: The id of the preference to reset.

    """
    # -- Read from disk - updating the cache
    store = _store(reload=True)
    if preference_id not in store:
        return

    # -- Remove it, save, and tell anything listening
    del store[preference_id]
    store.save()
    Preferences.changed.emit(preference_id)


# ----------------------------------------------------------------------------------------------------------------------
def clear_stored_preferences():
    """
    Removes every stored preference, so they all go back to their declared
    defaults, and deletes the file. Declared defaults are kept.

    """
    # -- Note what was stored, so that anything listening can be told
    cleared = list(_store(reload=True))

    if os.path.exists(_location()):
        os.remove(_location())

    # -- With no file this loads as empty
    _store(reload=True)

    for preference_id in cleared:
        Preferences.changed.emit(preference_id)


# ----------------------------------------------------------------------------------------------------------------------
def _store(reload: bool = False) -> dict:
    """
    Gives the stored preferences, reading them from disk the first time, or
    every time when reload is True. A file which cannot be read is moved aside
    and the preferences start empty, so a broken file never stops the app.

    Args:
        reload: Read from disk even if the preferences are already loaded.

    Returns:
        The scribble dictionary holding the stored preferences.

    """
    if Preferences.store is not None and not reload:
        return Preferences.store

    try:
        Preferences.store = scribble.get(scribble_id)

    except ValueError:
        # -- json raises a ValueError for a broken file. Keep it, so nothing
        # -- is lost, and start again with an empty one.
        location = _location()
        log.warning(f"The preferences in {location} could not be read, so they have been reset")

        os.replace(location, f"{location}.broken")
        Preferences.store = scribble.get(scribble_id)

    return Preferences.store


# ----------------------------------------------------------------------------------------------------------------------
def _location() -> str:
    """
    Gives the path of the preferences file. scribble only says this once a
    file has loaded, so it is worked out here for when one will not.

    Returns:
        The absolute path of the preferences file, whether it exists or not.

    """
    return os.path.join(scribble.STORAGE_DIRECTORY, f"{scribble_id}.json")


# -- Declared preferences
# ----------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class Preference:
    """
    The declaration of a preference: what it is called, its default, and the
    widget which edits it.

    Attributes:
        preference_id: The id the value is stored and read by, of the form
            area.plugin.name.
        default_value: The value used until the user stores one of their own.
            This must be JSON serialisable.
        ui_type: The identifier of the PreferenceWidget which edits it, such
            as "float" or "rgba". None means it is not shown to the user.
        label: What the preference is called in the user interface. When it
            is empty, the preferences panel uses the last part of the id.
        options: The choices offered by widgets which need them, such as
            "item" and "items", or the column headings of a "table". None
            for every other widget.
        owner: The name of whatever declared it, for warnings. Plugins have
            their class name filled in for them.
    """
    preference_id: str
    default_value: typing.Any
    ui_type: str | None
    label: str = ""
    options: list | None = None
    owner: str = ""


# ----------------------------------------------------------------------------------------------------------------------
def declare_preference(
    preference_id: str,
    default_value: typing.Any,
    ui_type: str | None,
    label: str = "",
    options: list | None = None,
    owner: str = "",
) -> Preference:
    """
    Registers a preference, so get_preference returns its default until the
    user stores a value and a preferences window can show it. When two
    declarations share an id the first one is kept, and a clash in their
    default or ui_type is reported.

    Args:
        preference_id: The id the value is stored and read by, of the form
            area.plugin.name.
        default_value: The value used until the user stores one of their own.
            This must be JSON serialisable.
        ui_type: The identifier of the PreferenceWidget which edits it, such as
            "float" or "rgba". None means it is not shown to the user.
        label: What the preference is called in the user interface. When it
            is empty, the preferences panel uses the last part of the id.
        options: The choices offered by widgets which need them, such as "item"
            and "items", or the column headings of a "table".
        owner: The name of whatever declares it, for warnings.

    Returns:
        The declaration which is in use, which is the existing one when the id
        was already declared.

    """
    # -- The first declaration wins, but a clash with it is reported, as the
    # -- second owner would otherwise be silently given the wrong default
    existing = Preferences.declarations.get(preference_id)
    if existing is not None:
        if existing.default_value != default_value or existing.ui_type != ui_type:
            log.warning(
                f"{owner} declares the preference {preference_id!r} with the default "
                f"{default_value!r} and ui_type {ui_type!r}, but {existing.owner} already "
                f"declared it with {existing.default_value!r} and {existing.ui_type!r}"
            )
        return copy.deepcopy(existing)

    # -- Hold a copy, so changing what was passed in does not change the default
    declaration = Preference(
        preference_id=preference_id,
        label=label,
        default_value=copy.deepcopy(default_value),
        ui_type=ui_type,
        options=copy.deepcopy(options),
        owner=owner,
    )
    Preferences.declarations[preference_id] = declaration
    return copy.deepcopy(declaration)


# ----------------------------------------------------------------------------------------------------------------------
def preference_declarations() -> dict:
    """
    Lists the declaration of every declared preference, for building a
    preferences window.

    Returns:
        A copy of each declaration, as {preference_id: Preference}.

    """
    return {
        preference_id: copy.deepcopy(declaration)
        for preference_id, declaration in Preferences.declarations.items()
    }


# ----------------------------------------------------------------------------------------------------------------------
def declared_preferences() -> dict:
    """
    Lists every declared preference with its default.

    Returns:
        {preference_id: default} for every declared preference.

    """
    return {
        preference_id: copy.deepcopy(declaration.default_value)
        for preference_id, declaration in Preferences.declarations.items()
    }


# ----------------------------------------------------------------------------------------------------------------------
def default_preference(preference_id: str, fallback: typing.Any = None) -> typing.Any:
    """
    Returns the declared default of a preference, whatever the user has stored.

    Args:
        preference_id: The id of the preference.
        fallback: Returned when the preference has not been declared.

    Returns:
        A copy of the declared default, or the fallback.

    """
    if preference_id not in Preferences.declarations:
        return fallback
    return copy.deepcopy(Preferences.declarations[preference_id].default_value)


# ----------------------------------------------------------------------------------------------------------------------
def declare_from_factory(factory):
    """
    Declares the preferences of every plugin in the factory, and of any plugins
    it loads later. Each plugin class gives them in a preferences attribute, as a
    list of Preference.

    Args:
        factory: The plugin factory to declare the preferences of.

    """
    def declare_all(*args):
        """
        Declares the preferences of every plugin the factory has loaded.

        Args:
            *args: Whatever the plugins_changed signal passes, which is not used.

        """
        for plugin in factory.plugins():
            # -- The plugin is the owner unless the declaration names another
            for declaration in getattr(plugin, "preferences", None) or []:
                declare_preference(
                    preference_id=declaration.preference_id,
                    label=declaration.label,
                    default_value=declaration.default_value,
                    ui_type=declaration.ui_type,
                    options=declaration.options,
                    owner=declaration.owner or plugin.__name__,
                )

    # -- Declare what is loaded now, then again whenever the plugins change.
    # -- The callback is kept alive here as the factory only holds it weakly.
    declare_all()
    factory.plugins_changed.connect(declare_all)
    Preferences.factory_callbacks.append(declare_all)

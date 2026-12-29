"""
The shortcuts of an App: what can be done with a key, and which keys do it.

Whoever has something to do registers it with the keys it has to begin with. The user
can give it others, so ask for the keys here rather than keeping them:

    shortcuts.register_shortcut(
        identifier="tool.move.toggle",
        callable_object=self.toggle,
        default_keys=["w"],
        label="Start or stop Move",
    )

A tool which handles keys by itself while it runs registers those too, and asks what a
key does rather than which key it is:

    shortcuts.register_running_key(
        identifier="tool.weight_brush.next_mode",
        tool="weight_brush",
        default_keys=["t"],
        label="Next mode",
    )
    if shortcuts.matches(identifier="tool.weight_brush.next_mode", key=key):

Identifiers are what the choices of the user are stored by, so do not change them. They
are of the form tool.<tool>.<action>, domain.<domain>, app.<action> or window.<action>.
"""
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import signalling

from ._keys import normalised_key
from .. import preferences

log = logging.getLogger(__name__)

# -- The keys the user has chosen, as {identifier: [key]}. No keys at all is a choice
# -- too. Those of a plugin which is not there now are kept for when it is.
KEYS_PREFERENCE = "internal.shortcuts"

# -- The keys of the domains, by their place in the bar from left to right. Nothing else
# -- can have them, even those with no domain yet, as one could be added.
DOMAIN_KEYS = "1234567890"

preferences.declare_preference(
    preference_id=KEYS_PREFERENCE,
    default_value={},
    ui_type=None,
    label="Shortcuts",
    owner="Shortcuts",
)


# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Shortcut:
    """
    Something which a key does. Ask the Shortcuts which keys those are now.
    """
    identifier: str
    callable_object: Callable | None = None
    default_keys: tuple[str, ...] = ()

    # -- What it does, such as "Undo", and anything to do besides pressing the key,
    # -- such as "hold and drag". Both are only for showing to the user.
    label: str = ""
    action: str = ""

    # -- The identifier of the tool which handles it while it runs, or empty when it
    # -- works at any time
    tool: str = ""

    # -- Whether the user can not give it other keys
    is_fixed: bool = False


# ----------------------------------------------------------------------------------------------------------------------
class Shortcuts:
    """
    The shortcuts of one App. Each App owns its own, so tools register with
    application().shortcuts rather than a shared instance. The keys the user has
    chosen are a preference, and so are the same for all of them.
    """

    # -- Emitted when the keys of anything may have changed
    changed: signalling.Signal = signalling.Signal()

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self):
        """
        Creates an empty set of shortcuts.

        """
        self._registry: dict[str, Shortcut] = {}

        # -- What has been logged, as a key is looked up often
        self._reported: set[tuple[str, str, str]] = set()

    # -- Registering
    # ------------------------------------------------------------------------------------------------------------------
    def register_shortcut(
        self,
        identifier: str,
        callable_object: Callable,
        default_keys: Iterable[str] = (),
        label: str = "",
        is_fixed: bool = False,
    ) -> Shortcut:
        """
        Registers a callable under an identifier, replacing anything which already
        has that identifier.

        Args:
            identifier: The name to store its keys by, such as "tool.move.toggle".
            callable_object: What to call when one of its keys is pressed.
            default_keys: The keys it has until the user chooses others, with the one
                to show first. It can have none.
            label: What it does, such as "Undo", to show beside the key.
            is_fixed: Whether the user can not give it other keys. Only then can it
                have one of DOMAIN_KEYS.

        Returns:
            The shortcut, which unregister_shortcut takes.

        """
        return self._add(
            shortcut=Shortcut(
                identifier=identifier,
                callable_object=callable_object,
                default_keys=_normalised(keys=default_keys) if is_fixed else _defaults(
                    identifier=identifier,
                    keys=default_keys,
                ),
                label=label,
                is_fixed=is_fixed,
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def register_running_key(
        self,
        identifier: str,
        tool: str,
        default_keys: Iterable[str],
        label: str,
        action: str = "",
    ) -> Shortcut:
        """
        Registers something which a tool does with a key by itself while it runs.
        Pressing the key calls nothing from here: the tool asks matches.

        Args:
            identifier: The name to store its keys by.
            tool: The identifier of the tool.
            default_keys: The keys it has until the user chooses others.
            label: What it does, such as "Strength".
            action: What to do besides pressing it, such as "hold and drag".

        Returns:
            The shortcut.

        """
        return self._add(
            shortcut=Shortcut(
                identifier=identifier,
                default_keys=_defaults(
                    identifier=identifier,
                    keys=default_keys,
                ),
                label=label,
                action=action,
                tool=tool,
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def declare_key(self, identifier: str, key: str, label: str, action: str = "") -> Shortcut:
        """
        Describes a key which can not be changed, such as one held during a drag, so
        that the user can be shown it. Pressing it does nothing here.

        Args:
            identifier: The name to find it by.
            key: The key, such as "escape", or only what is held, such as "shift".
            label: What it does, such as "Smooth".
            action: What to do besides pressing it, such as "drag".

        Returns:
            The description, which has nothing to call.

        """
        return self._add(
            shortcut=Shortcut(
                identifier=identifier,
                default_keys=(key,),
                label=label,
                action=action,
                is_fixed=True,
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def unregister_shortcut(self, shortcut: Shortcut) -> None:
        """
        Takes a shortcut away, such as when the widget it acts on is gone. Does
        nothing if another has since been registered under its identifier.

        This does not emit changed, as it is called while an interface is being
        deleted, whose widgets may be listening.

        Args:
            shortcut: What register_shortcut gave.

        """
        if self._registry.get(shortcut.identifier) is shortcut:
            del self._registry[shortcut.identifier]

    # -- Asking
    # ------------------------------------------------------------------------------------------------------------------
    def shortcut(self, identifier: str) -> Shortcut | None:
        """
        Gives a shortcut, or a key which was declared, to show to the user.

        Args:
            identifier: The name it was registered under.

        Returns:
            The shortcut, or None when there is none.

        """
        return self._registry.get(identifier)

    # ------------------------------------------------------------------------------------------------------------------
    def shortcuts(self) -> list[Shortcut]:
        """
        Gives everything which was registered or declared.

        Returns:
            The shortcuts, in the order they were registered.

        """
        return list(self._registry.values())

    # ------------------------------------------------------------------------------------------------------------------
    def keys(self, identifier: str) -> list[str]:
        """
        Gives the keys which do something now. One the user has given to something
        else is no longer a default.

        Args:
            identifier: The name it was registered under.

        Returns:
            The keys, such as ["ctrl+shift+z", "ctrl+y"], with the one to show first.
            It is empty if there are none, or no such shortcut.

        """
        shortcut = self._registry.get(identifier)
        if shortcut is None:
            return []
        if shortcut.is_fixed:
            return list(shortcut.default_keys)

        chosen = self._chosen_keys()
        if identifier in chosen:
            return chosen[identifier]

        taken = {}
        for other in self._registry.values():
            if other.identifier in chosen and _apply_together(first=shortcut, second=other):
                taken.update(dict.fromkeys(chosen[other.identifier], other.identifier))

        for key in shortcut.default_keys:
            if key in taken:
                self._report(
                    key=key,
                    winner=taken[key],
                    loser=identifier,
                )
        return [
            key
            for key in shortcut.default_keys
            if key not in taken
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def key(self, identifier: str) -> str | None:
        """
        Gives the key to show for a shortcut, which is the first it has.

        Args:
            identifier: The name it was registered under.

        Returns:
            The key, such as "ctrl+z", or None if there is no such shortcut or it has
            no key.

        """
        return next(iter(self.keys(identifier=identifier)), None)

    # ------------------------------------------------------------------------------------------------------------------
    def matches(self, identifier: str, key: str) -> bool:
        """
        Says whether a key is one of those of a shortcut. A tool asks this about each
        key it is given while it runs.

        Args:
            identifier: The name it was registered under.
            key: The key in its canonical form.

        Returns:
            True if it is.

        """
        return key in self.keys(identifier=identifier)

    # ------------------------------------------------------------------------------------------------------------------
    def get_registered_callable(self, shortcut_key: str) -> Callable | None:
        """
        Finds the callable bound to a key.

        Args:
            shortcut_key: The key which was pressed.

        Returns:
            The callable of the first shortcut bound to that key, or None if no
            shortcut is bound to it.

        """
        found = [
            shortcut
            for shortcut in self._registry.values()
            if shortcut.callable_object is not None
            and self.matches(identifier=shortcut.identifier, key=shortcut_key)
        ]
        for other in found[1:]:
            self._report(
                key=shortcut_key,
                winner=found[0].identifier,
                loser=other.identifier,
            )
        return found[0].callable_object if found else None

    # ------------------------------------------------------------------------------------------------------------------
    def is_customised(self, identifier: str) -> bool:
        """
        Says whether the user has chosen the keys of a shortcut.

        Args:
            identifier: The name it was registered under.

        Returns:
            True if they have, even if they are the same as the defaults.

        """
        shortcut = self._registry.get(identifier)
        is_fixed = shortcut is not None and shortcut.is_fixed
        return not is_fixed and identifier in self._chosen_keys()

    # ------------------------------------------------------------------------------------------------------------------
    def clashing(self, identifier: str, key: str) -> list[Shortcut]:
        """
        Finds what else a key does at the same time, so that only one of them could
        ever happen.

        Args:
            identifier: The shortcut which has the key, or could be given it.
            key: The key in its canonical form.

        Returns:
            The other shortcuts.

        """
        shortcut = self._changeable(identifier=identifier)
        return [
            other
            for other in self._others_with(identifier=identifier, key=key)
            if _apply_together(first=shortcut, second=other)
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def overlapping(self, identifier: str, key: str) -> list[Shortcut]:
        """
        Finds what else a key does at another time: while a tool runs, its own keys
        are used before those which work at any time. That is allowed, but the user
        may want to know. The keys of one tool are left out, as it starts with a key
        which can also do something while it runs.

        Args:
            identifier: The shortcut which has the key, or could be given it.
            key: The key in its canonical form.

        Returns:
            The other shortcuts.

        """
        shortcut = self._changeable(identifier=identifier)
        return [
            other
            for other in self._others_with(identifier=identifier, key=key)
            if bool(other.tool) != bool(shortcut.tool)
            and not other.identifier.startswith(f"tool.{shortcut.tool}.")
            and not shortcut.identifier.startswith(f"tool.{other.tool}.")
        ]

    # -- Changing
    # ------------------------------------------------------------------------------------------------------------------
    def set_keys(self, identifier: str, keys: Iterable[str]) -> None:
        """
        Chooses the keys of a shortcut, and remembers them.

        Args:
            identifier: The name it was registered under.
            keys: The keys, with the one to show first, or none at all.

        Raises:
            ValueError: If it can not be changed, or one of them can not be used.

        """
        self._changeable(identifier=identifier)
        chosen = self._chosen_keys()
        chosen[identifier] = _usable(keys=keys)
        self._store(chosen=chosen)

    # ------------------------------------------------------------------------------------------------------------------
    def give_key(self, identifier: str, key: str, replaces: str | None = None) -> None:
        """
        Gives a shortcut one more key, taking it from whatever it clashes with.

        Args:
            identifier: The name it was registered under.
            key: The key.
            replaces: One of its keys, which the new one goes in place of.

        Raises:
            ValueError: If it can not be changed, or the key can not be used.

        """
        self._changeable(identifier=identifier)
        key, = _usable(keys=[key])
        chosen = self._chosen_keys()

        # -- A default is no longer one once this has it, so only what was chosen has
        # -- to be changed
        for other in self.clashing(identifier=identifier, key=key):
            if other.identifier in chosen:
                chosen[other.identifier].remove(key)

        keys = [
            key if own == replaces else own
            for own in self.keys(identifier=identifier)
        ]
        chosen[identifier] = list(dict.fromkeys([*keys, key]))
        self._store(chosen=chosen)

    # ------------------------------------------------------------------------------------------------------------------
    def reset_keys(self, identifier: str) -> None:
        """
        Goes back to the default keys of a shortcut, apart from any which the user has
        given to something else.

        Args:
            identifier: The name it was registered under.

        """
        chosen = self._chosen_keys()
        if chosen.pop(identifier, None) is not None:
            self._store(chosen=chosen)

    # ------------------------------------------------------------------------------------------------------------------
    def reset_all_keys(self) -> None:
        """
        Goes back to the default keys of everything.

        """
        self._store(chosen={})

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _add(self, shortcut: Shortcut) -> Shortcut:
        """
        Registers a shortcut, replacing any with its identifier.

        Args:
            shortcut: The shortcut.

        Returns:
            The same shortcut.

        """
        self._registry[shortcut.identifier] = shortcut
        self.changed.emit()
        return shortcut

    # ------------------------------------------------------------------------------------------------------------------
    def _changeable(self, identifier: str) -> Shortcut:
        """
        Gives a shortcut whose keys the user can choose.

        Args:
            identifier: The name it was registered under.

        Returns:
            The shortcut.

        Raises:
            ValueError: If there is none, or its key is fixed.

        """
        shortcut = self._registry.get(identifier)
        if shortcut is None or shortcut.is_fixed:
            raise ValueError(f"{identifier!r} is not a shortcut whose keys can be changed")
        return shortcut

    # ------------------------------------------------------------------------------------------------------------------
    def _others_with(self, identifier: str, key: str) -> list[Shortcut]:
        """
        Finds what else has a key, at any time. Keys which are fixed are left out.

        Args:
            identifier: The shortcut to leave out.
            key: The key in its canonical form.

        Returns:
            The other shortcuts.

        """
        return [
            other
            for other in self._registry.values()
            if other.identifier != identifier
            and not other.is_fixed
            and self.matches(identifier=other.identifier, key=key)
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def _report(self, key: str, winner: str, loser: str) -> None:
        """
        Logs that a key does one thing and not another, once.

        Args:
            key: The key.
            winner: The identifier of what it does.
            loser: The identifier of what it does not.

        """
        if (key, winner, loser) not in self._reported:
            self._reported.add((key, winner, loser))
            log.info("The key '%s' is for '%s', and so not for '%s'", key, winner, loser)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _chosen_keys() -> dict[str, list[str]]:
        """
        Reads the keys the user has chosen. Anything which is not a list of keys, such
        as after the file was edited by hand, is left out, and so are the keys of the
        domains. If that leaves none of them, nothing was chosen.

        Returns:
            {identifier: keys}, which can be changed.

        """
        stored = preferences.get_preference(preference_id=KEYS_PREFERENCE)
        if not isinstance(stored, dict):
            return {}
        chosen = {}
        for identifier, keys in stored.items():
            if not isinstance(keys, list):
                continue
            usable = [
                key
                for key in keys
                if isinstance(key, str) and not is_domain_key(key=key)
            ]
            if usable or not keys:
                chosen[identifier] = usable
        return chosen

    # ------------------------------------------------------------------------------------------------------------------
    def _store(self, chosen: dict[str, list[str]]) -> None:
        """
        Remembers the keys the user has chosen.

        Args:
            chosen: {identifier: keys}.

        """
        preferences.set_preference(preference_id=KEYS_PREFERENCE, value=chosen)
        self.changed.emit()


# ----------------------------------------------------------------------------------------------------------------------
def _apply_together(first: Shortcut, second: Shortcut) -> bool:
    """
    Says whether two shortcuts are used at the same time: at any time, or while the
    same tool runs.

    Args:
        first: A shortcut.
        second: Another.

    Returns:
        True if a key could only do one of them.

    """
    return first.tool == second.tool and not first.is_fixed and not second.is_fixed


# ----------------------------------------------------------------------------------------------------------------------
def _normalised(keys: Any) -> tuple[str, ...]:
    """
    Puts keys in their canonical form.

    Args:
        keys: The keys, however they are written, such as ["Ctrl+Z"].

    Returns:
        The keys, without repeats.

    Raises:
        TypeError: If it is one key rather than several.

    """
    if isinstance(keys, str):
        raise TypeError(f"Give a list of keys, such as [{keys!r}]")
    return tuple(dict.fromkeys(map(normalised_key, keys)))


# ----------------------------------------------------------------------------------------------------------------------
def is_domain_key(key: str) -> bool:
    """
    Says whether a key is kept for the domains. A number with a modifier is not.

    Args:
        key: The key in its canonical form.

    Returns:
        True if it is.

    """
    return key in tuple(DOMAIN_KEYS)


# ----------------------------------------------------------------------------------------------------------------------
def _defaults(identifier: str, keys: Iterable[str]) -> tuple[str, ...]:
    """
    Puts the default keys of a shortcut in their canonical form. Any which are kept for
    the domains are left out, as that is no reason for a whole tool not to load.

    Args:
        identifier: The shortcut.
        keys: The keys.

    Returns:
        The keys, without repeats.

    """
    usable = []
    for key in _normalised(keys=keys):
        if is_domain_key(key=key):
            log.warning("The key '%s' is kept for the domains, so '%s' can not have it", key, identifier)
        else:
            usable.append(key)
    return tuple(usable)


# ----------------------------------------------------------------------------------------------------------------------
def _usable(keys: Iterable[str]) -> list[str]:
    """
    Puts keys the user chose in their canonical form.

    Args:
        keys: The keys.

    Returns:
        The keys, without repeats.

    Raises:
        ValueError: If one is escape, which always stops what is running, or is kept
            for the domains.

    """
    usable = list(_normalised(keys=keys))
    if "escape" in usable:
        raise ValueError("Escape stops what is running, so it can not be a shortcut")
    if any(map(is_domain_key, usable)):
        raise ValueError("The number keys switch domains, so they can not be used for anything else")
    return usable

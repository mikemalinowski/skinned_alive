"""
The canonical form of a key press, which App.handle_key, the shortcuts and an
interaction's key_down handler all use. Whatever the key comes from, a Qt
event or a canvas event, it is turned into this form here, so there is only
one place which decides it:

    * The modifiers come first, in a fixed order and lower case: ctrl, alt,
      shift, meta. Each is followed by a "+", then the key, such as
      "ctrl+shift+z".
    * Letters are lower case, and shift is a modifier, so shift and z is
      "shift+z", never "Z".
    * Keys without a character have names: escape, enter, tab, space,
      backspace, delete, insert, up, down, left, right, home, end, pageup,
      pagedown and f1 to f12.
    * Punctuation is the character itself, such as "[" or "/".
    * Pressing a modifier on its own gives no key at all.

    canonical_key("Z", ["Control", "Shift"])   # "ctrl+shift+z"
    canonical_key("Escape", [])                # "escape"
"""
from typing import Iterable

# -- The modifiers, in the order they are written, along with the other names
# -- they are given by Qt, pygfx and rendercanvas
_MODIFIER_ORDER = ("ctrl", "alt", "shift", "meta")
_MODIFIER_NAMES = {
    "ctrl": "ctrl",
    "control": "ctrl",
    "alt": "alt",
    "option": "alt",
    "shift": "shift",
    "meta": "meta",
    "super": "meta",
    "cmd": "meta",
    "command": "meta",
    "win": "meta",
}

# -- Named keys, by the lower case names the sources give them
_NAMED_KEYS = {
    "escape": "escape",
    "esc": "escape",
    "enter": "enter",
    "return": "enter",
    "tab": "tab",
    "backtab": "tab",
    " ": "space",
    "space": "space",
    "backspace": "backspace",
    "delete": "delete",
    "del": "delete",
    "insert": "insert",
    "arrowup": "up",
    "up": "up",
    "arrowdown": "down",
    "down": "down",
    "arrowleft": "left",
    "left": "left",
    "arrowright": "right",
    "right": "right",
    "home": "home",
    "end": "end",
    "pageup": "pageup",
    "pagedown": "pagedown",
    **{
        f"f{number}": f"f{number}"
        for number in range(1, 13)
    },
}

# -- Keys which are only a modifier, or a lock, and so are never a key press
# -- on their own
_NOT_KEYS = {
    *_MODIFIER_NAMES,
    "capslock",
    "numlock",
    "scrolllock",
    "altgr",
}


# ----------------------------------------------------------------------------------------------------------------------
def canonical_key(key: str, modifiers: Iterable[str] = ()) -> str | None:
    """
    Turns a key and the modifiers held with it into the canonical form.

    A control character, which some sources give for a letter pressed with
    ctrl held (ctrl and z gives "\\x1a"), is turned back into its letter.

    Args:
        key: The key, by its character, such as "z" or "[", or by its name,
            such as "Escape" or "ArrowUp". Case does not matter.
        modifiers: The names of the modifiers held, such as ["Control",
            "Shift"]. Case does not matter, and unknown names are ignored.

    Returns:
        The key in canonical form, such as "ctrl+shift+z", or None if the
        key was only a modifier or was empty.

    """
    if not key:
        return None

    # -- A letter pressed with ctrl can arrive as its control character
    if len(key) == 1 and 1 <= ord(key) <= 26:
        key = chr(ord(key) + ord("a") - 1)

    lowered = key.lower()
    if lowered in _NOT_KEYS:
        return None

    name = _NAMED_KEYS.get(lowered, lowered)

    # -- The modifiers in their fixed order, without repeats
    held = {
        _MODIFIER_NAMES[modifier.lower()]
        for modifier in modifiers
        if modifier.lower() in _MODIFIER_NAMES
    }
    prefix = [
        modifier
        for modifier in _MODIFIER_ORDER
        if modifier in held
    ]

    return "+".join(prefix + [name])


# ----------------------------------------------------------------------------------------------------------------------
def split_key(key: str) -> tuple[list[str], str]:
    """
    Takes a key apart into what is held and what is pressed.

    Args:
        key: The key, such as "ctrl+shift+z" or "ctrl++".

    Returns:
        The names of the modifiers, and the key without them.

    """
    # -- The plus key is a plus itself
    if key.endswith("+"):
        held, name = key[:-1], "+"
    else:
        held, _, name = key.rpartition("+")
    modifiers = [
        modifier
        for modifier in held.split("+")
        if modifier
    ]
    return modifiers, name


# ----------------------------------------------------------------------------------------------------------------------
def normalised_key(key: str) -> str:
    """
    Puts a key which someone wrote into the canonical form.

    Args:
        key: The key, such as "Shift+Ctrl+Z".

    Returns:
        The key, such as "ctrl+shift+z".

    Raises:
        ValueError: If it is not a key, or has a modifier there is no such thing as.

    """
    modifiers, name = split_key(key=key)
    canonical = canonical_key(
        key=name,
        modifiers=modifiers,
    )
    unknown = {
        modifier.lower()
        for modifier in modifiers
    }.difference(_MODIFIER_NAMES)
    if canonical is None or unknown:
        raise ValueError(f"{key!r} is not a key")
    return canonical

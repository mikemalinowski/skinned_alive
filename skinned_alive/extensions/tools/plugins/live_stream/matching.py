"""
Finds what is in the scene for the names which an application has sent.
"""
from collections.abc import Iterable
from typing import Any


# ----------------------------------------------------------------------------------------------------------------------
def matching(names: Iterable[str], candidates: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    """
    Finds things by name. A namespace, which Maya puts before a colon, only has to be the
    same when there is something which has it.

    Args:
        names: The names which were sent.
        candidates: The (name, thing) of everything there is. The first with a name is
            the one which is used.

    Returns:
        {name which was sent: thing}, where nothing is in there twice.

    """
    by_name, by_short_name = {}, {}
    for name, thing in candidates:
        by_name.setdefault(name, thing)
        by_short_name.setdefault(short_name(name=name), thing)

    names = list(names)
    found = {
        name: by_name[name]
        for name in names
        if name in by_name
    }
    used = {
        id(thing)
        for thing in found.values()
    }
    for name in names:
        thing = by_short_name.get(short_name(name=name))
        if name not in found and thing is not None and id(thing) not in used:
            found[name] = thing
            used.add(id(thing))
    return found


# ----------------------------------------------------------------------------------------------------------------------
def short_name(name: str) -> str:
    """
    Takes the namespace off a name.

    Args:
        name: The name, such as "hero:spine".

    Returns:
        The name, such as "spine".

    """
    return name.rsplit(":", 1)[-1]

"""
Works out what the copies of some bones are called.
"""
import re
from collections.abc import Callable


# ----------------------------------------------------------------------------------------------------------------------
def renamed(name: str, search: str, replacement: str) -> str:
    """
    Replaces every match in a name.

    Args:
        name: The name.
        search: The regular expression to look for. A re.error is raised if it is not
            valid, or if the replacement does not suit it.
        replacement: What to replace each match with.

    Returns:
        The new name, which is the same when nothing matches.

    """
    return re.sub(search, replacement, name) if search else name


# ----------------------------------------------------------------------------------------------------------------------
def new_names(
    names: list[str],
    search: str,
    replacement: str,
    problem_of_name: Callable[[str], str],
) -> tuple[list[str], str]:
    """
    Works out the names of some copies, and whether they can be used.

    Args:
        names: The names of the bones being copied.
        search: The regular expression to look for.
        replacement: What to replace each match with.
        problem_of_name: Given a name, says why it can not be used, or gives nothing
            when it can be.

    Returns:
        The new names, which are empty when the search is not valid, and what is wrong,
        which is empty when nothing is.

    """
    try:
        results = [
            renamed(name=name, search=search, replacement=replacement)
            for name in names
        ]
    except (re.error, IndexError) as error:
        return [], f"The search or the replacement is not valid: {error}"

    for index, name in enumerate(results):
        problem = problem_of_name(name)
        if problem:
            return results, problem
        if name in results[:index]:
            return results, f"Two copies would be called {name}"
    return results, ""

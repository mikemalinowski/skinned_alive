"""
Copies dcc_plugins/shared/stream_client.py into the plugins for Maya and Blender, so that
each of them is a single file which can be installed as it is:

    .\\venv\\Scripts\\python.exe scripts\\build_dcc_plugins.py

Run it after changing that file. A test fails when a plugin has an old copy.
"""
import ast
import os

FOLDER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dcc_plugins")
SHARED = os.path.join(FOLDER, "shared", "stream_client.py")
PLUGINS = [
    os.path.join(FOLDER, "maya", "skinned_alive_stream.py"),
    os.path.join(FOLDER, "blender", "skinned_alive_stream.py"),
]

# -- What the copy goes between
START = "# -- BUNDLED: start\n"
END = "# -- BUNDLED: end\n"


# ----------------------------------------------------------------------------------------------------------------------
def read(path: str) -> str:
    """
    Reads a file.

    Args:
        path: The path.

    Returns:
        The text.

    """
    with open(path, encoding="utf-8") as stream:
        return stream.read()


# ----------------------------------------------------------------------------------------------------------------------
def imports(text: str) -> list[ast.stmt]:
    """
    Finds the imports at the top level of a file.

    Args:
        text: The text of the file.

    Returns:
        The statements.

    """
    return [
        node
        for node in ast.parse(text).body
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]


# ----------------------------------------------------------------------------------------------------------------------
def built(path: str) -> str:
    """
    Puts the shared code into a plugin. Raises a ValueError if the plugin does not import
    what that needs, as its imports are not copied.

    Args:
        path: The path of the plugin.

    Returns:
        The text the plugin should have.

    """
    shared, plugin = read(path=SHARED), read(path=path)
    needed = imports(text=shared)
    missing = {
        ast.unparse(node)
        for node in needed
    } - {
        ast.unparse(node)
        for node in imports(text=plugin)
    }
    if missing:
        raise ValueError(f"{path} needs {', '.join(sorted(missing))}")

    lines = shared.splitlines(keepends=True)
    code = "".join(lines[needed[-1].end_lineno:]).strip("\n")
    before, rest = plugin.split(START)
    _, after = rest.split(END)
    return f"{before}{START}{code}\n{END}{after}"


# ----------------------------------------------------------------------------------------------------------------------
def main() -> None:
    """
    Writes the plugins which are out of date.

    """
    for path in PLUGINS:
        text = built(path=path)
        is_current = text == read(path=path)
        if not is_current:
            with open(path, "w", encoding="utf-8", newline="\n") as stream:
                stream.write(text)
        print(f"{path}: {'already up to date' if is_current else 'written'}")


if __name__ == "__main__":
    main()

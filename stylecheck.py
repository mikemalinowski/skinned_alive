"""
Checks the rules of codestyle.md which can be checked by a script:

    * A separator ending at column 120 directly above every class, function and
      method (above any decorators), and none above nested functions.
    * A docstring on every function and method which starts with a newline and
      ends with a blank line.
    * Every comprehension is stacked over more than one line.
    * No line is longer than 120 characters.
    * Imports are grouped as stdlib, then third party, then relative.

Run it directly to check the whole library. The tests also run it, through
check_folder, so that the code stays within the guide.
"""
import ast
import os
import sys

# -- The folder which is checked when this file is run directly
FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skinned_alive")

# -- Every line, separators included, ends at this column
WIDTH = 120

_STDLIB = set(sys.stdlib_module_names)

_FUNCTION_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef)
_COMPREHENSION_TYPES = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


# ----------------------------------------------------------------------------------------------------------------------
def separator_for(column: int) -> str:
    """
    Builds the separator line for a definition at the given indentation.

    Args:
        column: The column the definition starts at.

    Returns:
        The separator, which always ends at WIDTH.

    """
    return " " * column + "# " + "-" * (WIDTH - column - 2)


# ----------------------------------------------------------------------------------------------------------------------
def check_file(path: str) -> list[str]:
    """
    Checks a single python file against the guide.

    Args:
        path: The path of the file to check.

    Returns:
        A description of each problem, prefixed with its line number. The list
        is empty when the file follows the guide.

    """
    with open(path, encoding="utf-8") as stream:
        source = stream.read()

    lines = source.splitlines()
    tree = ast.parse(source)

    problems = _check_lines(lines=lines)
    problems.extend(_check_definitions(node=tree, lines=lines, nested=False))
    problems.extend(_check_comprehensions(tree=tree))
    problems.extend(_check_imports(tree=tree))

    # -- Report in the order the problems appear in the file
    problems.sort(key=lambda problem: int(problem.split(":")[0]))
    return problems


# ----------------------------------------------------------------------------------------------------------------------
def check_folder(folder: str) -> list[str]:
    """
    Checks every python file in a folder and its sub folders.

    Args:
        folder: The folder to check.

    Returns:
        A description of each problem, prefixed with its file path and line
        number. The list is empty when every file follows the guide.

    """
    problems = []
    for root, _, filenames in os.walk(folder):
        python_files = [
            filename
            for filename in sorted(filenames)
            if filename.endswith(".py")
        ]
        for filename in python_files:
            path = os.path.join(root, filename)
            problems.extend(
                f"{path}:{problem}"
                for problem in check_file(path=path)
            )
    return problems


# ----------------------------------------------------------------------------------------------------------------------
def _check_lines(lines: list[str]) -> list[str]:
    """
    Checks the length of every line, and that every separator ends at WIDTH.

    Args:
        lines: The lines of the file.

    Returns:
        A description of each problem, prefixed with its line number.

    """
    problems = []
    for number, line in enumerate(lines, 1):
        if len(line) > WIDTH:
            problems.append(f"{number}: line is {len(line)} characters long")

        # -- Only long runs of dashes are separators. Short ones such as
        # -- "# --" are the start of an ordinary comment
        stripped = line.strip()
        is_separator = stripped.startswith("# --") and set(stripped[2:]) == {"-"} and len(stripped) > 20
        if not is_separator:
            continue

        indent = len(line) - len(line.lstrip())
        if line != separator_for(column=indent):
            problems.append(f"{number}: separator does not end at column {WIDTH}")

    return problems


# ----------------------------------------------------------------------------------------------------------------------
def _check_definitions(node: ast.AST, lines: list[str], nested: bool) -> list[str]:
    """
    Checks the separators and docstrings of every class and function within
    the given node, recursing into their bodies.

    Args:
        node: The node whose children are checked.
        lines: The lines of the file.
        nested: True when the node is inside a function, where definitions get
            no separator.

    Returns:
        A description of each problem, prefixed with its line number.

    """
    problems = []
    for child in ast.iter_child_nodes(node):
        if not isinstance(child, (ast.ClassDef, *_FUNCTION_TYPES)):
            problems.extend(_check_definitions(node=child, lines=lines, nested=nested))
            continue

        # -- The separator sits above the first decorator, if there is one
        decorator_lines = [
            decorator.lineno
            for decorator in child.decorator_list
        ]
        first_line = min(decorator_lines + [child.lineno])
        line_above = lines[first_line - 2] if first_line >= 2 else ""
        has_separator = line_above == separator_for(column=child.col_offset)

        if nested and has_separator:
            problems.append(f"{first_line}: nested function {child.name} should not have a separator")

        if not nested and not has_separator:
            problems.append(f"{first_line}: {child.name} has no separator directly above it")

        is_function = isinstance(child, _FUNCTION_TYPES)
        if is_function:
            problems.extend(_check_docstring(function=child))

        problems.extend(_check_definitions(node=child, lines=lines, nested=nested or is_function))

    return problems


# ----------------------------------------------------------------------------------------------------------------------
def _check_docstring(function: ast.FunctionDef) -> list[str]:
    """
    Checks that a function has a docstring laid out as the guide shows.

    Args:
        function: The function to check.

    Returns:
        A description of each problem, prefixed with its line number.

    """
    docstring = ast.get_docstring(function, clean=False)
    if docstring is None:
        return [f"{function.lineno}: {function.name} has no docstring"]

    problems = []
    if not docstring.startswith("\n"):
        problems.append(f"{function.lineno}: {function.name} docstring does not start with a newline")

    # -- The closing quotes follow a blank line, so the text ends with two
    # -- newlines and then only the indentation
    if not docstring.rstrip(" ").endswith("\n\n"):
        problems.append(f"{function.lineno}: {function.name} docstring does not end with a blank line")

    return problems


# ----------------------------------------------------------------------------------------------------------------------
def _check_comprehensions(tree: ast.AST) -> list[str]:
    """
    Checks that every comprehension is stacked over more than one line.

    Args:
        tree: The parsed file.

    Returns:
        A description of each problem, prefixed with its line number.

    """
    return [
        f"{node.lineno}: comprehension is not stacked"
        for node in ast.walk(tree)
        if isinstance(node, _COMPREHENSION_TYPES)
        if node.lineno == node.end_lineno
    ]


# ----------------------------------------------------------------------------------------------------------------------
def _check_imports(tree: ast.Module) -> list[str]:
    """
    Checks that the module level imports are grouped as stdlib, then third
    party, then relative. Absolute skinned_alive imports count as third party,
    which lets plugins put them last.

    Args:
        tree: The parsed file.

    Returns:
        A description of each problem, prefixed with its line number.

    """
    problems = []
    previous_group = 0
    for node in tree.body:
        if isinstance(node, ast.Import):
            module = node.names[0].name
        elif isinstance(node, ast.ImportFrom):
            module = "." if node.level else node.module or ""
        else:
            continue

        # -- 0 is the stdlib, 1 third party and 2 relative
        if module == ".":
            group = 2
        elif module.split(".")[0] in _STDLIB:
            group = 0
        else:
            group = 1

        if group < previous_group:
            problems.append(f"{node.lineno}: import is out of group order")

        previous_group = max(previous_group, group)

    return problems


if __name__ == "__main__":
    found = check_folder(folder=FOLDER)
    for problem in found:
        print(problem)
    print(f"{len(found)} problems")

"""
Builds the member listings of the documentation from the source code, so the
signatures, docstrings, undo labels and signals shown in the docs are always
the ones in the code.

Pages keep the generated part between two markers:

    <!-- members:module.path:ClassName -->
    ...generated...
    <!-- /members -->

or, for a plugin, <!-- members:plugin:traits:skin -->. Options may follow the
target: prefix=Anchor sets the id prefix, private keeps _methods.

Run this file to refresh every marked block in the docs folder after the code
changes:

    .\\venv\\Scripts\\python.exe docs\\_tools\\reference.py
"""
import ast
import html
import importlib
import inspect
import os
import re
import textwrap
import warnings

# -- Some docstrings in the source hold backslashes; parsing them is fine
warnings.filterwarnings("ignore", category=SyntaxWarning)

DOCS_DIRECTORY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPOSITORY_DIRECTORY = os.path.dirname(DOCS_DIRECTORY)

MARKER_PATTERN = re.compile(
    r"<!-- members:(?P<target>\S+)(?P<options>[^>]*)-->.*?<!-- /members -->",
    re.DOTALL,
)

# -- A marker names a plugin by its factory and identifier rather than its module,
# -- as plugin:<factory>:<identifier>
FACTORIES = {
    "traits": ("skinned_alive.extensions.traits.base", "trait_factory"),
    "skin_layers": ("skinned_alive.extensions.traits.plugins.skin.layer_factory", "skin_layer_factory"),
    "drawables": ("skinned_alive.extensions.drawables.base", "drawable_factory"),
    "bone_draw_styles": (
        "skinned_alive.extensions.drawables.plugins.bone_draw.draw_style",
        "bone_draw_style_factory",
    ),
    "selectors": ("skinned_alive.extensions.selectors.base", "selection_type_factory"),
    "tools": ("skinned_alive.extensions.tools.base", "tool_factory"),
    "translators": ("skinned_alive.extensions.translators.base", "translator_factory"),
    "panels": ("skinned_alive.extensions.panels.base", "panel_factory"),
    "libraries": ("skinned_alive.extensions.libraries.base", "library_factory"),
}


# ----------------------------------------------------------------------------------------------------------------------
def resolve(target: str) -> type:
    """
    Finds the class a marker names.

    Args:
        target: Either module.path:ClassName or plugin:factory:identifier.

    Returns:
        The class.

    """
    if target.startswith("functions:"):
        _, module_name, names = target.split(":", 2)
        module = importlib.import_module(module_name)
        return [
            getattr(module, name)
            for name in names.split(",")
        ]

    if target.startswith("plugin:"):
        _, factory_name, identifier = target.split(":", 2)
        module_name, function_name = FACTORIES[factory_name]
        factory = getattr(importlib.import_module(module_name), function_name)()
        return factory.request(identifier)

    module_name, class_name = target.split(":")
    return getattr(importlib.import_module(module_name), class_name)

SIGNAL_TYPES = {"Signal", "WeakSignal"}
UNDO_DECORATORS = {"undoable", "undo_chunk"}


# ----------------------------------------------------------------------------------------------------------------------
def class_node(cls: type) -> ast.ClassDef:
    """
    Finds the ast node of a class in its source file.

    Args:
        cls: The class.

    Returns:
        The ClassDef node.

    """
    source = textwrap.dedent(inspect.getsource(cls))
    return next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef)
    )


# ----------------------------------------------------------------------------------------------------------------------
def _decorator_name(decorator: ast.expr) -> tuple[str, str | None]:
    """
    Gives the name of a decorator and, for undoable or undo_chunk, its label.

    Args:
        decorator: The decorator node.

    Returns:
        (name, label or None)

    """
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    if isinstance(target, ast.Attribute):
        name = target.attr
    elif isinstance(target, ast.Name):
        name = target.id
    else:
        name = ""

    label = None
    if name in UNDO_DECORATORS and isinstance(decorator, ast.Call) and decorator.args:
        if isinstance(decorator.args[0], ast.Constant):
            label = str(decorator.args[0].value)
    return name, label


# ----------------------------------------------------------------------------------------------------------------------
def _summary(docstring: str | None) -> str:
    """
    Gives the first paragraph of a docstring as one line.

    Args:
        docstring: The docstring, or None.

    Returns:
        The first paragraph.

    """
    if not docstring:
        return ""
    paragraph = docstring.strip().split("\n\n")[0]
    return " ".join(
        line.strip()
        for line in paragraph.splitlines()
    )


# ----------------------------------------------------------------------------------------------------------------------
def _returns(docstring: str | None) -> str:
    """
    Gives the text of the Returns section of a docstring, if it has one.

    Args:
        docstring: The docstring, or None.

    Returns:
        The returns text, or an empty string.

    """
    if not docstring or "Returns:" not in docstring:
        return ""
    section = docstring.split("Returns:", 1)[1].strip().split("\n\n")[0]
    return " ".join(
        line.strip()
        for line in section.splitlines()
    )


# ----------------------------------------------------------------------------------------------------------------------
def _inline_code(text: str) -> str:
    """
    Escapes text and puts identifiers which look like code into code tags.

    Args:
        text: Plain text from a docstring.

    Returns:
        HTML.

    """
    escaped = html.escape(text)
    return re.sub(r"\b([a-z_]+\(\)|[a-z]+_[a-z_]+|None|True|False)\b", r"<code>\1</code>", escaped)


# ----------------------------------------------------------------------------------------------------------------------
def _signature_html(function: ast.FunctionDef, is_static: bool) -> str:
    """
    Renders the signature of a method as it is written in the source.

    Args:
        function: The function node.
        is_static: True for a staticmethod, which has no self.

    Returns:
        HTML for the .sig element.

    """
    arguments = function.args
    positional = arguments.posonlyargs + arguments.args
    defaults = [None] * (len(positional) - len(arguments.defaults)) + list(arguments.defaults)

    parts = []
    for index, (argument, default) in enumerate(zip(positional, defaults)):
        if index == 0 and not is_static and argument.arg in ("self", "cls"):
            continue
        parts.append(_argument_html(argument, default))

    if arguments.vararg:
        parts.append(f'<span class="p">*{arguments.vararg.arg}</span>')
    for argument, default in zip(arguments.kwonlyargs, arguments.kw_defaults):
        parts.append(_argument_html(argument, default))
    if arguments.kwarg:
        parts.append(f'<span class="p">**{arguments.kwarg.arg}</span>')

    result = f'<span class="n">{function.name}</span>({", ".join(parts)})'
    if function.returns is not None:
        result += f' → <span class="r">{html.escape(_short(ast.unparse(function.returns)))}</span>'
    return result


# ----------------------------------------------------------------------------------------------------------------------
def _argument_html(argument: ast.arg, default: ast.expr | None) -> str:
    """
    Renders one argument.

    Args:
        argument: The argument node.
        default: Its default value node, or None.

    Returns:
        HTML.

    """
    text = f'<span class="p">{argument.arg}</span>'
    if argument.annotation is not None:
        text += f': <span class="t">{html.escape(_short(ast.unparse(argument.annotation)))}</span>'
    if default is not None:
        text += f' = <span class="d">{html.escape(ast.unparse(default))}</span>'
    return text


# ----------------------------------------------------------------------------------------------------------------------
def _short(annotation: str) -> str:
    """
    Shortens long module paths in an annotation.

    Args:
        annotation: The annotation as written.

    Returns:
        The annotation without package prefixes.

    """
    for prefix in ("skinned_alive.", "collections.abc.", "typing.", "numpy.typing.", "np.", "_scene.", "item."):
        annotation = annotation.replace(prefix, "")
    return annotation.replace("'", "").replace('"', "")


# ----------------------------------------------------------------------------------------------------------------------
def signals_of(cls: type) -> list[tuple[str, str]]:
    """
    Finds the signals a class creates, as self.name = signalling.Signal() in
    __init__ or as class attributes.

    Args:
        cls: The class.

    Returns:
        A list of (name, kind) pairs, such as ("changed", "WeakSignal").

    """
    found = []
    for klass in reversed(cls.__mro__):
        if klass is object:
            continue
        try:
            node = class_node(klass)
        except (OSError, TypeError, StopIteration):
            continue
        for child in ast.walk(node):
            if not isinstance(child, ast.Assign) or not isinstance(child.value, ast.Call):
                continue
            function = child.value.func
            kind = function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", "")
            if kind not in SIGNAL_TYPES:
                continue
            for target in child.targets:
                name = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", None)
                if name and (name, kind) not in found:
                    found.append((name, kind))
    return found


# ----------------------------------------------------------------------------------------------------------------------
def functions_html(functions: list, module_label: str = "") -> str:
    """
    Renders module level functions as .member blocks, each with the function
    name as its id.

    Args:
        functions: The function objects.
        module_label: Shown before each name, such as "skinned_alive.".

    Returns:
        HTML.

    """
    blocks = []
    for function in functions:
        source = textwrap.dedent(inspect.getsource(function))
        node = next(
            n
            for n in ast.parse(source).body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        )
        decorators = [
            _decorator_name(decorator)
            for decorator in node.decorator_list
        ]
        undo_label = next(
            (
                label
                for name, label in decorators
                if name in UNDO_DECORATORS
            ),
            None,
        )
        docstring = ast.get_docstring(node)

        flags = ""
        if undo_label is not None:
            flags = f'<span class="badge undo">undo · {html.escape(undo_label)}</span>'
        description = _inline_code(_summary(docstring))
        returns = _returns(docstring)
        if returns:
            description += f' <span class="returns">Returns: {_inline_code(returns)}</span>'
        signature = _signature_html(node, is_static=True)
        if module_label:
            signature = f'<span class="t">{html.escape(module_label)}</span>{signature}'
        blocks.append(
            f'<div class="member" id="{node.name}"><span class="flags">{flags}</span>'
            f'<div class="sig">{signature}</div><div class="desc">{description}</div></div>',
        )
    return "\n".join(blocks)


# ----------------------------------------------------------------------------------------------------------------------
OPERATORS = {
    "__add__", "__sub__", "__mul__", "__rmul__", "__truediv__", "__matmul__", "__neg__", "__eq__",
    "__getitem__", "__iter__", "__len__", "__repr__",
}


# ----------------------------------------------------------------------------------------------------------------------
def members(cls: type, include_private: bool = False, include_operators: bool = False) -> list[dict]:
    """
    Lists the methods a class defines itself (not those it inherits), in
    source order, leaving out undoers and private methods.

    Args:
        cls: The class.
        include_private: Keep methods whose names start with one underscore.

    Returns:
        A list of dicts with name, signature, summary, returns, undo_label and
        kind.

    """
    node = class_node(cls)
    listed = []
    for child in node.body:
        if not isinstance(child, ast.FunctionDef):
            continue
        if child.name.startswith("__") and child.name != "__init__":
            if not (include_operators and child.name in OPERATORS):
                continue
        # -- An __init__ which only passes *args on tells the reader nothing
        if child.name == "__init__" and len(child.args.args) <= 1 and not child.args.kwonlyargs:
            continue
        if child.name.startswith("_") and not child.name.startswith("__") and not include_private:
            continue

        decorators = [
            _decorator_name(decorator)
            for decorator in child.decorator_list
        ]
        names = [
            name
            for name, _ in decorators
        ]
        if "undoer" in names or "setter" in names:
            continue

        undo_label = next(
            (
                label
                for name, label in decorators
                if name in UNDO_DECORATORS
            ),
            None,
        )

        is_static = "staticmethod" in names

        # -- The first matching decorator names the kind; plain methods have none
        if "classmethod" in names:
            kind = "classmethod"
        elif is_static:
            kind = "staticmethod"
        elif "property" in names:
            kind = "property"
        else:
            kind = ""

        docstring = ast.get_docstring(child)
        listed.append(
            dict(
                name=child.name,
                signature=_signature_html(child, is_static=is_static),
                summary=_summary(docstring),
                returns=_returns(docstring),
                undo_label=undo_label,
                kind=kind,
            ),
        )
    return listed


# ----------------------------------------------------------------------------------------------------------------------
def members_html(
        cls: type,
        anchor_prefix: str | None = None,
        include_private: bool = False,
        include_operators: bool = False,
) -> str:
    """
    Renders the methods of a class as .member blocks.

    Args:
        cls: The class.
        anchor_prefix: Prefix for each member's id, defaulting to the class name.
        include_private: Keep methods whose names start with one underscore.

    Returns:
        HTML.

    """
    anchor_prefix = anchor_prefix or cls.__name__
    blocks = []
    for member in members(cls, include_private=include_private, include_operators=include_operators):
        flags = []
        if member["undo_label"] is not None:
            undo_label = html.escape(member["undo_label"])
            flags.append(f'<span class="badge undo" title="One undo step">undo · {undo_label}</span>')
        if member["kind"]:
            flags.append(f'<span class="badge muted">{member["kind"]}</span>')

        description = _inline_code(member["summary"])
        if member["returns"]:
            description += f' <span class="returns">Returns: {_inline_code(member["returns"])}</span>'

        blocks.append(
            f'<div class="member" id="{anchor_prefix}.{member["name"]}">'
            f'<span class="flags">{"".join(flags)}</span>'
            f'<div class="sig">{member["signature"]}</div>'
            f'<div class="desc">{description}</div>'
            f"</div>",
        )

    signals = signals_of(cls)
    if signals:
        blocks.append('<div class="member-group">Signals</div>')
        for name, kind in signals:
            blocks.append(
                f'<div class="member" id="{anchor_prefix}.{name}">'
                f'<span class="flags"><span class="badge runtime">{kind}</span></span>'
                f'<div class="sig"><span class="n">{name}</span></div>'
                f"</div>",
            )
    return "\n".join(blocks)


# ----------------------------------------------------------------------------------------------------------------------
def source_path(cls: type) -> str:
    """
    Gives the file a class is defined in, relative to the repository.

    Args:
        cls: The class.

    Returns:
        A forward slash path, such as skinned_alive/core/scene.py.

    """
    return os.path.relpath(inspect.getsourcefile(cls), REPOSITORY_DIRECTORY).replace(os.sep, "/")


# ----------------------------------------------------------------------------------------------------------------------
def refresh(directory: str = DOCS_DIRECTORY) -> int:
    """
    Regenerates every marked member block in the html files of the docs.

    Args:
        directory: The docs folder.

    Returns:
        The number of blocks refreshed.

    """
    count = 0
    for root, _, filenames in os.walk(directory):
        for filename in filenames:
            if not filename.endswith(".html"):
                continue
            path = os.path.join(root, filename)
            with open(path, encoding="utf-8") as file:
                text = file.read()

            def replace(match: re.Match) -> str:
                """
                Swaps one reference marker for the html it resolves to.

                Args:
                    match: The marker's match, with target and options groups.

                Returns:
                    The html which replaces the marker.

                """
                nonlocal count
                resolved = resolve(match.group("target"))
                options = match.group("options")
                if isinstance(resolved, list):
                    label_match = re.search(r"label=(\S+)", options)
                    body = functions_html(resolved, module_label=label_match.group(1) if label_match else "")
                else:
                    prefix_match = re.search(r"prefix=(\S+)", options)
                    body = members_html(
                        resolved,
                        anchor_prefix=prefix_match.group(1) if prefix_match else None,
                        include_private="private" in options,
                        include_operators="operators" in options,
                    )
                count += 1
                return f'<!-- members:{match.group("target")}{options}-->\n{body}\n<!-- /members -->'

            updated = MARKER_PATTERN.sub(replace, text)
            if updated != text:
                with open(path, "w", encoding="utf-8", newline="\n") as file:
                    file.write(updated)
    return count


if __name__ == "__main__":
    import sys

    sys.path.insert(0, REPOSITORY_DIRECTORY)
    import skinned_alive  # noqa: F401  also puts the vendored undostack on the path

    print(f"Refreshed {refresh()} member listings.")

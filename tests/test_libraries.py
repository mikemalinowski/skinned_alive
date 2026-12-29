"""
Libraries, which plugins share code through: finding them, the one instance of
each, clashes, and disabling the plugins whose libraries are missing.
"""
import logging

import pytest

import skinned_alive
from skinned_alive import constants
from skinned_alive.extensions.drawables.base import DrawableFactory, drawable_factory
from skinned_alive.extensions.libraries.base import LibraryFactory, library_factory
from skinned_alive.extensions.panels.base import PanelFactory, panel_factory
from skinned_alive.extensions.parameters.base import parameter_factory
from skinned_alive.extensions.selectors.base import SelectionTypeFactory, selection_type_factory
from skinned_alive.extensions.tools.base import ToolFactory, tool_factory
from skinned_alive.extensions.traits.base import ItemTypeFactory, trait_factory
from skinned_alive.extensions.traits.plugins.skin.layer_factory import skin_layer_factory
from skinned_alive.extensions.traits.plugins.skin.skin import SkinTrait
from skinned_alive.extensions.translators.base import translator_factory

LIBRARY = """
import skinned_alive


class {name}(skinned_alive.Library):
    identifier = "{identifier}"
    priority = {priority}
    required_libraries = {required}

    def answer(self):
        return {answer!r}
"""

TOOL = """
import skinned_alive


class StudioTool(skinned_alive.Tool):
    identifier = "studio_tool"
    required_libraries = ["studio"]

    def answer(self):
        return skinned_alive.library("studio").answer()
"""

TRAIT = """
import skinned_alive


class StudioTrait(skinned_alive.ItemTrait):
    identifier = "studio_trait"
    required_libraries = ["studio"]
"""

SELECTION_TYPE = """
import skinned_alive


class StudioSelection(skinned_alive.SelectionType):
    identifier = "studio_selection"
    required_libraries = ["studio"]
"""


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def plugin_folders(tmp_path, monkeypatch):
    """
    Gives a function which writes plugin files, each into a folder of its own,
    and makes every factory start again with those folders on the plugin path.
    The factories used by the other tests are put back afterwards.

    """
    def install(**files):
        """
        Writes the files and forgets the shared factories.

        Args:
            **files: The source of each plugin file, by its name.

        """
        folders = []
        for name, source in files.items():
            folder = tmp_path / f"from_{name}"
            folder.mkdir()
            (folder / f"{name}.py").write_text(source, encoding="utf-8")
            folders.append(str(folder))

        monkeypatch.setenv(constants.PLUGIN_ENVVAR, ";".join(folders))
        for factory_type in (
            LibraryFactory,
            ToolFactory,
            ItemTypeFactory,
            DrawableFactory,
            SelectionTypeFactory,
            PanelFactory,
        ):
            monkeypatch.setattr(factory_type, "instance", None)

    return install


# ----------------------------------------------------------------------------------------------------------------------
def library_source(name="Studio", identifier="studio", priority=0, required=(), answer=1):
    """
    Gives the source of a file holding one library.

    Args:
        name: The class name.
        identifier: The library's identifier.
        priority: Its priority.
        required: The libraries it needs.
        answer: What its answer method returns.

    Returns:
        The source.

    """
    return LIBRARY.format(
        name=name,
        identifier=identifier,
        priority=priority,
        required=list(required),
        answer=answer,
    )


# ----------------------------------------------------------------------------------------------------------------------
def test_library_is_shared():
    """
    Asking twice gives the same instance.

    """
    first = skinned_alive.library("skinning")

    assert isinstance(first, skinned_alive.Library)
    assert skinned_alive.library("skinning") is first


# ----------------------------------------------------------------------------------------------------------------------
def test_unknown_library_says_what_to_do():
    """
    A library which does not exist is named in the error.

    """
    with pytest.raises(skinned_alive.LibraryNotFoundError, match="'nothing'.*required_libraries"):
        skinned_alive.library("nothing")


# ----------------------------------------------------------------------------------------------------------------------
def test_library_and_tool_from_different_folders(plugin_folders):
    """
    A tool in one outside folder uses a library in another.

    """
    plugin_folders(
        a_tool=TOOL,
        z_library=library_source(answer="shared"),
    )
    application = skinned_alive.App()

    assert application.tool("studio_tool").answer() == "shared"
    application.close()


# ----------------------------------------------------------------------------------------------------------------------
def test_missing_library_disables_the_tool(plugin_folders, caplog):
    """
    Without its library the tool is left out and the log says why, and the
    application starts with the rest of its tools.

    """
    plugin_folders(tool=TOOL)

    with caplog.at_level(logging.WARNING):
        application = skinned_alive.App()

    assert "studio_tool" not in tool_factory().identifiers()
    assert "smooth_selected" in tool_factory().identifiers()
    assert "StudioTool ('studio_tool') is disabled" in caplog.text
    assert "not found: studio" in caplog.text
    application.close()


# ----------------------------------------------------------------------------------------------------------------------
def test_disabled_trait_is_not_bound(plugin_folders):
    """
    The factory still gives a disabled trait when asked for it by name, so the
    scene refuses it.

    """
    plugin_folders(trait=TRAIT)
    scene = skinned_alive.Scene()

    with pytest.raises(Exception, match="studio_trait is disabled"):
        scene.add_item("studio_trait")

    assert scene.all_items() == []


# ----------------------------------------------------------------------------------------------------------------------
def test_disabled_selection_type_is_unknown(plugin_folders):
    """
    A disabled selection type is treated as one which does not exist.

    """
    plugin_folders(selection=SELECTION_TYPE)

    with pytest.raises(KeyError, match="studio_selection"):
        skinned_alive.Scene().selection().get("studio_selection")


# ----------------------------------------------------------------------------------------------------------------------
def test_without_skinning_only_its_plugins_are_lost(plugin_folders):
    """
    With the skinning library gone, the built in plugins which need it are
    disabled and the others are not.

    """
    plugin_folders()
    library_factory().set_disabled("skinning", True)

    tools = tool_factory().identifiers()
    drawables = drawable_factory().identifiers()

    assert "smooth_selected" not in tools
    assert "weight_editor" not in panel_factory().identifiers()
    assert not drawables & {"mesh.bone_colours", "mesh.bones_per_vertex"}
    assert tools
    assert "mesh" in drawables


# ----------------------------------------------------------------------------------------------------------------------
def test_library_needing_a_missing_library(plugin_folders):
    """
    Losing one library also loses those which need it, however far away.

    """
    plugin_folders(
        a=library_source(name="A", identifier="a", required=["b"]),
        b=library_source(name="B", identifier="b", required=["gone"]),
        c=library_source(name="C", identifier="c"),
    )

    assert library_factory().identifiers() == {
        "painting",
        "screen_space",
        "skinning",
        "surface_sampling",
        "thickness",
        "topology",
        "transforms",
        "weight_files",
        "weight_shading",
        "c",
    }
    with pytest.raises(skinned_alive.LibraryNotFoundError):
        skinned_alive.library("a")


# ----------------------------------------------------------------------------------------------------------------------
def test_libraries_may_need_each_other(plugin_folders):
    """
    Two libraries which use one another are both kept.

    """
    plugin_folders(
        a=library_source(name="A", identifier="a", required=["b"]),
        b=library_source(name="B", identifier="b", required=["a"]),
    )

    assert {"a", "b"} <= library_factory().identifiers()


# ----------------------------------------------------------------------------------------------------------------------
def test_highest_priority_library_wins(plugin_folders, caplog):
    """
    A replacement is used, and the log says so without a warning.

    """
    plugin_folders(
        a=library_source(name="Better", priority=5, answer="better"),
        b=library_source(name="Basic", priority=1, answer="basic"),
    )

    with caplog.at_level(logging.INFO):
        assert skinned_alive.library("studio").answer() == "better"

    messages = [
        record
        for record in caplog.records
        if "are called 'studio'" in record.getMessage()
    ]
    assert len(messages) == 1
    assert "Using Better" in messages[0].getMessage()
    assert messages[0].levelno == logging.INFO


# ----------------------------------------------------------------------------------------------------------------------
def test_same_priority_is_a_warning(plugin_folders, caplog):
    """
    Two libraries with the same identifier and priority are warned about.

    """
    plugin_folders(
        a=library_source(name="First"),
        b=library_source(name="Second"),
    )

    with caplog.at_level(logging.WARNING):
        library_factory()

    assert "another has the same priority" in caplog.text


# ----------------------------------------------------------------------------------------------------------------------
def test_built_in_plugins_are_imported():
    """
    Importing a built in plugin gives the class its factory uses, and not a
    second copy. That needs an __init__.py in every plugin folder.

    """
    assert trait_factory().request("skin") is SkinTrait

    loaded_by_path = [
        plugin
        for factory in (
            drawable_factory(),
            library_factory(),
            parameter_factory(),
            selection_type_factory(),
            skin_layer_factory(),
            tool_factory(),
            trait_factory(),
            translator_factory(),
        )
        for plugin in factory.plugins()
        if not plugin.__module__.startswith("skinned_alive.")
    ]
    assert loaded_by_path == []

"""
Saving and loading the native .sa format, along with the guid format and the
undo of adding an item, which loading relies on to roll back.
"""
import json

import pytest

import skinned_alive
from skinned_alive.core import guids
from skinned_alive.extensions.translators.base import translator_factory


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def stack():
    """
    Gives the undo stack, with an empty history.

    """
    stack = skinned_alive.undo_stack()
    stack.clear()
    yield stack
    stack.clear()


# ----------------------------------------------------------------------------------------------------------------------
def bone(scene, name, position=(0, 0, 0)):
    """
    Adds a named bone to the scene at the given position, without recording it.

    Args:
        scene: The scene to add the bone to.
        name: The name of the bone.
        position: The position of the bone.

    Returns:
        The bone.

    """
    with skinned_alive.undo_suspended():
        item = scene.add_item("bone")
        item.set_name(name)
        item.set_position(list(position))
    return item


# ----------------------------------------------------------------------------------------------------------------------
def write(path, items):
    """
    Writes a .sa file by hand.

    Args:
        path: The file to write.
        items: The item definitions to write.

    Returns:
        The path as a string.

    """
    path.write_text(
        json.dumps(
            {
                "items": items,
            },
        ),
        encoding="utf-8",
    )
    return str(path)


# ----------------------------------------------------------------------------------------------------------------------
def names(items):
    """
    Gets the names of the given items.

    Args:
        items: The items to read the names of.

    Returns:
        The name of each item, in the same order.

    """
    return [
        item.name()
        for item in items
    ]


# -- Choosing a translator
# ----------------------------------------------------------------------------------------------------------------------
def test_native_translator_is_found_for_reading_and_writing():
    """
    Checks that the native translator is resolved for reading and writing
    .sa files.

    """
    assert translator_factory().resolve_translator("scene.sa", "read").identifier == "native"
    assert translator_factory().resolve_translator("scene.sa", "write").identifier == "native"


# ----------------------------------------------------------------------------------------------------------------------
def test_extension_is_matched_without_case():
    """
    Checks that the file extension is matched whatever its case.

    """
    assert translator_factory().resolve_translator("SCENE.SA", "read").identifier == "native"


# ----------------------------------------------------------------------------------------------------------------------
def test_each_resolve_gives_a_new_translator():
    """
    Checks that each resolve gives a new translator rather than a shared one.

    """
    first = translator_factory().resolve_translator("scene.sa", "read")
    second = translator_factory().resolve_translator("scene.sa", "read")
    assert first is not second


# ----------------------------------------------------------------------------------------------------------------------
def test_unknown_extension_finds_nothing(tmp_path, app):
    """
    Checks that no translator is found for an unknown extension, and that
    opening or saving such a file fails.

    Args:
        tmp_path: A temporary folder for the files.
        app: A new App.

    """
    assert translator_factory().resolve_translator("scene.nothing", "read") is None
    assert app.open(str(tmp_path / "scene.nothing")) is False
    assert app.save(str(tmp_path / "scene.nothing")) is False


# -- Guids
# ----------------------------------------------------------------------------------------------------------------------
def test_new_items_get_prefixed_guids():
    """
    Checks that new items get a guid with the SA_GUID prefix.

    """
    item = skinned_alive.Scene().add_item("bone")
    assert item.guid().startswith("SA_GUID[")
    assert guids.is_guid(item.guid())


# ----------------------------------------------------------------------------------------------------------------------
def test_a_plain_uuid_is_not_a_guid():
    """
    Checks that adding an item with a plain uuid as its guid raises a
    ValueError.

    """
    with pytest.raises(ValueError):
        skinned_alive.Scene().add_item(
            "bone",
            guid="8143d54c-9daa-4fdb-9963-50272435c094",
        )


# ----------------------------------------------------------------------------------------------------------------------
def test_set_guid_refuses_a_bad_guid():
    """
    Checks that set_guid raises a ValueError for a value which is not a guid.

    """
    item = skinned_alive.Scene().add_item("bone")
    with pytest.raises(ValueError):
        item.set_guid("not a guid")


# -- Undo of adding an item
# ----------------------------------------------------------------------------------------------------------------------
def test_adding_an_item_can_be_undone_and_redone(stack):
    """
    Checks that undoing adding an item takes it out of the scene, and that
    redo brings back the same item.

    Args:
        stack: The undo stack, with an empty history.

    """
    scene = skinned_alive.Scene()
    item = scene.add_item("bone")
    guid = item.guid()

    stack.undo()
    assert scene.find_item(guid) is None

    # -- Redo brings back the same item, not a new one
    stack.redo()
    assert scene.find_item(guid) is item


# ----------------------------------------------------------------------------------------------------------------------
def test_an_item_added_in_a_failed_chunk_is_removed(stack):
    """
    Checks that an item added in an undo chunk which raises is taken out of
    the scene and leaves nothing to undo.

    Args:
        stack: The undo stack, with an empty history.

    """
    scene = skinned_alive.Scene()

    with pytest.raises(RuntimeError):
        with skinned_alive.undo_chunk("Fails"):
            scene.add_item("bone")
            raise RuntimeError()

    assert scene.all_items() == []
    assert not stack.can_undo


# -- Saving and loading
# ----------------------------------------------------------------------------------------------------------------------
def test_round_trip(tmp_path, app, stack):
    """
    Checks that saving and opening a file gives a new scene with the same
    names, hierarchy and positions, and a new history.

    Args:
        tmp_path: A temporary folder for the files.
        app: A new App.
        stack: The undo stack, with an empty history.

    """
    scene = app.scene()
    root = bone(scene, "root")
    child = bone(scene, "child", position=(1, 2, 3))
    with skinned_alive.undo_suspended():
        root.add_child(child)

    path = str(tmp_path / "scene.sa")
    assert app.save(path)

    assert app.open(path)
    loaded = app.scene()
    assert loaded is not scene

    loaded_root = loaded.find_item(root.guid())
    loaded_child = loaded.find_item(child.guid())

    assert loaded_root.name() == "root"
    assert loaded_root.children() == [loaded_child]
    assert loaded_child.parent() is loaded_root
    assert list(loaded_child.get_position(layer_name="base")) == [1, 2, 3]

    # -- Opening a file starts a new history
    assert not stack.can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_children_keep_their_order_when_saved_before_their_parent(tmp_path, app, stack):
    """
    Checks that children made before their parent, in the opposite order to
    their parenting, load in the order they were parented in.

    Args:
        tmp_path: A temporary folder for the files.
        app: A new App.
        stack: The undo stack, with an empty history.

    """
    scene = app.scene()

    # -- The children are made first, and in the opposite order to the one
    # -- they are parented in
    second = bone(scene, "second")
    first = bone(scene, "first")
    root = bone(scene, "root")
    with skinned_alive.undo_suspended():
        root.add_child(first)
        root.add_child(second)

    path = str(tmp_path / "scene.sa")
    app.save(path)

    assert app.open(path)
    assert names(app.scene().find_item(root.guid()).children()) == ["first", "second"]


# ----------------------------------------------------------------------------------------------------------------------
def test_a_trait_with_no_data_keeps_its_defaults(tmp_path, app, stack):
    """
    Checks that an item whose file only lists one trait still loads with
    the traits that trait requires.

    Args:
        tmp_path: A temporary folder for the files.
        app: A new App.
        stack: The undo stack, with an empty history.

    """
    guid = guids.make_guid()

    # -- Only the bone is in the file, so the traits it requires have no data
    path = write(
        tmp_path / "scene.sa",
        [
            {
                "guid": guid,
                "traits": {
                    "bone": {},
                },
            },
        ],
    )

    assert app.open(path)
    assert app.scene().find_item(guid).has_traits(["bone", "transform", "default"])


# ----------------------------------------------------------------------------------------------------------------------
def test_merging_a_file_is_one_undo_step(tmp_path, app, stack):
    """
    Checks that merging a file adds its items to the current scene as one
    undo step, which undoes and redoes.

    Args:
        tmp_path: A temporary folder for the files.
        app: A new App.
        stack: The undo stack, with an empty history.

    """
    bone(app.scene(), "a")
    bone(app.scene(), "b")
    path = str(tmp_path / "scene.sa")
    app.save(path)

    app.new()
    scene = app.scene()
    existing = bone(scene, "existing")

    assert app.open(path, merge=True)
    assert app.scene() is scene
    assert len(scene.items_with_traits("bone")) == 3
    assert stack.undo_labels == ["Merge File"]

    stack.undo()
    assert scene.items_with_traits("bone") == [existing]

    stack.redo()
    assert len(scene.items_with_traits("bone")) == 3


# -- Failures
# ----------------------------------------------------------------------------------------------------------------------
def test_a_missing_file_loads_nothing(tmp_path, app, stack):
    """
    Checks that opening a file which does not exist fails, keeps the scene
    and records nothing.

    Args:
        tmp_path: A temporary folder for the files.
        app: A new App.
        stack: The undo stack, with an empty history.

    """
    scene = app.scene()
    assert not app.open(str(tmp_path / "missing.sa"))
    assert app.scene() is scene
    assert not stack.can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_a_file_which_is_not_json_loads_nothing(tmp_path, app, stack):
    """
    Checks that merging a file which is not json fails, adds nothing and
    records nothing.

    Args:
        tmp_path: A temporary folder for the files.
        app: A new App.
        stack: The undo stack, with an empty history.

    """
    path = tmp_path / "broken.sa"
    path.write_text("this is not json", encoding="utf-8")

    assert not app.open(str(path), merge=True)
    assert app.scene().all_items() == []
    assert not stack.can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_loading_the_same_file_twice_is_refused(tmp_path, app, stack, capsys):
    """
    Checks that merging a file whose guids are already in the scene is
    refused with a message pointing to remap_guids.

    Args:
        tmp_path: A temporary folder for the files.
        app: A new App.
        stack: The undo stack, with an empty history.
        capsys: Captures what is printed.

    """
    scene = app.scene()
    bone(scene, "a")
    path = str(tmp_path / "scene.sa")
    app.save(path)

    assert not app.open(path, merge=True)
    assert len(scene.all_items()) == 1
    assert not stack.can_undo
    assert "remap_guids" in capsys.readouterr().out


# ----------------------------------------------------------------------------------------------------------------------
def test_remapped_guids_make_new_items(tmp_path, app, stack):
    """
    Checks that merging with remap_guids makes new items with new guids,
    keeping their hierarchy and leaving the originals alone.

    Args:
        tmp_path: A temporary folder for the files.
        app: A new App.
        stack: The undo stack, with an empty history.

    """
    scene = app.scene()
    root = bone(scene, "root")
    child = bone(scene, "child")
    with skinned_alive.undo_suspended():
        root.add_child(child)

    path = str(tmp_path / "scene.sa")
    app.save(path)

    assert app.open(path, merge=True, remap_guids=True)
    assert len(scene.all_items()) == 4

    # -- The new root has the new child, and the originals are untouched
    new_root, new_child = scene.all_items()[2:]
    assert new_root.guid() not in (root.guid(), child.guid())
    assert new_root.children() == [new_child]
    assert root.children() == [child]


# ----------------------------------------------------------------------------------------------------------------------
def test_a_missing_trait_is_refused(tmp_path, app, stack, capsys):
    """
    Checks that a file using a trait which does not exist is refused and
    names the trait.

    Args:
        tmp_path: A temporary folder for the files.
        app: A new App.
        stack: The undo stack, with an empty history.
        capsys: Captures what is printed.

    """
    path = write(
        tmp_path / "scene.sa",
        [
            {
                "guid": guids.make_guid(),
                "traits": {
                    "not_a_trait": {},
                },
            },
        ],
    )

    assert not app.open(path, merge=True)
    assert app.scene().all_items() == []
    assert "not_a_trait" in capsys.readouterr().out


# ----------------------------------------------------------------------------------------------------------------------
def test_a_trait_which_raises_rolls_the_load_back(tmp_path, app, stack):
    """
    Checks that when a trait raises part way through a merge, everything
    the merge did is rolled back, including parenting to existing items.

    Args:
        tmp_path: A temporary folder for the files.
        app: A new App.
        stack: The undo stack, with an empty history.

    """
    scene = app.scene()
    existing = bone(scene, "existing")

    # -- The first item parents itself under the existing item, then the skin
    # -- cannot find its bone and raises
    path = write(
        tmp_path / "scene.sa",
        [
            {
                "guid": guids.make_guid(),
                "traits": {
                    "bone": {},
                    "hierarchical": {
                        "children": [],
                        "parent": existing.guid(),
                    },
                },
            },
            {
                "guid": guids.make_guid(),
                "traits": {
                    "skin": {
                        "bones": [guids.make_guid()],
                        "bind_matrices": [],
                        "layers": [],
                        "active_layer": None,
                    },
                },
            },
        ],
    )

    assert not app.open(path, merge=True)
    assert scene.all_items() == [existing]
    assert existing.children() == []
    assert not stack.can_undo


# -- References to items which are not in the file
# ----------------------------------------------------------------------------------------------------------------------
def test_a_saved_child_links_back_to_a_parent_in_the_scene(tmp_path, app, stack, capsys):
    """
    Checks that a root saved without its child warns when opened, and that
    merging the child afterwards parents it back under the root.

    Args:
        tmp_path: A temporary folder for the files.
        app: A new App.
        stack: The undo stack, with an empty history.
        capsys: Captures what is printed.

    """
    scene = app.scene()
    root = bone(scene, "root")
    child = bone(scene, "child")
    with skinned_alive.undo_suspended():
        root.add_child(child)

    root_path = str(tmp_path / "root.sa")
    child_path = str(tmp_path / "child.sa")
    app.save(root_path, save_only=[root])
    app.save(child_path, save_only=[child])

    # -- The root alone is missing its child, which is a warning
    assert app.open(root_path)
    assert "could not be found" in capsys.readouterr().out
    loaded = app.scene()
    loaded_root = loaded.find_item(root.guid())
    assert loaded_root.children() == []

    # -- Merging the child then puts it back under the root
    assert app.open(child_path, merge=True)
    loaded_child = loaded.find_item(child.guid())
    assert loaded_root.children() == [loaded_child]
    assert loaded_child.parent() is loaded_root


# ----------------------------------------------------------------------------------------------------------------------
def test_transform_stack_layers_keep_their_order(app, tmp_path):
    """
    The order is saved, also when it is not alphabetical.

    """
    scene = app.scene()
    stack = scene.add_item("transform_stack")
    scene.add_item("bone")
    for name in ("pose", "fix", "arm"):
        stack.add_layer(name)
    stack.set_layer_alpha("fix", 0.25)

    path = str(tmp_path / "layers.sa")
    assert app.save(path)
    assert app.open(path)
    loaded = app.scene().items_with_traits("transform_stack")[0]
    assert loaded.layers() == ["pose", "fix", "arm"]
    assert loaded.get_layer_alpha("fix") == 0.25
    bone = app.scene().items_with_traits("transform")[0]
    assert bone.layers() == ["base", "pose", "fix", "arm"]


# ----------------------------------------------------------------------------------------------------------------------
def test_saving_no_items_saves_nothing(app, tmp_path):
    """
    An empty list is not the same as not giving one.

    """
    app.scene().add_item("bone")
    path = str(tmp_path / "none.sa")
    assert app.save(path, save_only=[])
    assert app.open(path)
    assert app.scene().items_with_traits("transform") == []


# -- Materials
# ----------------------------------------------------------------------------------------------------------------------
def test_a_material_keeps_its_texture_items(app, tmp_path):
    """
    Opening does not leave more texture items than were saved, however many times
    it is done, and a merge with new guids uses the new ones.

    """
    material = app.scene().add_item("material")
    material.set_name("skin")
    material.set_diffuse_texture("skin.png")
    texture_guid = material.diffuse_texture().guid()
    path = str(tmp_path / "material.sa")

    for _ in range(3):
        assert app.save(path)
        assert app.open(path)
        assert len(app.scene().items_with_traits("texture")) == 3
        material = app.scene().items_with_traits("material")[0]
        assert material.diffuse_texture().guid() == texture_guid
        assert material.diffuse_texture().filepath() == "skin.png"

    assert app.open(path, merge=True, remap_guids=True)
    assert len(app.scene().items_with_traits("texture")) == 6
    merged = app.scene().items_with_traits("material")[1]
    assert merged.diffuse_texture() is not material.diffuse_texture()
    assert merged.diffuse_texture().filepath() == "skin.png"


# ----------------------------------------------------------------------------------------------------------------------
def test_a_material_without_its_texture_items(app, tmp_path):
    """
    A material saved on its own, or in a file from before the items were noted,
    still gets its paths.

    """
    material = app.scene().add_item("material")
    material.set_normal_texture("n.png")
    path = tmp_path / "material.sa"
    assert app.save(str(path), save_only=[material])

    assert app.open(str(path))
    assert app.scene().items_with_traits("material")[0].normal_texture().filepath() == "n.png"

    data = json.loads(path.read_text(encoding="utf-8"))
    del data["items"][0]["traits"]["material"]["texture_items"]
    write(path, data["items"])
    assert app.open(str(path))
    assert app.scene().items_with_traits("material")[0].normal_texture().filepath() == "n.png"

"""
Tests the App's ownership of files and the undo history: new, open, merge,
save and the unsaved-changes state.
"""
import gc
import weakref

import numpy as np

import skinned_alive
from skinned_alive import preferences
from skinned_alive.testing import add_to_stack


# ----------------------------------------------------------------------------------------------------------------------
def named_bone(scene, name):
    """
    Adds a named bone to the scene, without recording it.

    Args:
        scene: The scene to add the bone to.
        name: The name of the bone.

    Returns:
        The bone.

    """
    with skinned_alive.undo_suspended():
        item = scene.add_item("bone")
        item.set_name(name)
    return item


# ----------------------------------------------------------------------------------------------------------------------
def saved_file(app, tmp_path, names=("a", "b")):
    """
    Saves a scene of named bones, leaving the app's scene as it was.

    Args:
        app: The app to save through.
        tmp_path: The folder to save into.
        names: The names of the bones to save.

    Returns:
        The path of the file.

    """
    scene = app.scene()
    for name in names:
        named_bone(scene=scene, name=name)

    path = str(tmp_path / "scene.sa")
    assert app.save(path)
    return path


# -- New
# ----------------------------------------------------------------------------------------------------------------------
def test_creating_the_app_empties_the_history():
    """
    Checks creating an App empties the undo history and starts clean.

    """
    skinned_alive.Scene().add_item("bone")
    assert skinned_alive.undo_stack().can_undo

    app = skinned_alive.App()
    assert not skinned_alive.undo_stack().can_undo
    assert not app.is_dirty()


# ----------------------------------------------------------------------------------------------------------------------
def test_new_starts_a_new_history(app):
    """
    Checks new gives a new scene and empty history, and that the history no
    longer holds on to the old scene's items.

    Args:
        app: The App fixture.

    """
    item = app.scene().add_item("bone")
    old_scene = app.scene()
    assert skinned_alive.undo_stack().can_undo

    app.new()
    assert app.scene() is not old_scene
    assert not skinned_alive.undo_stack().can_undo
    assert not app.is_dirty()

    # -- The history no longer holds the old item
    reference = weakref.ref(item)
    del item, old_scene
    gc.collect()
    assert reference() is None


# -- Open
# ----------------------------------------------------------------------------------------------------------------------
def test_open_starts_a_new_history(app, tmp_path):
    """
    Checks opening a file replaces the scene with its contents and starts a
    clean, empty history.

    Args:
        app: The App fixture.
        tmp_path: A temporary folder.

    """
    path = saved_file(app=app, tmp_path=tmp_path)
    app.scene().add_item("bone")

    assert app.open(path)
    assert not skinned_alive.undo_stack().can_undo
    assert not app.is_dirty()

    # -- The transform stack is the third
    assert len(app.scene().all_items()) == 3


# ----------------------------------------------------------------------------------------------------------------------
def test_a_failed_open_changes_nothing(app, tmp_path):
    """
    Checks a failed open keeps the scene, its history and its unsaved state.

    Args:
        app: The App fixture.
        tmp_path: A temporary folder.

    """
    scene = app.scene()
    scene.add_item("bone")

    assert not app.open(str(tmp_path / "missing.sa"))
    assert app.scene() is scene
    assert skinned_alive.undo_stack().undo_labels == ["Add item"]
    assert app.is_dirty()


# ----------------------------------------------------------------------------------------------------------------------
def test_scene_changed_listeners_see_the_new_scene(app):
    """
    Checks scene_changed listeners are given the new scene, and the app
    already gives it back as its scene.

    Args:
        app: The App fixture.

    """
    seen = []
    app.scene_changed.connect(lambda scene: seen.append((scene, app.scene())))

    app.new()
    assert seen == [(app.scene(), app.scene())]


# -- Merge
# ----------------------------------------------------------------------------------------------------------------------
def test_merge_is_one_undo_step_and_keeps_the_history(app, tmp_path):
    """
    Checks merging a file adds its items to the scene as one undo step on top
    of the existing history.

    Args:
        app: The App fixture.
        tmp_path: A temporary folder.

    """
    path = saved_file(app=app, tmp_path=tmp_path)
    app.new()

    scene = app.scene()
    scene.add_item("bone")

    assert app.open(path, merge=True)
    assert app.scene() is scene
    assert len(scene.all_items()) == 4
    assert skinned_alive.undo_stack().undo_labels == ["Merge File", "Add item"]
    assert app.is_dirty()

    skinned_alive.undo()
    assert len(scene.all_items()) == 2


# ----------------------------------------------------------------------------------------------------------------------
def layers_of(app):
    """
    Gives the transform layers of the scene.

    Args:
        app: The App fixture.

    Returns:
        The name of each layer, lowest first, then the active one.

    """
    stack, = app.scene().items_with_traits("transform_stack")
    return stack.layers(), stack.active_layer()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_scene_starts_with_an_offset_layer(tmp_path):
    """
    Checks a new scene has an empty Offset layer which is active, that this is not an
    unsaved change, and that moving a bone leaves its bind transform alone.

    Args:
        tmp_path: A temporary folder.

    """
    app = skinned_alive.App()
    for start in (lambda: None, app.new):
        start()
        assert layers_of(app) == (["Offset"], "Offset")
        assert not app.is_dirty() and not skinned_alive.undo_stack().can_undo

    bone = app.scene().add_item("bone")
    bone.set_position([1, 2, 3])
    transform = bone.trait("transform")
    assert list(transform.get_position("base")) == [0, 0, 0]
    assert list(transform.world_matrix().translation) == [1, 2, 3]

    # -- It can be renamed or removed, and a file opens as it was saved
    stack, = app.scene().items_with_traits("transform_stack")
    stack.rename_layer("Offset", "pose")
    path = str(tmp_path / "scene.sa")
    assert app.save(path) and app.open(path)
    assert layers_of(app) == (["pose"], "pose")
    app.scene().items_with_traits("transform_stack")[0].remove_layer("pose")
    assert app.save(path) and app.open(path)
    assert layers_of(app) == ([], None)


# ----------------------------------------------------------------------------------------------------------------------
def test_an_old_file_is_given_an_offset_layer(app, tmp_path):
    """
    Checks a file from before there was one shows as it did, also when a transform has
    a layer of its own with that name.

    Args:
        app: The App fixture.
        tmp_path: A temporary folder.

    """
    bone = app.scene().add_item("bone")
    bone.add_layer("Offset")
    bone.set_position([2, 0, 0], layer_name="Offset")
    bone.set_layer_alpha("Offset", 0.5)
    path = str(tmp_path / "old.sa")
    assert app.save(path) and app.open(path)

    assert layers_of(app) == (["Offset 2"], "Offset 2")
    assert not app.is_dirty()
    loaded, = app.scene().items_with_traits("bone")
    assert list(loaded.world_matrix().translation) == [1, 0, 0]


# ----------------------------------------------------------------------------------------------------------------------
def test_opening_vertices_over_the_influence_limit(app, tmp_path):
    """
    There is one message which names the meshes, and the weights stay as they were
    saved. A merge only counts what it added.

    """
    weights = np.array([[0.5, 0.3, 0.2], [0.5, 0.5, 0.0], [0.2, 0.2, 0.6]], dtype=np.float32)
    for name in ("body", "head"):
        mesh, skin = app.scene().add_item("mesh"), app.scene().add_item("skin")
        mesh.set_name(name)
        mesh.set_faces([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
        add_to_stack(mesh=mesh, deformer=skin)
        for _ in range(3):
            skin.trait("skin").add_bone(app.scene().add_item("bone"))
        skin.trait("skin").set_weights_array(weights)
    path = str(tmp_path / "heavy.sa")
    assert app.save(path)

    messages = []
    app.translator_messages.connect(messages.extend)
    assert app.open(path)
    assert messages == []

    preferences.set_preference("skin.influences.max", 2)
    expected = "4 vertices have more than 2 bones, on body, head. The weights were not changed."
    assert app.open(path)
    assert messages == [expected]
    for skin in app.scene().items_with_traits("skin"):
        assert np.array_equal(skin.weights_array(), weights)
    assert not app.is_dirty()

    messages.clear()
    assert app.open(path, merge=True, remap_guids=True)
    assert [message for message in messages if "more than" in message] == [expected]

    messages.clear()
    bones = str(tmp_path / "bones.sa")
    assert app.save(bones, save_only=[app.scene().items_with_traits("bone")[0]])
    assert app.open(bones, merge=True, remap_guids=True)
    assert not any("more than" in message for message in messages)


# ----------------------------------------------------------------------------------------------------------------------
def test_merging_joins_the_layers(tmp_path):
    """
    Checks the layers of a merged file go into the stack of the scene by name, with what
    is on them, and that it is still one undo step.

    Args:
        tmp_path: A temporary folder.

    """
    app = skinned_alive.App()
    messages = []
    app.translator_messages.connect(messages.extend)
    bone = app.scene().add_item("bone")
    stack, = app.scene().items_with_traits("transform_stack")
    stack.add_layer("pose")
    stack.set_layer_alpha("pose", 0.5)
    stack.set_layer_alpha("Offset", 0.25)
    stack.set_active_layer("pose")
    bone.set_position([4, 0, 0], layer_name="Offset")
    bone.set_position([0, 4, 0], layer_name="pose")
    path = str(tmp_path / "posed.sa")
    assert app.save(path)

    app.new()
    existing = app.scene().add_item("bone")
    existing.set_position([0, 0, 1])
    skinned_alive.undo_stack().clear()
    assert app.open(path, merge=True)

    # -- Offset stays as it is in the scene, and says so
    assert layers_of(app) == (["Offset", "pose"], "Offset")
    assert any("Offset is at 0.25 in the file" in message for message in messages)
    merged = app.scene().find_item(bone.guid())
    for item, expected in ((merged, [4, 2, 0]), (existing, [0, 0, 1])):
        assert item.layers() == ["base", "Offset", "pose"] and item.active_layer() == "Offset"
        assert list(item.world_matrix().translation) == expected

    skinned_alive.undo()
    assert layers_of(app) == (["Offset"], "Offset") and existing.layers() == ["base", "Offset"]
    skinned_alive.redo()
    assert layers_of(app) == (["Offset", "pose"], "Offset")
    assert list(merged.world_matrix().translation) == [4, 2, 0]

    # -- The same file again, as other items
    assert app.open(path, merge=True, remap_guids=True)
    assert layers_of(app) == (["Offset", "pose"], "Offset")
    assert len(app.scene().items_with_traits("bone")) == 3


# ----------------------------------------------------------------------------------------------------------------------
def test_a_failed_merge_records_nothing(app, tmp_path):
    """
    Checks a merge refused for clashing guids changes nothing and records no
    undo step.

    Args:
        app: The App fixture.
        tmp_path: A temporary folder.

    """
    path = saved_file(app=app, tmp_path=tmp_path)

    # -- The same guids are already in the scene, so the merge is refused
    assert not app.open(path, merge=True)
    assert len(app.scene().all_items()) == 2
    assert not skinned_alive.undo_stack().can_undo


# -- Save
# ----------------------------------------------------------------------------------------------------------------------
def test_save_marks_the_history_clean(app, tmp_path):
    """
    Checks saving marks the scene as saved, and that undo and redo move away
    from and back to the saved state.

    Args:
        app: The App fixture.
        tmp_path: A temporary folder.

    """
    app.scene().add_item("bone")
    assert app.is_dirty()

    assert app.save(str(tmp_path / "scene.sa"))
    assert not app.is_dirty()

    skinned_alive.undo()
    assert app.is_dirty()

    skinned_alive.redo()
    assert not app.is_dirty()


# ----------------------------------------------------------------------------------------------------------------------
def test_a_partial_save_leaves_the_scene_unsaved(app, tmp_path):
    """
    Checks saving only some items leaves the scene marked as unsaved.

    Args:
        app: The App fixture.
        tmp_path: A temporary folder.

    """
    item = app.scene().add_item("bone")

    assert app.save(str(tmp_path / "scene.sa"), save_only=[item])
    assert app.is_dirty()


# ----------------------------------------------------------------------------------------------------------------------
def test_the_scene_has_its_own_file(app, tmp_path):
    """
    Checks which actions give the scene a file, leave it alone and clear it.

    Args:
        app: The App fixture.
        tmp_path: A temporary folder.

    """
    first, second = str(tmp_path / "first.sa"), str(tmp_path / "second.sa")
    item = app.scene().add_item("bone")
    assert app.filepath() is None

    assert app.save(first, save_only=[item])
    assert app.filepath() is None
    assert app.save(first)
    assert app.filepath() == first
    assert app.save(second)

    # -- Importing or failing to open a file leaves it alone
    assert app.open(first, merge=True, remap_guids=True)
    assert not app.open(str(tmp_path / "missing.sa"))
    assert app.filepath() == second

    assert app.open(first)
    assert app.filepath() == first
    app.new()
    assert app.filepath() is None


# ----------------------------------------------------------------------------------------------------------------------
def test_messages_are_emitted(app, tmp_path):
    """
    Checks what a translator says, or there being none, is emitted.

    Args:
        app: The App fixture.
        tmp_path: A temporary folder.

    """
    messages = []
    app.translator_messages.connect(messages.append)
    assert not app.open(str(tmp_path / "missing.sa"))
    assert not app.save(str(tmp_path / "a.nothing"))
    assert app.save(str(tmp_path / "a.sa"))
    assert len(messages) == 2
    assert "missing.sa" in messages[0][0]
    assert "a.nothing" in messages[1][0]


# ----------------------------------------------------------------------------------------------------------------------
def test_files_only_go_through_the_app():
    """
    Checks skinned_alive has no load or save of its own, so files only go
    through the App.

    """
    assert not hasattr(skinned_alive, "load")
    assert not hasattr(skinned_alive, "save")


# -- Shortcuts
# ----------------------------------------------------------------------------------------------------------------------
def test_undo_and_redo_are_shortcuts(app):
    """
    Checks ctrl+z undoes, and ctrl+shift+z and ctrl+y redo.

    Args:
        app: The App fixture.

    """
    scene = app.scene()
    scene.add_item("bone")

    assert app.handle_key("ctrl+z")
    assert scene.all_items() == []

    assert app.handle_key("ctrl+shift+z")
    assert len(scene.all_items()) == 1

    app.handle_key("ctrl+z")
    assert app.handle_key("ctrl+y")
    assert len(scene.all_items()) == 1

"""
Undo and redo of every trait method which changes something. Each test uses
check_undo, which compares every attribute of every item involved before and after
undoing and redoing.

Every test gets a scene of its own, which create() adds items to. Tests which
need a hierarchy put it below a root item, and compare from that root.
"""
import itertools

import pytest

import skinned_alive
from skinned_alive.testing import add_to_stack, check_undo

# -- Names are unique across every item, so each test gets new ones
_names = itertools.count()


# ----------------------------------------------------------------------------------------------------------------------
def unique(name):
    """
    Makes a name no other item has by adding a running number to it.

    Args:
        name: The name to start from.

    Returns:
        The name followed by an underscore and the next number.

    """
    return f"{name}_{next(_names)}"


# -- The scene the current test adds its items to
_scene = None


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def scene():
    """
    Gives every test a new, empty scene.

    """
    global _scene
    _scene = skinned_alive.Scene()
    yield _scene
    _scene = None


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def stack():
    """
    Gives a test the undo stack, cleared so it starts with no steps.

    Returns:
        The undo stack.

    """
    stack = skinned_alive.undo_stack()
    stack.clear()
    return stack


# ----------------------------------------------------------------------------------------------------------------------
def create(trait, name=None):
    """
    Adds an item to the scene of the current test, giving it a unique name if
    it is named. Neither is recorded, as the tests are about what is done to
    items once they exist.

    Args:
        trait: The trait to make the item with.
        name: The name to make unique, or None to use the trait's name.

    Returns:
        The new item.

    """
    with skinned_alive.undo_suspended():
        item = _scene.add_item(trait)
        item.set_name(unique(name or trait))
    return item


# ----------------------------------------------------------------------------------------------------------------------
def layered_scene():
    """
    Two bones, one below the other, below a root, and a transform stack with two
    layers, also below the root so that comparing from the root covers it.
    Building it is not recorded.

    Returns:
        A tuple of the root, the upper bone, the lower bone and the transform
        stack.

    """
    with skinned_alive.undo_suspended():
        root = create("hierarchical")
        upper, lower = create("bone"), create("bone")
        root.add_child(upper)
        upper.add_child(lower)

        layers = create("transform_stack")
        root.add_child(layers)
        layers.add_layer("pose")
        layers.add_layer("polish")

        upper.set_position([1, 2, 3])
        upper.set_position([0, 1, 0], "pose")
        lower.set_euler_rotation([0, 0, 30], "pose")
    skinned_alive.undo_stack().clear()
    return root, upper, lower, layers


# ----------------------------------------------------------------------------------------------------------------------
# -- Naming, textures and materials
# ----------------------------------------------------------------------------------------------------------------------
def test_rename(stack):
    """
    Checks that renaming a bone is one step which undoes and redoes.

    Args:
        stack: The cleared undo stack.

    """
    bone = create("bone")
    assert check_undo(lambda: bone.set_name(unique("arm")), bone) == 1


# ----------------------------------------------------------------------------------------------------------------------
def test_rename_to_a_taken_name_adds_no_step(stack):
    """
    Checks that renaming to a name another item has is refused and records
    nothing.

    Args:
        stack: The cleared undo stack.

    """
    bone, other = create("bone"), create("bone")
    assert bone.set_name(other.name()) is False
    assert not stack.can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_texture_path(stack):
    """
    Checks that setting a texture's file path undoes and redoes.

    Args:
        stack: The cleared undo stack.

    """
    texture = create("texture")
    check_undo(lambda: texture.set_filepath("wood.png"), texture)


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("slot", ["diffuse", "normal", "specular"])
def test_material_textures(stack, slot):
    """
    Checks that setting a material's texture slot undoes and redoes, both
    from a file path and from a texture item.

    Args:
        stack: The cleared undo stack.
        slot: The name of the texture slot to set.

    """
    material = create("material")
    setter = getattr(material, f"set_{slot}_texture")
    texture = create("texture")
    current = getattr(material, f"{slot}_texture")()

    check_undo(lambda: setter("wood.png"), material, current)
    check_undo(lambda: setter(texture), material, current, texture)


# ----------------------------------------------------------------------------------------------------------------------
# -- Deformers
# ----------------------------------------------------------------------------------------------------------------------
def test_deformer_mesh(stack):
    """
    Checks that moving a deformer to the stack of another mesh undoes and
    redoes, and that its mesh follows.

    Args:
        stack: The cleared undo stack.

    """
    deformer, mesh, other = create("deformer"), create("mesh"), create("mesh")
    with skinned_alive.undo_suspended():
        add_to_stack(mesh=mesh, deformer=deformer)
        other.add_child(create("deformer_stack"))

    assert check_undo(lambda: add_to_stack(mesh=other, deformer=deformer), mesh, other) == 1
    assert deformer.mesh() is other


# ----------------------------------------------------------------------------------------------------------------------
def test_deformer_stack(stack):
    """
    Checks that adding and removing deformers on a deformer stack undo and
    redo.

    Args:
        stack: The cleared undo stack.

    """
    deformers = create("deformer_stack")
    first, second, third = create("deformer"), create("deformer"), create("deformer")
    with skinned_alive.undo_suspended():
        deformers.add_deformer(first)
        deformers.add_deformer(second)

    assert check_undo(lambda: deformers.add_deformer(third), deformers) == 1
    assert check_undo(lambda: deformers.set_deformer_index(first, 2), deformers) == 1
    assert check_undo(lambda: deformers.create_deformer("skin"), deformers) == 1
    assert check_undo(lambda: deformers.remove_deformer(first), deformers) == 1


# ----------------------------------------------------------------------------------------------------------------------
# -- Hierarchy
# ----------------------------------------------------------------------------------------------------------------------
def test_add_and_remove_children(stack):
    """
    Checks that adding and removing children are one step each, and that
    undoing a removal puts the child back in its place.

    Args:
        stack: The cleared undo stack.

    """
    root = create("hierarchical")
    first, second, third = create("bone"), create("bone"), create("bone")
    with skinned_alive.undo_suspended():
        root.add_child(first)
        root.add_child(second)
        root.add_child(third)

    # -- Removing from the middle must put it back in the same place
    assert check_undo(lambda: root.remove_child(second), root, second) == 1
    assert check_undo(lambda: root.add_child(create("bone")), root) == 1


# ----------------------------------------------------------------------------------------------------------------------
def test_set_parent_moves_between_parents(stack):
    """
    Checks that moving a child to another parent, or to no parent, is one
    step which undoes and redoes.

    Args:
        stack: The cleared undo stack.

    """
    root = create("hierarchical")
    left, right, child = create("bone"), create("bone"), create("bone")
    with skinned_alive.undo_suspended():
        root.add_child(left)
        root.add_child(right)
        left.add_child(child)

    assert check_undo(lambda: child.set_parent(right), root) == 1
    assert check_undo(lambda: child.set_parent(None), root, child) == 1


# ----------------------------------------------------------------------------------------------------------------------
def test_parenting_to_the_same_parent_adds_no_step(stack):
    """
    Checks that parenting an item to the parent it already has records
    nothing, whichever side it is done from.

    Args:
        stack: The cleared undo stack.

    """
    root, bone = create("hierarchical"), create("bone")
    with skinned_alive.undo_suspended():
        root.add_child(bone)

    bone.set_parent(root)
    root.add_child(bone)
    assert not stack.can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_world_matrix_follows_undo(stack):
    """
    Checks that a child's world matrix goes back to what it was when a move
    of its parent is undone.

    Args:
        stack: The cleared undo stack.

    """
    root, upper, lower, _ = layered_scene()
    before = lower.world_matrix()
    upper.set_position([5, 0, 0])
    stack.undo()
    assert lower.world_matrix() == before


# ----------------------------------------------------------------------------------------------------------------------
# -- Transforms
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("change", [
    lambda bone: bone.set_position([4, 5, 6]),
    lambda bone: bone.set_euler_rotation([10, 20, 30]),
    lambda bone: bone.set_quaternion_rotation([0, 0, 0.7071, 0.7071]),
    lambda bone: bone.set_scale([2, 2, 2]),
    lambda bone: bone.set_matrix([2, 0, 0, 1, 0, 2, 0, 2, 0, 0, 2, 3, 0, 0, 0, 1]),
    lambda bone: bone.set_position([4, 5, 6], "pose"),
])
def test_transform_setters(stack, change):
    """
    Checks that each transform setter is one step which undoes and redoes.

    Args:
        stack: The cleared undo stack.
        change: Calls the setter on the bone it is given.

    """
    root, upper, lower, _ = layered_scene()
    assert check_undo(lambda: change(upper), root) == 1


# ----------------------------------------------------------------------------------------------------------------------
def test_setting_the_same_matrix_adds_no_step(stack):
    """
    Checks that setting a position to the one it already has records nothing.

    Args:
        stack: The cleared undo stack.

    """
    root, upper, lower, _ = layered_scene()
    upper.set_position(upper.get_position())
    assert not stack.can_undo


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("change", [
    lambda bone: bone.add_layer("extra"),
    lambda bone: bone.remove_layer("pose"),
    lambda bone: bone.set_layer_order(["polish", "pose"]),
    lambda bone: bone.set_active_layer("pose"),
])
def test_transform_layers(stack, change):
    """
    Checks that each change to a transform's layers is one step which undoes
    and redoes.

    Args:
        stack: The cleared undo stack.
        change: Makes the layer change on the bone it is given.

    """
    root, upper, lower, _ = layered_scene()
    assert check_undo(lambda: change(upper), root) == 1


# ----------------------------------------------------------------------------------------------------------------------
def test_alpha_of_a_layer_the_transform_owns(stack):
    """
    Checks that setting the alpha of a layer the transform added itself is
    one step which undoes and redoes.

    Args:
        stack: The cleared undo stack.

    """
    root, upper, lower, _ = layered_scene()
    with skinned_alive.undo_suspended():
        upper.add_layer("own")
    stack.clear()
    assert check_undo(lambda: upper.set_layer_alpha("own", 0.25), root) == 1


# ----------------------------------------------------------------------------------------------------------------------
def test_stack_layer_alphas_follow_the_stack(stack):
    """
    Checks that a transform cannot set the alpha of a layer the transform
    stack drives, and that its alpha follows the stack's through undo.

    Args:
        stack: The cleared undo stack.

    """
    # -- The stack drives the alpha of its layers, so a transform cannot set
    # -- its own, and follows the stack when it changes
    root, upper, lower, layers = layered_scene()
    with pytest.raises(RuntimeError):
        upper.set_layer_alpha("pose", 0.25)

    layers.set_layer_alpha("pose", 0.5)
    assert upper.get_layer_alpha("pose") == 0.5
    assert lower.get_layer_alpha("pose") == 0.5

    skinned_alive.undo()
    assert upper.get_layer_alpha("pose") == 1.0


# ----------------------------------------------------------------------------------------------------------------------
def test_removing_the_active_layer(stack):
    """
    Checks that removing a transform's active layer undoes and redoes.

    Args:
        stack: The cleared undo stack.

    """
    root, upper, lower, _ = layered_scene()
    with skinned_alive.undo_suspended():
        upper.set_active_layer("pose")
    stack.clear()
    check_undo(lambda: upper.remove_layer("pose"), root)


# ----------------------------------------------------------------------------------------------------------------------
# -- Transform stacks
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("change", [
    lambda layers: layers.add_layer("extra"),
    lambda layers: layers.remove_layer("pose"),
    lambda layers: layers.set_layer_index("polish", 0),
    lambda layers: layers.set_layer_alpha("pose", 0.5),
    lambda layers: layers.set_active_layer("pose"),
])
def test_transform_stack(stack, change):
    """
    Checks that each change to a transform stack is one step which undoes and
    redoes across every transform below the root.

    Args:
        stack: The cleared undo stack.
        change: Makes the change on the transform stack it is given.

    """
    root, upper, lower, layers = layered_scene()
    assert check_undo(lambda: change(layers), root) == 1


# ----------------------------------------------------------------------------------------------------------------------
def test_transform_stack_puts_matrices_back(stack):
    """
    Checks that undoing the removal of a stack layer gives the transforms
    their matrices on that layer back.

    Args:
        stack: The cleared undo stack.

    """
    root, upper, lower, layers = layered_scene()
    layers.remove_layer("pose")
    stack.undo()
    assert upper.get_position("pose") == [0.0, 1.0, 0.0]


# ----------------------------------------------------------------------------------------------------------------------
def test_set_transforms_on_layer(stack):
    """
    Checks that setting the matrices of several transforms on a layer at once
    is one step which undoes and redoes.

    Args:
        stack: The cleared undo stack.

    """
    root, upper, lower, layers = layered_scene()
    matrix = [1, 0, 0, 7, 0, 1, 0, 8, 0, 0, 1, 9, 0, 0, 0, 1]
    assert check_undo(
        lambda: layers.set_transforms_on_layer("pose", {upper.name(): matrix, lower.name(): matrix}),
        root,
    ) == 1


# ----------------------------------------------------------------------------------------------------------------------
def test_a_bone_made_in_a_layered_scene_gets_its_layers(stack):
    """
    Checks that a bone made in a scene with a transform stack gets the
    stack's layers without recording a step, and that parenting it undoes.

    Args:
        stack: The cleared undo stack.

    """
    root, upper, lower, layers = layered_scene()
    bone = create("bone")

    # -- create() does not record making the item, and getting its layers adds
    # -- no step of its own
    assert bone.layers() == ["base", "pose", "polish"]
    assert not stack.can_undo

    assert check_undo(lambda: lower.add_child(bone), root, bone) == 1


# ----------------------------------------------------------------------------------------------------------------------
def test_a_second_transform_stack_is_refused(stack, scene):
    """
    Checks that adding a second transform stack raises and leaves the scene
    and the undo stack as they were.

    Args:
        stack: The cleared undo stack.
        scene: The scene of the current test.

    """
    root, upper, lower, layers = layered_scene()
    before = skinned_alive.testing.snapshot(root)
    count = len(scene.all_items())

    with pytest.raises(ValueError):
        create("transform_stack")

    assert skinned_alive.testing.snapshot(root) == before
    assert len(scene.all_items()) == count
    assert scene.items_with_traits("transform_stack") == [layers]
    assert not stack.can_undo


# ----------------------------------------------------------------------------------------------------------------------
# -- Meshes
# ----------------------------------------------------------------------------------------------------------------------
def triangle_mesh():
    """
    Makes a mesh with four vertices and one triangle, with normals computed.
    Building it is not recorded.

    Returns:
        The mesh item.

    """
    with skinned_alive.undo_suspended():
        mesh = create("mesh")
        mesh.set_faces([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2]])
        mesh.compute_normals()
    skinned_alive.undo_stack().clear()
    return mesh


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("change", [
    lambda mesh: mesh.set_faces([[0, 0, 0], [2, 0, 0], [0, 2, 0]], [[0, 1, 2]]),
    lambda mesh: mesh.add_vertex([5, 5, 5]),
    lambda mesh: mesh.add_face([0, 2, 3]),
    lambda mesh: mesh.compute_normals(hard_edges=[0]),
    lambda mesh: mesh.set_vertex_position(1, [3, 0, 0]),
    lambda mesh: mesh.set_vertex_positions([[0, 0, 1]] * 4),
    lambda mesh: mesh.set_corner_normal(0, [0, 1, 0]),
    lambda mesh: mesh.set_corner_uv(1, [0.5, 0.5]),
    lambda mesh: mesh.set_corner_uv(1, [0.5, 0.5], "lightmap"),
    lambda mesh: mesh.add_uv_set("lightmap"),
    lambda mesh: mesh.set_face_material(0, 1),
    lambda mesh: mesh.add_material(create("material")),
])
def test_mesh(stack, change):
    """
    Checks that each mesh edit is one step which undoes and redoes.

    Args:
        stack: The cleared undo stack.
        change: Makes the edit on the mesh it is given.

    """
    mesh = triangle_mesh()
    assert check_undo(lambda: change(mesh), mesh) == 1


# ----------------------------------------------------------------------------------------------------------------------
def test_mesh_edits_on_top_of_a_rebuild(stack):
    """
    Checks that in place edits made after a rebuild undo back to the mesh as
    it was before the rebuild, and redo again.

    Args:
        stack: The cleared undo stack.

    """
    # -- A rebuild keeps the old arrays and later edits change the new ones in
    # -- place, so undoing both must leave the old arrays as they were
    mesh = triangle_mesh()
    before = skinned_alive.testing.snapshot(mesh)

    mesh.add_vertex([5, 5, 5])
    mesh.set_vertex_position(0, [9, 9, 9])
    mesh.set_corner_normal(1, [1, 0, 0])
    stack.undo(3)
    assert skinned_alive.testing.snapshot(mesh) == before

    stack.redo(3)
    assert mesh.get_vertex_position(0) == [9, 9, 9]
    assert mesh.vertex_count() == 5


# ----------------------------------------------------------------------------------------------------------------------
def test_setting_a_vertex_to_where_it_is_adds_no_step(stack):
    """
    Checks that moving a vertex to the position it already has records
    nothing.

    Args:
        stack: The cleared undo stack.

    """
    mesh = triangle_mesh()
    mesh.set_vertex_position(1, [1, 0, 0])
    assert not stack.can_undo


# ----------------------------------------------------------------------------------------------------------------------
def test_mesh_material_slots(stack):
    """
    Checks that setting a mesh's material slot to another material, or to
    None, is one step which undoes and redoes.

    Args:
        stack: The cleared undo stack.

    """
    mesh = triangle_mesh()
    first, second = create("material"), create("material")
    with skinned_alive.undo_suspended():
        mesh.add_material(first)
    skinned_alive.undo_stack().clear()

    assert check_undo(lambda: mesh.set_material(0, second), mesh) == 1
    assert check_undo(lambda: mesh.set_material(0, None), mesh) == 1


# ----------------------------------------------------------------------------------------------------------------------
# -- Skins
# ----------------------------------------------------------------------------------------------------------------------
def skinned_scene():
    """
    A quad skinned to two bones, with a second skin layer. Building it is not
    recorded.

    Returns:
        A tuple of the root, the mesh, the skin, the upper bone and the lower
        bone.

    """
    with skinned_alive.undo_suspended():
        root = create("hierarchical")
        mesh = create("mesh")
        mesh.set_faces([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]])
        root.add_child(mesh)

        upper, lower = create("bone"), create("bone")
        root.add_child(upper)
        upper.add_child(lower)
        lower.set_position([0, 1, 0])

        skin = create("skin")
        add_to_stack(mesh=mesh, deformer=skin)
        skin.add_bone(upper)
        skin.add_bone(lower)
        skin.set_weights([[1, 0], [1, 0], [0, 1], [0, 1]])
        skin.add_layer("fix", "override")
    skinned_alive.undo_stack().clear()
    return root, mesh, skin, upper, lower


# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("change", [
    lambda skin, upper, lower: skin.set_weights([[0.5, 0.5]] * 4),
    lambda skin, upper, lower: skin.set_weights_array([[0.5, 0.5]] * 4, "fix"),
    lambda skin, upper, lower: skin.set_vertex_weights(1, [0.25, 0.75]),
    lambda skin, upper, lower: skin.set_bone_weights(lower, [0, 0.5, 0.5, 1]),
    lambda skin, upper, lower: skin.set_weight(0, lower, 0.5, "fix"),
    lambda skin, upper, lower: skin.add_layer("extra", "transparent"),
    lambda skin, upper, lower: skin.remove_layer("fix"),
    lambda skin, upper, lower: skin.set_layer_alpha("fix", 0.5),
    lambda skin, upper, lower: skin.set_active_layer("fix"),
    lambda skin, upper, lower: skin.rename_layer("fix", "renamed"),
    lambda skin, upper, lower: skin.set_bone_locked(upper, True),
    lambda skin, upper, lower: skin.set_vertices_locked([1, 3], True),
    lambda skin, upper, lower: skin.set_cells_locked([1, 3], upper, True),
    lambda skin, upper, lower: skin.edit_weights([0, 1], [lower], [[0.5], [0.25]]),
    lambda skin, upper, lower: skin.remove_bone(upper),
    lambda skin, upper, lower: skin.rebind(),
])
def test_skin(stack, change):
    """
    Checks that each skin edit is one step which undoes and redoes.

    Args:
        stack: The cleared undo stack.
        change: Makes the edit, given the skin and its upper and lower bones.

    """
    root, mesh, skin, upper, lower = skinned_scene()
    assert check_undo(lambda: change(skin, upper, lower), root, skin) == 1


# ----------------------------------------------------------------------------------------------------------------------
def test_adding_a_bone_to_a_skin(stack):
    """
    Checks that adding a bone to a skin is one step which undoes and redoes,
    and that the bone goes on the end.

    Args:
        stack: The cleared undo stack.

    """
    root, mesh, skin, upper, lower = skinned_scene()
    bone = create("bone")
    assert check_undo(lambda: skin.add_bone(bone), root, skin, bone) == 1
    assert skin.bones() == [upper, lower, bone]


# ----------------------------------------------------------------------------------------------------------------------
def test_removing_the_active_skin_layer(stack):
    """
    Checks that removing the skin's active layer makes the base layer active,
    and that undoing it makes the layer active again.

    Args:
        stack: The cleared undo stack.

    """
    root, mesh, skin, upper, lower = skinned_scene()
    with skinned_alive.undo_suspended():
        skin.set_active_layer("fix")
    assert check_undo(lambda: skin.remove_layer("fix"), root, skin) == 1
    assert skin.active_layer() == skin.base_layer
    stack.undo()
    assert skin.active_layer() == "fix"


# ----------------------------------------------------------------------------------------------------------------------
def test_a_vertex_beyond_the_weights_grows_every_layer(stack):
    """
    Checks that setting a weight on a vertex past the end of the weights,
    which grows every layer, is one step which undoes and redoes.

    Args:
        stack: The cleared undo stack.

    """
    root, mesh, skin, upper, lower = skinned_scene()
    with skinned_alive.undo_suspended():
        skin = create("skin")
        add_to_stack(mesh=mesh, deformer=skin)
        skin.add_bone(upper)
        skin.add_bone(lower)
        skin.add_layer("fix", "override")
        skin.set_weights([[1, 0]])
        skin.set_weights_array([[0, 1]], "fix")
    skinned_alive.undo_stack().clear()
    assert len(skin.weights_array()) == 1

    assert check_undo(lambda: skin.set_weight(3, lower, 1.0), root, skin) == 1
    skin.set_weight(3, lower, 1.0)
    assert len(skin.weights_array("fix")) == 4


# ----------------------------------------------------------------------------------------------------------------------
def test_weights_follow_undo(stack):
    """
    Checks that the resolved weights go back to what they were when a weight
    change is undone.

    Args:
        stack: The cleared undo stack.

    """
    root, mesh, skin, upper, lower = skinned_scene()
    before = skin.resolved_weights_array()
    skin.set_vertex_weights(0, [0, 1])
    stack.undo()
    assert (skin.resolved_weights_array() == before).all()


# ----------------------------------------------------------------------------------------------------------------------
# -- Deleting
# ----------------------------------------------------------------------------------------------------------------------
def test_deleting_a_bone_removes_it_from_the_skin_in_one_step(stack):
    """
    Checks that deleting a bone also takes it out of the skin, all in one
    step, and that undoing puts it back.

    Args:
        stack: The cleared undo stack.

    """
    root, mesh, skin, upper, lower = skinned_scene()
    assert check_undo(lower.delete, root, skin) == 1

    lower.delete()
    assert skin.bones() == [upper]
    stack.undo()
    assert skin.bones() == [upper, lower]


# ----------------------------------------------------------------------------------------------------------------------
def test_a_bone_brought_back_by_undo_can_be_deleted_again(stack):
    """
    Checks that a bone put back in a skin by undo is taken out again when it
    is deleted.

    Args:
        stack: The cleared undo stack.

    """
    root, mesh, skin, upper, lower = skinned_scene()
    skin.remove_bone(lower)
    stack.undo()

    lower.delete()
    assert skin.bones() == [upper]


# ----------------------------------------------------------------------------------------------------------------------
def test_deleting_a_bone_which_was_removed_leaves_the_skin_alone(stack):
    """
    Checks that deleting a bone already removed from a skin records one step,
    and that undoing it does not put the bone back in the skin.

    Args:
        stack: The cleared undo stack.

    """
    root, mesh, skin, upper, lower = skinned_scene()
    skin.remove_bone(lower)
    stack.clear()

    # -- The delete is recorded, as it takes the bone out of the scene, but
    # -- undoing it must not put the bone back in the skin
    lower.delete()
    assert skin.bones() == [upper]
    assert len(stack.undo_labels) == 1
    stack.undo()
    assert skin.bones() == [upper]


# ----------------------------------------------------------------------------------------------------------------------
def test_deleting_an_item_takes_it_out_of_the_scene_in_one_step(stack, scene):
    """
    Checks that deleting an item takes it out of the scene in one step, which
    undo puts back and redo takes out again.

    Args:
        stack: The cleared undo stack.
        scene: The scene of the current test.

    """
    bone = create("bone")
    bone.delete()
    assert scene.find_item(bone.guid()) is None
    assert len(stack.undo_labels) == 1

    stack.undo()
    assert scene.find_item(bone.guid()) is bone

    stack.redo()
    assert scene.find_item(bone.guid()) is None


# ----------------------------------------------------------------------------------------------------------------------
def test_deleting_an_item_which_has_left_the_scene_adds_no_step(stack, scene):
    """
    Checks that removing an item which is already out of the scene records
    nothing.

    Args:
        stack: The cleared undo stack.
        scene: The scene of the current test.

    """
    bone = create("bone")
    with skinned_alive.undo_suspended():
        scene.remove_item(bone)

    scene.remove_item(bone)
    assert not stack.can_undo

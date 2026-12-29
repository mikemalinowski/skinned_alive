"""
Opening, importing and exporting .fbx files.

The round trips only show that the two halves of the translator agree. So most of
the import tests make their file with the SDK instead, the way another application
would have.
"""
import math
import os

import numpy as np
import pytest

import skinned_alive
from skinned_alive.extensions.translators.base import translator_factory
from skinned_alive.lib import Matrix3, Matrix4, MeshData

# -- There is no SDK for every platform and version of Python, in which case there
# -- is no translator either
sdk = pytest.importorskip("skinned_alive.extensions.translators.plugins.fbx.sdk")
from skinned_alive.extensions.translators.plugins.fbx import convert

fbx = sdk.fbx


# -- Making files with the SDK
# ----------------------------------------------------------------------------------------------------------------------
class SdkFile:
    """
    A file being made with the SDK.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self):
        """
        Starts an empty scene, Y up and in centimetres.

        """
        self.manager = sdk.create_manager()
        self.scene = fbx.FbxScene.Create(self.manager, "")
        self.settings = self.scene.GetGlobalSettings()
        self.settings.SetAxisSystem(fbx.FbxAxisSystem.MayaYUp)
        self.settings.SetSystemUnit(fbx.FbxSystemUnit.cm)

    # ------------------------------------------------------------------------------------------------------------------
    def node(self, name, position=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), parent=None, attribute=None):
        """
        Adds a node.

        """
        node = fbx.FbxNode.Create(self.scene, name)
        node.LclTranslation.Set(fbx.FbxDouble3(*position))
        node.LclRotation.Set(fbx.FbxDouble3(*rotation))
        node.LclScaling.Set(fbx.FbxDouble3(*scale))
        if attribute is not None:
            node.SetNodeAttribute(attribute)
        (parent or self.scene.GetRootNode()).AddChild(node)
        return node

    # ------------------------------------------------------------------------------------------------------------------
    def bone(self, name, **kwargs):
        """
        Adds a skeleton node.

        """
        skeleton = fbx.FbxSkeleton.Create(self.scene, "")
        skeleton.SetSkeletonType(fbx.FbxSkeleton.EType.eLimbNode)
        return self.node(name, attribute=skeleton, **kwargs)

    # ------------------------------------------------------------------------------------------------------------------
    def mesh(self, name, positions, faces, **kwargs):
        """
        Adds a mesh node, giving the node.

        """
        mesh = fbx.FbxMesh.Create(self.scene, name)
        mesh.InitControlPoints(len(positions))
        for index, position in enumerate(positions):
            mesh.SetControlPointAt(fbx.FbxVector4(*position), index)
        for face in faces:
            mesh.BeginPolygon()
            for vertex_id in face:
                mesh.AddPolygon(vertex_id)
            mesh.EndPolygon()
        return self.node(name, attribute=mesh, **kwargs)

    # ------------------------------------------------------------------------------------------------------------------
    def bind(self, mesh_node, bones, skinning_type=None):
        """
        Skins a mesh to bones where they all are now, with vertex n wholly on
        bone n, starting again when the bones run out.

        """
        skin = fbx.FbxSkin.Create(self.scene, "")
        skin.SetSkinningType(skinning_type or fbx.FbxSkin.EType.eLinear)
        for index, bone in enumerate(bones):
            cluster = fbx.FbxCluster.Create(self.scene, "")
            cluster.SetLink(bone)
            cluster.SetLinkMode(fbx.FbxCluster.ELinkMode.eTotalOne)
            cluster.SetTransformMatrix(mesh_node.EvaluateGlobalTransform())
            cluster.SetTransformLinkMatrix(bone.EvaluateGlobalTransform())
            for vertex_id in range(index, mesh_node.GetMesh().GetControlPointsCount(), len(bones)):
                cluster.AddControlPointIndex(vertex_id, 1.0)
            skin.AddCluster(cluster)
        mesh_node.GetMesh().AddDeformer(skin)

    # ------------------------------------------------------------------------------------------------------------------
    def blendshape(self, mesh_node, name, channels):
        """
        Gives a mesh a blendshape. Each channel is (name, percent, shapes), where
        shapes is a list of (full percent, positions).

        """
        blendshape = fbx.FbxBlendShape.Create(self.scene, name)
        for channel_name, percent, shapes in channels:
            channel = fbx.FbxBlendShapeChannel.Create(self.scene, channel_name)
            for full_percent, positions in shapes:
                shape = fbx.FbxShape.Create(self.scene, "")
                shape.InitControlPoints(len(positions))
                for index, position in enumerate(positions):
                    shape.SetControlPointAt(fbx.FbxVector4(*position), index)
                channel.AddTargetShape(shape, full_percent)
            channel.DeformPercent.Set(percent)
            blendshape.AddBlendShapeChannel(channel)
        mesh_node.GetMesh().AddDeformer(blendshape)

    # ------------------------------------------------------------------------------------------------------------------
    def write(self, path):
        """
        Writes the file, giving its path as text.

        """
        sdk.write_file(manager=self.manager, scene=self.scene, filepath=str(path))
        self.manager.Destroy()
        return str(path)


QUAD_POSITIONS = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
QUAD_FACES = [(0, 1, 2, 3)]


# -- Helpers
# ----------------------------------------------------------------------------------------------------------------------
def named(app):
    """
    Gives every item with a name, by its name.

    """
    return {
        item.name(): item
        for item in app.scene().all_items()
        if item.name()
    }


# ----------------------------------------------------------------------------------------------------------------------
def world_positions(mesh):
    """
    Gives where the vertices of a mesh are in the world, once deformed.

    """
    matrix = mesh.world_matrix().raw()
    return np.array(mesh.get_deformed_positions()) @ matrix[:3, :3].T + matrix[:3, 3]


# ----------------------------------------------------------------------------------------------------------------------
def box_data():
    """
    Gives a box standing on the origin, three high, with hard normals and two uv
    sets, one of which has a corner with no uv.

    """
    data = MeshData()
    data.positions = np.array(
        [
            [x, y, z]
            for y in range(4)
            for x, z in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))
        ],
        dtype=np.float64,
    )
    faces = [
        [row * 4 + side, row * 4 + 4 + side, row * 4 + 4 + (side + 1) % 4, row * 4 + (side + 1) % 4]
        for row in range(3)
        for side in range(4)
    ]
    data.face_vertex_counts = np.full(len(faces), 4)
    data.face_vertex_indices = np.array(faces).ravel()
    data.face_material_indices = np.arange(len(faces)) % 2

    side_normals = ([0, 0, -1], [1, 0, 0], [0, 0, 1], [-1, 0, 0])
    data.corner_normals = np.repeat([side_normals[index % 4] for index in range(len(faces))], 4, axis=0)

    uvs = data.positions[data.face_vertex_indices][:, :2]
    lightmap = uvs * 0.5
    lightmap[3] = np.nan
    data.uv_sets = {"map1": uvs, "lightmap": lightmap}
    return data


# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def character(app):
    """
    Fills the scene with a box skinned to three bones, with a mix of rotation
    orders, an even scale, two materials and a layer on the skin.

    """
    scene = app.scene()
    group = scene.add_item("transform")
    group.set_name("group")
    group.set_position([2, 0, 1])

    mesh = scene.add_item("mesh")
    mesh.set_name("body")
    group.add_child(mesh)
    mesh.set_mesh_data(box_data())
    for name in ("cloth", "leather"):
        material = scene.add_item("material")
        material.set_name(name)
        material.set_diffuse_texture(f"C:/textures/{name}_d.png")
        mesh.add_material(material)
    material.set_normal_texture("C:/textures/leather_n.png")
    material.set_specular_texture("C:/textures/leather_s.png")

    parent = group
    bones = []
    for index, order in enumerate(("xyz", "zxy", "yzx")):
        bone = scene.add_item("bone")
        bone.set_name(f"bone_{index}")
        bone.set_rotation_order(order)
        bone.set_euler_rotation([10 * index, 25, -15])
        bone.set_position([0, 1 if index else 0, 0])
        bone.set_scale([1.5, 1.5, 1.5] if index == 1 else [1, 1, 1])
        parent.add_child(bone)
        bones.append(bone)
        parent = bone

    stack = scene.add_item("deformer_stack")
    mesh.add_child(stack)
    skin = stack.create_deformer("skin")
    for bone in bones:
        skin.add_bone(bone)
    weights = np.random.default_rng(4).random((16, 3))
    skin.set_weights_array(weights / weights.sum(axis=1, keepdims=True))

    skin.add_layer("fixes", "override")
    fixes = np.zeros((16, 3))
    fixes[5] = [0, 0, 1]
    skin.set_weights_array(fixes, layer_name="fixes")
    return dict(mesh=mesh, skin=skin, bones=bones, group=group)


# -- The translator
# ----------------------------------------------------------------------------------------------------------------------
def test_the_translator_is_found():
    """
    It reads and writes .fbx, and does not count as saving the scene.

    """
    for read_or_write in ("read", "write"):
        translator = translator_factory().resolve_translator("a.FBX", read_or_write)
        assert translator.identifier == "fbx"
        assert translator.remove_scene_dirty_flag is False


# -- Round trip
# ----------------------------------------------------------------------------------------------------------------------
def test_importing_more_bones_than_the_limit(app, character, tmp_path):
    """
    Weights over the influence limit are kept as the skin is read, and there is a
    message to say so.

    """
    # -- The layers are combined as the file is written
    weights = np.array(character["skin"].resolved_weights_array())
    path = str(tmp_path / "limited.fbx")
    assert app.save(path)
    skinned_alive.preferences.set_preference("skin.influences.max", 2)

    messages = []
    app.translator_messages.connect(messages.extend)
    assert app.open(path)
    assert any("more than 2 bones, on body" in message for message in messages)
    skin, = app.scene().items_with_traits("skin")
    assert np.allclose(skin.weights_array(layer_name="base"), weights, atol=1e-5)


# ----------------------------------------------------------------------------------------------------------------------
def test_round_trip(app, character, tmp_path):
    """
    A character comes back with everything which is carried across, and deforms
    the same when it is posed.

    """
    # -- A name which is not plain English also has to work
    path = str(tmp_path / "personnage_é_日本.fbx")
    assert app.save(path)
    assert app.open(path)
    loaded = named(app)

    for name in ("group", "body", "bone_0", "bone_1", "bone_2"):
        original = next(
            item
            for item in (character["group"], character["mesh"], *character["bones"])
            if item.name() == name
        )
        assert loaded[name].world_matrix().is_close(original.world_matrix(), 1e-9)
        assert loaded[name].get_rotation_order(layer_name="base") == original.get_rotation_order()
        assert loaded[name].parent() is (loaded[original.parent().name()] if original.parent() else None)
        assert loaded[name].has_trait("bone") == original.has_trait("bone")

    expected = character["mesh"].get_mesh_data()
    data = loaded["body"].get_mesh_data()
    np.testing.assert_allclose(data.positions, expected.positions)
    np.testing.assert_array_equal(data.face_vertex_indices, expected.face_vertex_indices)
    np.testing.assert_array_equal(data.face_vertex_counts, expected.face_vertex_counts)
    np.testing.assert_array_equal(data.face_material_indices, expected.face_material_indices)
    np.testing.assert_allclose(data.corner_normals, expected.corner_normals, atol=1e-7)
    assert list(data.uv_sets) == ["map1", "lightmap"]
    for name, uvs in expected.uv_sets.items():
        np.testing.assert_allclose(data.uv_sets[name], uvs, atol=1e-7)

    materials = loaded["body"].materials()
    assert [material.name() for material in materials] == ["cloth", "leather"]
    assert os.path.basename(materials[0].diffuse_texture().filepath()) == "cloth_d.png"
    assert os.path.basename(materials[1].normal_texture().filepath()) == "leather_n.png"
    assert os.path.basename(materials[1].specular_texture().filepath()) == "leather_s.png"
    assert materials[0].normal_texture().filepath() == ""

    # -- The layers of the skin are combined into the base layer
    skin = app.scene().items_with_traits("skin")[0]
    assert skin.layers() == ["base"]
    np.testing.assert_allclose(skin.weights_array(), character["skin"].resolved_weights_array(), atol=1e-6)
    assert skin.weights_array()[5].tolist() == [0, 0, 1]

    # -- Nothing moves until it is posed, and then both move the same
    np.testing.assert_allclose(loaded["body"].get_deformed_positions(), expected.positions, atol=1e-6)
    for bones in (character["bones"], [loaded["bone_0"], loaded["bone_1"], loaded["bone_2"]]):
        bones[1].set_matrix(bones[1].matrix() @ Matrix4.compose([0, 0.2, 0], Matrix3.from_euler([20, 0, 40])))
    deformed = character["mesh"].get_deformed_positions()
    assert not np.allclose(deformed, expected.positions, atol=0.1)
    np.testing.assert_allclose(loaded["body"].get_deformed_positions(), deformed, atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_a_bone_moved_after_binding_keeps_its_deformation(app, character, tmp_path):
    """
    Bones exported away from where they were bound open at the bind pose.

    """
    bind_worlds = [
        bone.world_matrix()
        for bone in character["bones"]
    ]
    character["bones"][0].set_euler_rotation([0, 0, 70])
    path = str(tmp_path / "posed.fbx")
    assert app.save(path)

    messages = []
    app.translator_messages.connect(messages.extend)
    assert app.open(path)
    assert any("bind pose" in message for message in messages)
    loaded = named(app)
    for index, world in enumerate(bind_worlds):
        assert loaded[f"bone_{index}"].world_matrix().is_close(world, 1e-6)
    np.testing.assert_allclose(loaded["body"].get_deformed_positions(), box_data().positions, atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_one_file_after_another(app, character, tmp_path):
    """
    Nothing of one file gets into the next. The SDK can hand back an object of a
    file which was closed, which showed as the wrong materials or an error.

    """
    path = str(tmp_path / "again.fbx")
    expected = character["mesh"].get_mesh_data().face_material_indices
    for _ in range(15):
        assert app.save(path)
        assert app.open(path)
        mesh = named(app)["body"]
        np.testing.assert_array_equal(mesh.get_mesh_data().face_material_indices, expected)
        assert [material.name() for material in mesh.materials()] == ["cloth", "leather"]
        assert os.path.basename(mesh.materials()[1].normal_texture().filepath()) == "leather_n.png"


# -- Units and axes
# ----------------------------------------------------------------------------------------------------------------------
def test_z_up_in_metres_becomes_y_up_in_centimetres(app, tmp_path):
    """
    A file which is Z up and in metres is turned and enlarged, with no scale
    added to anything.

    """
    file = SdkFile()
    file.settings.SetAxisSystem(fbx.FbxAxisSystem.MayaZUp)
    file.settings.SetSystemUnit(fbx.FbxSystemUnit.m)
    root = file.bone("root", position=(0, 0, 1))
    tip = file.bone("tip", position=(0, 0, 0.5), parent=root)
    mesh = file.mesh("quad", QUAD_POSITIONS, QUAD_FACES, position=(0, 0, 1))
    file.bind(mesh, [root, tip])

    assert app.open(file.write(tmp_path / "z_up.fbx"))
    loaded = named(app)
    assert loaded["root"].world_matrix().translation.is_close([0, 100, 0], 1e-4)
    assert loaded["tip"].world_matrix().translation.is_close([0, 150, 0], 1e-4)
    for item in loaded.values():
        if item.has_trait("transform"):
            assert item.get_scale().is_close([1, 1, 1], 1e-6)

    # -- Y in the file is -Z here
    expected = [[0, 100, 0], [100, 100, 0], [100, 100, -100], [0, 100, -100]]
    np.testing.assert_allclose(world_positions(loaded["quad"]), expected, atol=1e-3)


# -- Bind pose
# ----------------------------------------------------------------------------------------------------------------------
def test_a_posed_file_opens_at_its_bind_pose(app, tmp_path):
    """
    A posed file opens where it was bound. A bone which is not in the skin goes
    along with its parent, and adding it later does not move the mesh.

    """
    file = SdkFile()
    root = file.bone("root")
    arm = file.bone("arm", position=(2, 0, 0), parent=root)
    file.bone("finger", position=(1, 0, 0), parent=arm)
    mesh = file.mesh("quad", QUAD_POSITIONS, QUAD_FACES)
    file.bind(mesh, [root, arm])
    arm.LclRotation.Set(fbx.FbxDouble3(0, 0, 90))

    assert app.open(file.write(tmp_path / "posed.fbx"))
    loaded = named(app)
    assert loaded["arm"].world_matrix().is_close(Matrix4.compose([2, 0, 0]), 1e-6)
    assert loaded["finger"].world_matrix().translation.is_close([3, 0, 0], 1e-6)

    np.testing.assert_allclose(loaded["quad"].get_deformed_positions(), QUAD_POSITIONS, atol=1e-6)
    skin = app.scene().items_with_traits("skin")[0]
    skin.edit_weights([0, 1, 2, 3], [loaded["finger"]], [[1], [1], [1], [1]])
    np.testing.assert_allclose(loaded["quad"].get_deformed_positions(), QUAD_POSITIONS, atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_two_meshes_which_bound_a_bone_differently(app, tmp_path):
    """
    The first mesh decides where the bone is, and the second still deforms as it
    would where the file came from.

    """
    file = SdkFile()
    root = file.bone("root")
    first = file.mesh("first", QUAD_POSITIONS, QUAD_FACES)
    second = file.mesh("second", QUAD_POSITIONS, QUAD_FACES)
    file.bind(first, [root])
    root.LclTranslation.Set(fbx.FbxDouble3(0, 5, 0))
    file.bind(second, [root])

    assert app.open(file.write(tmp_path / "two.fbx"))
    loaded = named(app)
    assert loaded["root"].world_matrix().is_close(Matrix4(), 1e-6)
    np.testing.assert_allclose(world_positions(loaded["first"]), QUAD_POSITIONS, atol=1e-6)
    np.testing.assert_allclose(world_positions(loaded["second"]), np.array(QUAD_POSITIONS) - [0, 5, 0], atol=1e-6)


# -- Nodes
# ----------------------------------------------------------------------------------------------------------------------
def test_joint_orient_and_segment_scale_are_followed(app, tmp_path):
    """
    A joint orient is folded into the rotation, and a joint which does not take
    the scale of its parent is still in the right place.

    """
    file = SdkFile()
    root = file.bone("root", scale=(2, 2, 2))
    root.SetRotationActive(True)
    root.SetPreRotation(fbx.FbxNode.EPivotSet.eSourcePivot, fbx.FbxVector4(0, 0, 90))
    child = file.bone("child", position=(3, 0, 0), parent=root)
    child.SetTransformationInheritType(fbx.FbxTransform.EInheritType.eInheritRrs)
    expected = [
        convert.matrix_from_sdk(node.EvaluateGlobalTransform())
        for node in (root, child)
    ]

    assert app.open(file.write(tmp_path / "joints.fbx"))
    loaded = named(app)
    assert loaded["root"].world_matrix().is_close(expected[0], 1e-6)
    assert loaded["child"].world_matrix().is_close(expected[1], 1e-6)
    assert loaded["child"].world_matrix().translation.is_close([0, 6, 0], 1e-6)
    assert loaded["root"].get_euler_rotation(layer_name="base").is_close([0, 0, 90], 1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_what_is_left_out_is_named(app, tmp_path):
    """
    A camera is left out unless something is below it, and any node used as a
    bone becomes one.

    """
    file = SdkFile()
    file.node("alone", attribute=fbx.FbxCamera.Create(file.scene, ""))
    holder = file.node("holder", attribute=fbx.FbxLight.Create(file.scene, ""))
    locator = file.node("locator", parent=holder, attribute=fbx.FbxNull.Create(file.scene, ""))
    mesh = file.mesh("quad", QUAD_POSITIONS, QUAD_FACES)
    mesh.GetMesh().CreateElementVertexColor()
    file.bind(mesh, [locator], skinning_type=fbx.FbxSkin.EType.eDualQuaternion)

    messages = []
    app.translator_messages.connect(messages.extend)
    assert app.open(file.write(tmp_path / "camera.fbx"))
    loaded = named(app)
    assert "alone" not in loaded
    assert loaded["locator"].has_trait("bone")
    assert loaded["locator"].parent() is loaded["holder"]
    assert any("cameras, lights" in message for message in messages)
    assert any("dual quaternions" in message for message in messages)


# ----------------------------------------------------------------------------------------------------------------------
def test_duplicate_names_are_numbered(app, tmp_path):
    """
    Two nodes with one name both get one, as do any already used in the scene.

    """
    file = SdkFile()
    for parent_name in ("left", "right"):
        file.bone("hand", parent=file.bone(parent_name))
    path = file.write(tmp_path / "names.fbx")

    assert app.open(path)
    assert set(named(app)) == {"transform_stack", "left", "right", "hand", "hand1"}
    assert app.open(path, merge=True)
    assert set(named(app)) == {
        "transform_stack", "left", "right", "hand", "hand1", "left1", "right1", "hand2", "hand3",
    }


# -- Meshes
# ----------------------------------------------------------------------------------------------------------------------
def test_faces_which_cannot_be_used_are_dropped(app, tmp_path):
    """
    Broken faces go along with their normals, uvs and materials, and the others
    keep the right ones.

    """
    file = SdkFile()
    positions = [*QUAD_POSITIONS, (2, 0, 0)]
    node = file.mesh("quad", positions, [(0, 1), (0, 1, 2), (1, 1, 4), (1, 4, 2)])
    mesh = node.GetMesh()
    modes = fbx.FbxLayerElement.EMappingMode
    for name in ("a", "b"):
        node.AddMaterial(fbx.FbxSurfacePhong.Create(file.scene, name))

    # -- Each uv is the number of its corner
    uvs = mesh.CreateElementUV("map1")
    uvs.SetMappingMode(modes.eByPolygonVertex)
    uvs.SetReferenceMode(fbx.FbxLayerElement.EReferenceMode.eDirect)
    for corner in range(11):
        uvs.GetDirectArray().Add(fbx.FbxVector2(corner, 0))
    normals = mesh.CreateElementNormal()
    normals.SetMappingMode(modes.eByControlPoint)
    normals.SetReferenceMode(fbx.FbxLayerElement.EReferenceMode.eDirect)
    for vertex_id in range(5):
        normals.GetDirectArray().Add(fbx.FbxVector4(0, vertex_id, 1))
    materials = mesh.CreateElementMaterial()
    materials.SetMappingMode(modes.eByPolygon)
    materials.SetReferenceMode(fbx.FbxLayerElement.EReferenceMode.eIndexToDirect)
    for index in (0, 0, 0, 1):
        materials.GetIndexArray().Add(index)

    messages = []
    app.translator_messages.connect(messages.extend)
    assert app.open(file.write(tmp_path / "broken.fbx"))
    assert any("2 face(s) were left out" in message for message in messages)

    mesh = named(app)["quad"]
    assert mesh.faces() == [[0, 1, 2], [1, 4, 2]]
    assert mesh.vertex_count() == 5
    data = mesh.get_mesh_data()
    assert data.uv_sets["map1"][:, 0].tolist() == [2, 3, 4, 8, 9, 10]
    assert data.face_material_indices.tolist() == [0, 1]
    assert mesh.get_corner_normal(4) == pytest.approx([0, 4 / math.sqrt(17), 1 / math.sqrt(17)])


# ----------------------------------------------------------------------------------------------------------------------
def test_a_geometric_offset_moves_the_vertices(app, tmp_path):
    """
    The offset of a node moves its vertices, but not its children.

    """
    file = SdkFile()
    node = file.mesh("quad", QUAD_POSITIONS, QUAD_FACES)
    node.SetGeometricTranslation(fbx.FbxNode.EPivotSet.eSourcePivot, fbx.FbxVector4(0, 0, 7))
    file.node("below", parent=node)

    assert app.open(file.write(tmp_path / "offset.fbx"))
    loaded = named(app)
    assert loaded["quad"].get_vertex_positions()[2] == [1, 1, 7]
    assert loaded["below"].world_matrix().is_close(Matrix4(), 1e-9)


# ----------------------------------------------------------------------------------------------------------------------
def test_a_texture_is_found_beside_the_file(app, tmp_path):
    """
    A texture whose full path is wrong is found from its relative one.

    """
    (tmp_path / "textures").mkdir()
    (tmp_path / "textures" / "skin.png").write_bytes(b"")

    file = SdkFile()
    node = file.mesh("quad", QUAD_POSITIONS, QUAD_FACES)
    material = fbx.FbxSurfacePhong.Create(file.scene, "skin")
    texture = fbx.FbxFileTexture.Create(file.scene, "")
    texture.SetFileName(str(tmp_path / "textures" / "skin.png"))
    material.Diffuse.ConnectSrcObject(texture)
    node.AddMaterial(material)
    file.write(tmp_path / "textured.fbx")

    moved = tmp_path / "moved"
    moved.mkdir()
    os.rename(tmp_path / "textures", moved / "textures")
    os.rename(tmp_path / "textured.fbx", moved / "textured.fbx")
    assert app.open(str(moved / "textured.fbx"))
    filepath = named(app)["skin"].diffuse_texture().filepath()
    assert os.path.samefile(filepath, moved / "textures" / "skin.png")


# -- Exporting
# ----------------------------------------------------------------------------------------------------------------------
def test_exporting_some_items_adds_what_they_need(app, character, tmp_path):
    """
    A mesh is written with its bones and the group they are in, and a bone with
    only what is above it.

    """
    mesh, bones = character["mesh"], character["bones"]
    extra = app.scene().add_item("bone")
    extra.set_name("extra")

    path = str(tmp_path / "selected.fbx")
    assert app.save(path, save_only=[mesh])
    assert app.save(str(tmp_path / "bone.fbx"), save_only=[bones[1]])
    assert app.open(path)
    assert {"group", "body", "bone_0", "bone_1", "bone_2"} <= set(named(app))
    assert "extra" not in named(app)
    assert app.open(str(tmp_path / "bone.fbx"))
    assert set(named(app)) == {"transform_stack", "group", "bone_0", "bone_1"}


# ----------------------------------------------------------------------------------------------------------------------
def test_an_export_which_fails_leaves_the_old_file(app, character, tmp_path):
    """
    Nothing to export, two skins on a mesh, or a folder which does not exist all
    stop the export, leaving what was there and nothing else.

    """
    path = tmp_path / "old.fbx"
    path.write_bytes(b"old")
    messages = []
    app.translator_messages.connect(messages.extend)

    assert not app.save(str(path), save_only=[])
    assert "nothing to export" in messages[-1]

    character["skin"].parent().create_deformer("skin")
    assert not app.save(str(path))
    assert "2 skins" in messages[-1]

    assert not app.save(str(tmp_path / "missing" / "a.fbx"), save_only=[character["bones"][0]])
    assert path.read_bytes() == b"old"
    assert os.listdir(tmp_path) == ["old.fbx"]


# ----------------------------------------------------------------------------------------------------------------------
def test_an_empty_material_slot_stays_empty(app, tmp_path):
    """
    Faces using a slot with no material do not get another slot's material.

    """
    mesh = app.scene().add_item("mesh")
    mesh.set_name("quads")
    mesh.set_faces([*QUAD_POSITIONS, (2, 0, 0), (2, 1, 0)], [(0, 1, 2, 3), (1, 4, 5, 2)], [0, 1])
    mesh.add_material(None)
    mesh.add_material(app.scene().add_item("material"))

    path = str(tmp_path / "slots.fbx")
    assert app.save(path)
    assert app.open(path)
    mesh = named(app)["quads"]
    materials = [
        mesh.materials()[mesh.get_face_material(face_id)]
        for face_id in range(2)
    ]
    assert materials[0] is None
    assert materials[1].has_trait("material")

    # -- No normals were set, so none are made up
    assert mesh.get_corner_normal(0) is None


# ----------------------------------------------------------------------------------------------------------------------
def test_what_an_fbx_cannot_hold_is_said(app, character, tmp_path):
    """
    A bind pose skewed by an uneven scale, and transform layers, each give a
    message.

    """
    messages = []
    app.translator_messages.connect(messages.extend)
    path = str(tmp_path / "skewed.fbx")
    assert app.save(path)
    assert not messages

    character["bones"][0].set_scale([1, 3, 1])
    character["skin"].rebind()
    character["bones"][2].add_layer("pose")
    character["bones"][2].set_position([1, 0, 0], layer_name="pose")
    assert app.save(path)
    assert any("uneven scale" in message for message in messages)
    assert any("transform layers" in message and "bone_2" in message for message in messages)

    # -- It still opens undeformed
    assert app.open(path)
    np.testing.assert_allclose(named(app)["body"].get_deformed_positions(), box_data().positions, atol=1e-5)


# -- Blendshapes
# ----------------------------------------------------------------------------------------------------------------------
def raised(height):
    """
    Gives the quad with its third vertex raised.

    """
    return [(0, 0, 0), (1, 0, 0), (1, 1, height), (0, 1, 0)]


# ----------------------------------------------------------------------------------------------------------------------
def test_reading_blendshapes(app, tmp_path):
    """
    Each channel is a target with its amount and in-betweens, evaluated before the
    skin. The name of the blendshape which Maya puts in front is taken off, and
    other dots are kept.

    """
    file = SdkFile()
    bone = file.bone("bone")
    mesh = file.mesh("quad", QUAD_POSITIONS, QUAD_FACES)

    # -- The skin is first in the file, which makes no difference
    file.bind(mesh, [bone])
    file.blendshape(
        mesh,
        "blendShape1",
        [
            ("blendShape1.smile", 25.0, [(50.0, raised(1)), (100.0, raised(5))]),
            ("frown.001", 0.0, [(100.0, raised(-1))]),
            ("frown.001", 0.0, [(100.0, raised(-2))]),
        ],
    )
    messages = []
    app.translator_messages.connect(messages.extend)
    assert app.open(file.write(tmp_path / "face.fbx"))
    assert not any("blend" in message for message in messages)

    mesh = named(app)["quad"]
    blendshape, skin = mesh.children()[0].deformers()
    assert skin.has_trait("skin") and blendshape.name() == "quad_blendshape"
    assert blendshape.targets() == ["smile", "frown.001", "frown.0011"]
    assert blendshape.get_target_full_amounts("smile") == [0.5, 1.0]
    assert blendshape.get_target_amount("smile") == 0.25
    np.testing.assert_allclose(mesh.get_deformed_positions(), raised(0.5), atol=1e-6)
    blendshape.set_target_amount("smile", 0.75)
    np.testing.assert_allclose(mesh.get_deformed_positions(), raised(3), atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_a_blendshape_follows_the_units_and_the_offset(app, tmp_path):
    """
    The offsets are turned and enlarged along with the vertices.

    """
    file = SdkFile()
    file.settings.SetSystemUnit(fbx.FbxSystemUnit.m)
    mesh = file.mesh("quad", QUAD_POSITIONS, QUAD_FACES)
    pivot_set = fbx.FbxNode.EPivotSet.eSourcePivot
    mesh.SetGeometricTranslation(pivot_set, fbx.FbxVector4(0, 0, 7))
    mesh.SetGeometricRotation(pivot_set, fbx.FbxVector4(90, 0, 0))
    file.blendshape(mesh, "face", [("smile", 100.0, [(100.0, raised(1))])])

    assert app.open(file.write(tmp_path / "metres.fbx"))
    mesh = named(app)["quad"]
    difference = np.array(mesh.get_deformed_positions()) - mesh.get_vertex_positions()
    np.testing.assert_allclose(difference, [[0, 0, 0], [0, 0, 0], [0, -100, 0], [0, 0, 0]], atol=1e-4)


# ----------------------------------------------------------------------------------------------------------------------
def test_a_shape_which_does_not_fit_is_left_out(app, tmp_path):
    """
    There is a message with its name, and the others are still read.

    """
    file = SdkFile()
    mesh = file.mesh("quad", QUAD_POSITIONS, QUAD_FACES)
    file.blendshape(
        mesh,
        "face",
        [("good", 0.0, [(100.0, raised(1))]), ("empty", 0.0, []), ("never", 0.0, [(0.0, raised(1))])],
    )
    messages = []
    app.translator_messages.connect(messages.extend)
    assert app.open(file.write(tmp_path / "misfit.fbx"))
    blendshape, = app.scene().items_with_traits("blendshape")
    assert blendshape.targets() == ["good"]
    assert any("empty, never" in message for message in messages)


# ----------------------------------------------------------------------------------------------------------------------
def test_blendshapes_round_trip(app, character, tmp_path):
    """
    The targets come back with their in-betweens and amounts, before the skin, and
    a posed mesh deforms the same.

    """
    mesh, stack = character["mesh"], character["skin"].parent()
    blendshape = stack.create_deformer("blendshape")
    blendshape.set_name("face")
    stack.set_deformer_index(blendshape, 0)
    offsets = np.random.default_rng(2).random((3, 16, 3))
    blendshape.add_target("smile", offsets[:2], full_amounts=(0.4, 1.0), amount=0.6)
    blendshape.add_target("blink", offsets[2], amount=-0.25)
    blendshape.add_target("both ways", offsets[:2], full_amounts=(-1.0, 1.0), amount=-0.5)

    messages = []
    app.translator_messages.connect(messages.extend)
    path = str(tmp_path / "face.fbx")
    assert app.save(path)
    assert app.open(path)
    assert not messages

    loaded = named(app)
    opened, skin = loaded["body"].children()[0].deformers()
    assert skin.has_trait("skin")
    assert opened.targets() == ["smile", "blink", "both ways"]
    for target_name in opened.targets():
        assert opened.get_target_amount(target_name) == pytest.approx(blendshape.get_target_amount(target_name))
        assert opened.get_target_full_amounts(target_name) == pytest.approx(
            blendshape.get_target_full_amounts(target_name),
        )
        np.testing.assert_allclose(
            opened.target_offsets_array(target_name, vertex_count=16),
            blendshape.target_offsets_array(target_name, vertex_count=16),
            atol=1e-6,
        )
    np.testing.assert_allclose(loaded["body"].get_vertex_positions(), box_data().positions)

    for bone in (character["bones"][1], loaded["bone_1"]):
        bone.set_matrix(bone.matrix() @ Matrix4.compose([0, 0.2, 0], Matrix3.from_euler([20, 0, 40])))
    np.testing.assert_allclose(
        loaded["body"].get_deformed_positions(),
        mesh.get_deformed_positions(),
        atol=1e-5,
    )


# ----------------------------------------------------------------------------------------------------------------------
def test_what_is_said_about_the_other_deformers(app, character, tmp_path):
    """
    A blendshape after the skin is written but will not deform the same. Another
    kind of deformer is not written.

    """
    messages = []
    app.translator_messages.connect(messages.extend)
    stack = character["skin"].parent()
    blendshape = stack.create_deformer("blendshape")
    blendshape.add_target("smile", np.ones((16, 3)))
    path = str(tmp_path / "order.fbx")
    assert app.save(path)
    assert len(messages) == 1 and "after its skin" in messages[0]

    stack.set_deformer_index(blendshape, 0)
    messages.clear()
    stack.add_deformer(app.scene().add_item("deformer"))
    assert app.save(path)
    assert len(messages) == 1 and "not its other deformers" in messages[0]


# -- The App
# ----------------------------------------------------------------------------------------------------------------------
def test_exporting_does_not_count_as_saving(app, character, tmp_path):
    """
    The scene stays unsaved and keeps its own file.

    """
    assert app.save(str(tmp_path / "a.sa"))
    character["bones"][0].set_position([1, 0, 0])
    assert app.save(str(tmp_path / "a.fbx"))
    assert app.is_dirty()
    assert app.filepath() == str(tmp_path / "a.sa")

    # -- An FBX is not the scene's own file, so it has none once one is opened
    assert app.open(str(tmp_path / "a.fbx"))
    assert app.filepath() is None
    assert not app.is_dirty()


# ----------------------------------------------------------------------------------------------------------------------
def test_an_import_is_one_undo_step(app, character, tmp_path):
    """
    Everything a file added goes with one undo, and comes back with one redo.

    """
    path = str(tmp_path / "a.fbx")
    assert app.save(path)
    app.new()
    app.scene().add_item("bone")

    assert app.open(path, merge=True)
    count = len(app.scene().all_items())
    assert count > 6
    skinned_alive.undo()
    assert len(app.scene().items_with_traits("transform")) == 1
    skinned_alive.redo()
    assert len(app.scene().all_items()) == count
    np.testing.assert_allclose(named(app)["body"].get_deformed_positions(), box_data().positions, atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_a_broken_file_changes_nothing(app, tmp_path):
    """
    A file which is not an FBX, or is not there, leaves the scene alone.

    """
    broken = tmp_path / "broken.fbx"
    broken.write_text("not an fbx")
    app.scene().add_item("bone")
    scene = app.scene()

    messages = []
    app.translator_messages.connect(messages.extend)
    for path in (str(broken), str(tmp_path / "missing.fbx")):
        assert not app.open(path)
        assert not app.open(path, merge=True)
    assert app.scene() is scene
    assert len(scene.all_items()) == 1
    assert len(messages) == 4

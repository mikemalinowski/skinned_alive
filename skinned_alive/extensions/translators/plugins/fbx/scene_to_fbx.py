"""
Builds an SDK scene from items.

Everything is written at its base layer, and a mesh as its rest shape. The layers of
a skin are combined into one, and blendshapes keep their targets and amounts. It is Y
up and in centimetres, as our scenes are.
"""
import numpy as np
from numpy.typing import NDArray

import skinned_alive
from skinned_alive.lib import MeshData, vector
from skinned_alive.lib.types.mesh import face_normals

from . import convert
from .sdk import FbxFileError, fbx


# ----------------------------------------------------------------------------------------------------------------------
class SceneToFbx:
    """
    One export. Make one, and call build once.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, manager: fbx.FbxManager, items: list[skinned_alive.Item]):
        """
        Prepares to export.

        Args:
            manager: The manager to make the SDK scene with.
            items: The items to write. What they need is written as well: the
                items above them, and the bones of any skin.

        """
        self.messages: list[str] = []

        self._items = items
        self._sdk_scene = fbx.FbxScene.Create(manager, "")

        # -- What has been made for each item
        self._nodes: dict[skinned_alive.Item, fbx.FbxNode] = {}
        self._materials: dict[skinned_alive.Item, fbx.FbxSurfacePhong] = {}

    # ------------------------------------------------------------------------------------------------------------------
    def build(self) -> fbx.FbxScene:
        """
        Makes the SDK scene.

        Returns:
            The SDK scene. An FbxFileError is raised if there is nothing to write
            or something which cannot be.

        """
        items = self._needed_items()
        if not items:
            raise FbxFileError("There is nothing to export, as only bones, transforms and meshes can be")

        # -- Check before doing any work
        skins = {
            item: self._skin(mesh=item)
            for item in items
            if item.has_trait("mesh")
        }

        settings = self._sdk_scene.GetGlobalSettings()
        settings.SetAxisSystem(fbx.FbxAxisSystem.MayaYUp)
        settings.SetSystemUnit(fbx.FbxSystemUnit.cm)

        for item in items:
            self._build_node(item=item)

        for mesh, skin in skins.items():
            self._build_mesh(item=mesh)
            self._build_blendshapes(mesh=mesh)
            if skin is not None:
                self._build_skin(mesh=mesh, skin=skin)

        self._add_summary_messages(items=items)
        return self._sdk_scene

    # -- Choosing items
    # ------------------------------------------------------------------------------------------------------------------
    def _needed_items(self) -> list[skinned_alive.Item]:
        """
        Finds every item which has to be written for the given ones to be
        right.

        Returns:
            The items which have a transform, with every parent before its
            children.

        """
        # -- A dict rather than a set, to keep the order
        needed = {}
        waiting = list(reversed(self._items))
        while waiting:
            branch = _with_parents(item=waiting.pop())
            for item in branch:
                if item in needed or not item.has_trait("transform"):
                    continue
                needed[item] = None

                if item.has_trait("mesh"):
                    waiting.extend(
                        bone
                        for skin in self._skins(mesh=item)
                        for bone in reversed(skin.bones())
                        if bone is not None
                    )
        return list(needed)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _deformers(mesh: skinned_alive.Item) -> list[skinned_alive.Item]:
        """
        Gives every deformer of a mesh.

        Args:
            mesh: The mesh item.

        Returns:
            The deformers, in the order they are evaluated.

        """
        return [
            deformer
            for child in mesh.children()
            if child.has_trait("deformer_stack")
            for deformer in child.deformers()
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def _skins(self, mesh: skinned_alive.Item) -> list[skinned_alive.Item]:
        """
        Gives the skins of a mesh.

        Args:
            mesh: The mesh item.

        Returns:
            Those of its deformers which are skins.

        """
        return [
            deformer
            for deformer in self._deformers(mesh=mesh)
            if deformer.has_trait("skin")
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def _blendshapes(self, mesh: skinned_alive.Item) -> list[skinned_alive.Item]:
        """
        Gives the blendshapes of a mesh.

        Args:
            mesh: The mesh item.

        Returns:
            Those of its deformers which are blendshapes.

        """
        return [
            deformer
            for deformer in self._deformers(mesh=mesh)
            if deformer.has_trait("blendshape")
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def _skin(self, mesh: skinned_alive.Item) -> skinned_alive.Item | None:
        """
        Gives the one skin of a mesh, with a message for any deformers which are
        not written, or not in the same order.

        Args:
            mesh: The mesh item.

        Returns:
            The skin, or None. An FbxFileError is raised if there are several, as
            one after the other they cannot be written as a single skin.

        """
        skins = self._skins(mesh=mesh)
        if len(skins) > 1:
            raise FbxFileError(f"{convert.name_of(item=mesh)} has {len(skins)} skins, and only one can be exported")

        blendshapes = self._blendshapes(mesh=mesh)
        if len(self._deformers(mesh=mesh)) > len(skins) + len(blendshapes):
            self.messages.append(
                f"{convert.name_of(item=mesh)}: only its skin and blendshapes were written, not its other deformers",
            )

        # -- Other applications evaluate an FBX this way round, whatever it says
        is_after_skin = any(
            blendshape.skins_evaluated_before()
            for blendshape in blendshapes
        )
        if is_after_skin:
            self.messages.append(
                f"{convert.name_of(item=mesh)}: a blendshape comes after its skin, but in an FBX it comes before, "
                f"so the mesh may not deform the same",
            )
        return skins[0] if skins else None

    # -- Nodes
    # ------------------------------------------------------------------------------------------------------------------
    def _build_node(self, item: skinned_alive.Item) -> None:
        """
        Makes the node of an item, at its base layer and below that of its
        parent.

        Args:
            item: The item, whose parent must already have its node.

        """
        node = fbx.FbxNode.Create(self._sdk_scene, convert.name_of(item=item))
        self._nodes[item] = node

        # -- The scale of a parent applies to the whole of its children, which is
        # -- not the default
        node.SetTransformationInheritType(fbx.FbxTransform.EInheritType.eInheritRSrs)

        # -- The order is only used once rotation is active
        node.SetRotationActive(True)
        node.SetRotationOrder(
            fbx.FbxNode.EPivotSet.eSourcePivot,
            convert.ROTATION_ORDERS[item.get_rotation_order(layer_name="base")],
        )
        node.LclTranslation.Set(fbx.FbxDouble3(*item.get_position(layer_name="base")))
        node.LclRotation.Set(fbx.FbxDouble3(*item.get_euler_rotation(layer_name="base")))
        node.LclScaling.Set(fbx.FbxDouble3(*item.get_scale(layer_name="base")))
        node.SetVisibility(item.visibility())

        if item.has_trait("bone") and not item.has_trait("mesh"):
            skeleton = fbx.FbxSkeleton.Create(self._sdk_scene, "")
            skeleton.SetSkeletonType(fbx.FbxSkeleton.EType.eLimbNode)
            node.SetNodeAttribute(skeleton)

        # -- An item is only moved by a parent which has a transform
        parent_node = self._nodes.get(item.parent()) or self._sdk_scene.GetRootNode()
        parent_node.AddChild(node)

    # -- Meshes
    # ------------------------------------------------------------------------------------------------------------------
    def _build_mesh(self, item: skinned_alive.Item) -> None:
        """
        Gives the node of a mesh its shape, normals, uvs and materials.

        Args:
            item: The mesh item.

        """
        data = item.get_mesh_data()
        mesh = fbx.FbxMesh.Create(self._sdk_scene, convert.name_of(item=item))

        mesh.InitControlPoints(len(data.positions))
        for vertex_id, position in enumerate(data.positions.tolist()):
            mesh.SetControlPointAt(fbx.FbxVector4(*position), vertex_id)

        corner_vertices = data.face_vertex_indices.tolist()
        for offset, count in zip(data.face_offsets.tolist(), data.face_vertex_counts.tolist()):
            mesh.BeginPolygon()
            for vertex_id in corner_vertices[offset:offset + count]:
                mesh.AddPolygon(vertex_id)
            mesh.EndPolygon()

        self._add_normals(mesh=mesh, data=data)
        for name, uvs in data.uv_sets.items():
            self._add_uv_set(mesh=mesh, name=name, uvs=uvs)

        self._nodes[item].SetNodeAttribute(mesh)
        self._add_materials(item=item, mesh=mesh, slots=data.face_material_indices)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _add_normals(mesh: fbx.FbxMesh, data: MeshData) -> None:
        """
        Writes a normal for every corner, unless none are set.

        Args:
            mesh: The SDK mesh.
            data: The mesh data.

        """
        unset = np.isnan(data.corner_normals).any(axis=1)
        if unset.all():
            return

        # -- Every corner must have one, so any which are not set use the face
        normals = data.corner_normals
        if unset.any():
            corner_faces = np.repeat(np.arange(len(data.face_vertex_counts)), data.face_vertex_counts)
            flat_normals = face_normals(mesh_data=data, positions=data.positions)
            normals[unset] = flat_normals[corner_faces[unset]]

        element = mesh.CreateElementNormal()
        element.SetMappingMode(fbx.FbxLayerElement.EMappingMode.eByPolygonVertex)
        element.SetReferenceMode(fbx.FbxLayerElement.EReferenceMode.eDirect)
        values = element.GetDirectArray()
        for normal in vector.normalised(vectors=normals).tolist():
            values.Add(fbx.FbxVector4(*normal))

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _add_uv_set(mesh: fbx.FbxMesh, name: str, uvs: NDArray[np.float64]) -> None:
        """
        Writes a uv set. Corners with the same uv share it, which is how other
        applications know that they are joined.

        Args:
            mesh: The SDK mesh.
            name: The name of the set.
            uvs: The uv of each corner, NaN where it is not set.

        """
        element = mesh.CreateElementUV(name)
        element.SetMappingMode(fbx.FbxLayerElement.EMappingMode.eByPolygonVertex)
        element.SetReferenceMode(fbx.FbxLayerElement.EReferenceMode.eIndexToDirect)

        is_set = ~np.isnan(uvs).any(axis=1)
        distinct_uvs, indices = np.unique(uvs[is_set], axis=0, return_inverse=True)

        values = element.GetDirectArray()
        for uv in distinct_uvs.tolist():
            values.Add(fbx.FbxVector2(*uv))

        # -- A corner with no uv has an index of -1
        corner_indices = np.full(len(uvs), -1, dtype=np.int64)
        corner_indices[is_set] = indices.reshape(-1)
        lookup = element.GetIndexArray()
        for index in corner_indices.tolist():
            lookup.Add(index)

    # -- Materials
    # ------------------------------------------------------------------------------------------------------------------
    def _add_materials(self, item: skinned_alive.Item, mesh: fbx.FbxMesh, slots: NDArray[np.int32]) -> None:
        """
        Gives the node of a mesh its materials, and says which each face uses.

        Args:
            item: The mesh item.
            mesh: The SDK mesh.
            slots: The material slot of each face.

        """
        node = self._nodes[item]
        node_indices = []
        for material in item.materials():
            # -- An empty slot has no material to point at
            if material is None:
                node_indices.append(-1)
                continue
            node_indices.append(self._material_index(node=node, sdk_material=self._material(item=material)))

        if not node.GetMaterialCount():
            return

        # -- Adding a material to the node has given the mesh one of these. Making
        # -- another can put it second, where nothing would look for it.
        element = mesh.GetElementMaterial(0) or mesh.CreateElementMaterial()
        element.SetMappingMode(fbx.FbxLayerElement.EMappingMode.eByPolygon)
        element.SetReferenceMode(fbx.FbxLayerElement.EReferenceMode.eIndexToDirect)
        indices = element.GetIndexArray()
        indices.Clear()
        for slot in slots.tolist():
            indices.Add(node_indices[slot] if slot < len(node_indices) else -1)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _material_index(node: fbx.FbxNode, sdk_material: fbx.FbxSurfacePhong) -> int:
        """
        Gives the index of a material on a node, adding it if it is not there.

        Args:
            node: The node.
            sdk_material: The SDK material.

        Returns:
            The index.

        """
        for index in range(node.GetMaterialCount()):
            if node.GetMaterial(index).GetUniqueID() == sdk_material.GetUniqueID():
                return index
        return node.AddMaterial(sdk_material)

    # ------------------------------------------------------------------------------------------------------------------
    def _material(self, item: skinned_alive.Item) -> fbx.FbxSurfacePhong:
        """
        Gives the SDK material of an item, making it the first time.

        Args:
            item: The material item.

        Returns:
            The SDK material.

        """
        if item in self._materials:
            return self._materials[item]

        name = convert.name_of(item=item)
        sdk_material = fbx.FbxSurfacePhong.Create(self._sdk_scene, name)
        self._materials[item] = sdk_material

        for label, texture, sdk_property in (
            ("diffuse", item.diffuse_texture(), sdk_material.Diffuse),
            ("normal", item.normal_texture(), sdk_material.NormalMap),
            ("specular", item.specular_texture(), sdk_material.Specular),
        ):
            if not texture.filepath():
                continue
            sdk_texture = fbx.FbxFileTexture.Create(self._sdk_scene, f"{name}_{label}")
            sdk_texture.SetFileName(texture.filepath())
            sdk_property.ConnectSrcObject(sdk_texture)
        return sdk_material

    # -- Blendshapes
    # ------------------------------------------------------------------------------------------------------------------
    def _build_blendshapes(self, mesh: skinned_alive.Item) -> None:
        """
        Gives an SDK mesh its blendshapes, with a channel for each target.

        Args:
            mesh: The mesh item.

        """
        sdk_mesh = self._nodes[mesh].GetMesh()
        rest_positions = mesh.get_mesh_data().positions
        for blendshape in self._blendshapes(mesh=mesh):
            if not blendshape.targets():
                continue

            name = blendshape.name() or f"{convert.name_of(item=mesh)}_blendshape"
            sdk_blendshape = fbx.FbxBlendShape.Create(self._sdk_scene, name)
            for target_name in blendshape.targets():
                sdk_blendshape.AddBlendShapeChannel(
                    self._channel(
                        blendshape=blendshape,
                        target_name=target_name,
                        rest_positions=rest_positions,
                    ),
                )
            sdk_mesh.AddDeformer(sdk_blendshape)

    # ------------------------------------------------------------------------------------------------------------------
    def _channel(
        self,
        blendshape: skinned_alive.Item,
        target_name: str,
        rest_positions: NDArray[np.float64],
    ) -> fbx.FbxBlendShapeChannel:
        """
        Makes the channel of a target, with a shape for each in-between.

        Args:
            blendshape: The blendshape item.
            target_name: The name of the target.
            rest_positions: The positions of the mesh.

        Returns:
            The channel, which is not in an SDK blendshape yet.

        """
        channel = fbx.FbxBlendShapeChannel.Create(self._sdk_scene, target_name)
        full_amounts = blendshape.get_target_full_amounts(target_name=target_name)
        offsets = blendshape.target_offsets_array(
            target_name=target_name,
            vertex_count=len(rest_positions),
        )
        for full_amount, shape_offsets in zip(full_amounts, offsets):
            # -- The last shape has the name of the target, which is what other
            # -- applications call it
            shape_name = target_name if full_amount == full_amounts[-1] else f"{target_name}_{full_amount:g}"
            shape = fbx.FbxShape.Create(self._sdk_scene, shape_name)
            shape.InitControlPoints(len(rest_positions))
            for vertex_id, position in enumerate((rest_positions + shape_offsets).tolist()):
                shape.SetControlPointAt(fbx.FbxVector4(*position), vertex_id)

            # -- The file has percentages
            channel.AddTargetShape(shape, full_amount * 100.0)
        channel.DeformPercent.Set(blendshape.get_target_amount(target_name=target_name) * 100.0)
        return channel

    # -- Skins
    # ------------------------------------------------------------------------------------------------------------------
    def _build_skin(self, mesh: skinned_alive.Item, skin: skinned_alive.Item) -> None:
        """
        Gives an SDK mesh its skin, with a cluster for each bone.

        Args:
            mesh: The mesh item.
            skin: The skin item.

        """
        # -- Where the mesh was when it was bound can be anywhere, as long as the
        # -- bones are relative to it, so use where it is
        mesh_world, mesh_is_exact = convert.matrix_to_sdk(matrix=mesh.base_world_matrix())
        mesh_matrix = convert.matrix_from_sdk(matrix=mesh_world)
        inexact = [] if mesh_is_exact else [convert.name_of(item=mesh)]

        # -- The skin may not have weights for every vertex, or may have some left
        # -- over from when there were more
        weights = skin.resolved_weights_array()[:mesh.vertex_count()]

        sdk_skin = fbx.FbxSkin.Create(self._sdk_scene, convert.name_of(item=mesh) + "_skin")
        sdk_skin.SetSkinningType(fbx.FbxSkin.EType.eLinear)

        for column, (bone, bind_matrix) in enumerate(zip(skin.bones(), skin.bind_matrices())):
            if bone is None:
                continue

            cluster = fbx.FbxCluster.Create(self._sdk_scene, convert.name_of(item=bone))
            cluster.SetLink(self._nodes[bone])
            cluster.SetLinkMode(fbx.FbxCluster.ELinkMode.eTotalOne)

            bone_world, is_exact = convert.matrix_to_sdk(matrix=mesh_matrix @ bind_matrix.inverse())
            cluster.SetTransformMatrix(mesh_world)
            cluster.SetTransformLinkMatrix(bone_world)
            if not is_exact:
                inexact.append(convert.name_of(item=bone))

            # -- A bone with no weights is still written, to stay in the skin
            vertices = np.flatnonzero(weights[:, column] > 0.0)
            for vertex_id, weight in zip(vertices.tolist(), weights[vertices, column].tolist()):
                cluster.AddControlPointIndex(vertex_id, weight)
            sdk_skin.AddCluster(cluster)

        self._nodes[mesh].GetMesh().AddDeformer(sdk_skin)
        if inexact:
            self.messages.append(
                f"{convert.name_of(item=mesh)}: an uneven scale skews the bind pose of "
                f"{convert.listed(names=inexact)}, which an FBX cannot hold, so the mesh may not deform the same",
            )

    # -- Messages
    # ------------------------------------------------------------------------------------------------------------------
    def _add_summary_messages(self, items: list[skinned_alive.Item]) -> None:
        """
        Adds the messages which are about the whole file.

        Args:
            items: The items which were written.

        """
        layered = [
            convert.name_of(item=item)
            for item in items
            if item.local_matrix() != item.matrix(layer_name="base")
        ]
        if layered:
            self.messages.append(
                f"Written at the base layer, without the transform layers above it: {convert.listed(names=layered)}",
            )


# ----------------------------------------------------------------------------------------------------------------------
def _with_parents(item: skinned_alive.Item) -> list[skinned_alive.Item]:
    """
    Gives an item and everything above it.

    Args:
        item: The item.

    Returns:
        The items from the top down, ending with the given one.

    """
    branch = []
    while item is not None:
        branch.append(item)
        item = item.parent() if item.has_trait("hierarchical") else None
    return branch[::-1]

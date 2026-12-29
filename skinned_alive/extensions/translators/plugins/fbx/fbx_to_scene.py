"""
Builds items from an SDK scene.

Nodes are made from the top down, each with a base layer which is its bind pose if
a skin uses it, and its place in the file if not. The skins are bound afterwards,
as their bones have to exist first. The blendshapes of a mesh are made before its
skins, as that is the order an FBX is evaluated in.
"""
import os
from typing import Any

import numpy as np
from numpy.typing import NDArray

import skinned_alive
from skinned_alive.lib import Matrix4, MeshData

from . import convert
from .sdk import fbx

# -- What a node can be and still be imported for its own sake. Anything else, such
# -- as a camera, is only imported if there is something to keep below it.
KEPT_ATTRIBUTES = (
    fbx.FbxNodeAttribute.EType.eNull,
    fbx.FbxNodeAttribute.EType.eSkeleton,
    fbx.FbxNodeAttribute.EType.eMesh,
    fbx.FbxNodeAttribute.EType.eMarker,
    fbx.FbxNodeAttribute.EType.eLODGroup,
)

# -- What to call the others in a message
LEFT_OUT_ATTRIBUTES = {
    fbx.FbxNodeAttribute.EType.eCamera: "cameras",
    fbx.FbxNodeAttribute.EType.eCameraStereo: "cameras",
    fbx.FbxNodeAttribute.EType.eCameraSwitcher: "cameras",
    fbx.FbxNodeAttribute.EType.eLight: "lights",
    fbx.FbxNodeAttribute.EType.eNurbs: "nurbs",
    fbx.FbxNodeAttribute.EType.eNurbsCurve: "nurbs",
    fbx.FbxNodeAttribute.EType.eNurbsSurface: "nurbs",
}

# -- The properties of an FBX material which may hold each of our textures, the
# -- first with a texture being used
TEXTURE_PROPERTIES = {
    "diffuse": ("DiffuseColor", "Maya|baseColor", "Maya|TEX_color_map"),
    "normal": ("NormalMap", "Bump", "Maya|normalCamera", "Maya|TEX_normal_map"),
    "specular": ("SpecularColor", "SpecularFactor", "Maya|specularColor"),
}


# ----------------------------------------------------------------------------------------------------------------------
class FbxToScene:
    """
    One import. Make one, and call build once.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, sdk_scene: fbx.FbxScene, scene: skinned_alive.Scene, folder: str):
        """
        Prepares to import. Nothing is added to the scene until build.

        Args:
            sdk_scene: The SDK scene, which is turned to Y up.
            scene: The scene to add items to.
            folder: The folder the file is in, for finding textures.

        """
        self.messages: list[str] = []

        self._sdk_scene = sdk_scene
        self._scene = scene
        self._folder = folder

        # -- This turns the nodes at the top, and leaves the local axes of
        # -- everything below them alone. The SDK can convert the unit too, but it
        # -- does so by scaling the nodes at the top, so we do that ourselves.
        fbx.FbxAxisSystem.MayaYUp.ConvertScene(sdk_scene)
        self._centimetres = sdk_scene.GetGlobalSettings().GetSystemUnit().GetScaleFactor()

        self._taken_names = {
            item.name()
            for item in scene.all_items()
        }
        self._renamed: list[str] = []

        # -- The ids of the nodes which a skin uses as a bone
        self._link_ids: set[int] = set()

        # -- The world matrix each bone and skinned mesh was bound at, by the id
        # -- of its node. When skins differ this is from the first.
        self._bind_worlds: dict[int, Matrix4] = {}

        # -- What has been made, by the id of the node or material
        self._items: dict[int, skinned_alive.Item] = {}
        self._materials: dict[int, skinned_alive.Item] = {}

        # -- The nodes which are not where the file has them, as they were put at
        # -- their bind pose or are below one which was
        self._moved: set[int] = set()

        self._left_out: set[str] = set()

    # ------------------------------------------------------------------------------------------------------------------
    def build(self) -> None:
        """
        Adds everything in the file to the scene.

        """
        nodes = self._kept_nodes()
        self._read_bind_pose(nodes=nodes)

        for node in nodes:
            self._build_node(node=node)

        for node in nodes:
            if node.GetMesh() is not None:
                self._build_blendshapes(node=node)
                self._build_skins(node=node)

        self._add_summary_messages()

    # -- Choosing nodes
    # ------------------------------------------------------------------------------------------------------------------
    def _kept_nodes(self) -> list[fbx.FbxNode]:
        """
        Finds the nodes to import, noting what the others were.

        Returns:
            The nodes, with every parent before its children.

        """
        nodes = []
        waiting = [self._sdk_scene.GetRootNode()]
        while waiting:
            node = waiting.pop()
            nodes.append(node)

            # -- Backwards, as the last one added is the next to be taken
            waiting.extend(
                node.GetChild(index)
                for index in reversed(range(node.GetChildCount()))
            )

        # -- The root is the world, not something in it
        nodes = nodes[1:]

        # -- Whatever a skin uses as a bone is needed, even if it is a camera
        self._link_ids = {
            cluster.GetLink().GetUniqueID()
            for node in nodes
            for cluster in self._clusters(mesh=node.GetMesh())
        }

        # -- From the bottom up, so that a node is known to have something to keep
        # -- below it by the time it is reached
        kept_ids = set()
        for node in reversed(nodes):
            attribute = node.GetNodeAttribute()
            attribute_type = attribute.GetAttributeType() if attribute is not None else None
            if attribute_type is None or attribute_type in KEPT_ATTRIBUTES:
                kept_ids.add(node.GetUniqueID())
            elif node.GetUniqueID() in self._link_ids:
                kept_ids.add(node.GetUniqueID())
            else:
                self._left_out.add(LEFT_OUT_ATTRIBUTES.get(attribute_type, "other objects"))

            if node.GetUniqueID() in kept_ids:
                kept_ids.add(node.GetParent().GetUniqueID())

        return [
            node
            for node in nodes
            if node.GetUniqueID() in kept_ids
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def _read_bind_pose(self, nodes: list[fbx.FbxNode]) -> None:
        """
        Notes where every bone and skinned mesh was when it was bound.

        Args:
            nodes: The nodes being imported.

        """
        for node in nodes:
            for cluster in self._clusters(mesh=node.GetMesh()):
                link_id = cluster.GetLink().GetUniqueID()
                mesh_world, bone_world = self._cluster_worlds(cluster=cluster)
                self._bind_worlds.setdefault(link_id, bone_world)
                self._bind_worlds.setdefault(node.GetUniqueID(), mesh_world)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _skins(mesh: fbx.FbxMesh | None) -> list[fbx.FbxSkin]:
        """
        Gives the skins of a mesh.

        Args:
            mesh: The mesh, or None.

        Returns:
            Its skins, in the order they deform it.

        """
        if mesh is None:
            return []
        skin_type = fbx.FbxDeformer.EDeformerType.eSkin
        return [
            mesh.GetDeformer(index, skin_type)
            for index in range(mesh.GetDeformerCount(skin_type))
        ]

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def _clusters(cls, mesh: fbx.FbxMesh | None, skin: fbx.FbxSkin | None = None) -> list[fbx.FbxCluster]:
        """
        Gives the clusters of a mesh which have a bone.

        Args:
            mesh: The mesh, or None.
            skin: The skin to look in, or None for every skin of the mesh.

        Returns:
            The clusters.

        """
        clusters = [
            each_skin.GetCluster(index)
            for each_skin in ([skin] if skin is not None else cls._skins(mesh=mesh))
            for index in range(each_skin.GetClusterCount())
        ]
        return [
            cluster
            for cluster in clusters
            if cluster.GetLink() is not None
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def _cluster_worlds(self, cluster: fbx.FbxCluster) -> tuple[Matrix4, Matrix4]:
        """
        Gives where a mesh and one of its bones were when they were bound.

        Args:
            cluster: The cluster of the bone.

        Returns:
            A pair of the world matrix of the mesh and that of the bone.

        """
        mesh_world = fbx.FbxAMatrix()
        bone_world = fbx.FbxAMatrix()
        cluster.GetTransformMatrix(mesh_world)
        cluster.GetTransformLinkMatrix(bone_world)
        return (
            convert.matrix_from_sdk(matrix=mesh_world, centimetres=self._centimetres),
            convert.matrix_from_sdk(matrix=bone_world, centimetres=self._centimetres),
        )

    # -- Nodes
    # ------------------------------------------------------------------------------------------------------------------
    def _build_node(self, node: fbx.FbxNode) -> None:
        """
        Makes the item of one node, below that of its parent.

        Args:
            node: The node.

        """
        node_id = node.GetUniqueID()
        mesh = node.GetMesh()
        attribute = node.GetNodeAttribute()
        is_skeleton = attribute is not None and attribute.GetAttributeType() == fbx.FbxNodeAttribute.EType.eSkeleton

        # -- Any node can be used as a bone, a mesh included
        trait_types = []
        if mesh is not None:
            trait_types.append("mesh")
        if is_skeleton or node_id in self._link_ids:
            trait_types.append("bone")

        item = self._scene.add_item(trait_types or ["transform"])
        self._items[node_id] = item
        self._set_name(item=item, name=node.GetName())

        parent = self._items.get(node.GetParent().GetUniqueID())
        if parent is not None:
            parent.add_child(item)

        self._place(node=node, item=item, parent=parent)

        if not node.GetVisibility():
            item.set_visibility(False)

        if mesh is not None:
            self._build_mesh(node=node, item=item)

    # ------------------------------------------------------------------------------------------------------------------
    def _place(self, node: fbx.FbxNode, item: skinned_alive.Item, parent: skinned_alive.Item | None) -> None:
        """
        Sets the base layer of an item, to its bind pose if it has one.

        Args:
            node: The node.
            item: The item made for it.
            parent: The parent of the item, or None.

        """
        node_id = node.GetUniqueID()
        parent_moved = node.GetParent().GetUniqueID() in self._moved

        file_world = convert.matrix_from_sdk(
            matrix=node.EvaluateGlobalTransform(),
            centimetres=self._centimetres,
        )
        bind_world = self._bind_worlds.get(node_id, file_world)
        is_posed = not convert.matrices_match(first=file_world, second=bind_world)

        if node_id in self._bind_worlds and (is_posed or parent_moved):
            parent_world = parent.base_world_matrix() if parent is not None else Matrix4()
            local = parent_world.inverse() @ bind_world
        else:
            local = self._file_local(node=node, file_world=file_world)

        # -- Something which was never bound goes along with its parent
        if is_posed or parent_moved:
            self._moved.add(node_id)

        item.set_rotation_order(convert.rotation_order_from_sdk(node=node), layer_name="base")
        item.set_matrix(local, layer_name="base")

    # ------------------------------------------------------------------------------------------------------------------
    def _file_local(self, node: fbx.FbxNode, file_world: Matrix4) -> Matrix4:
        """
        Gives where the file has a node, relative to its parent.

        Args:
            node: The node.
            file_world: The world matrix of the node in the file.

        Returns:
            The local matrix, which includes any pivots and joint orient.

        """
        # -- This is how our transforms combine as well, so the local matrix can
        # -- be used as it is
        if node.InheritType.Get() == fbx.FbxTransform.EInheritType.eInheritRSrs:
            return convert.matrix_from_sdk(
                matrix=node.EvaluateLocalTransform(),
                centimetres=self._centimetres,
            )

        # -- Other nodes leave out some of the scale of their parent, such as a
        # -- joint in Maya which has segment scale compensate on
        parent_world = convert.matrix_from_sdk(
            matrix=node.GetParent().EvaluateGlobalTransform(),
            centimetres=self._centimetres,
        )
        return parent_world.inverse() @ file_world

    # ------------------------------------------------------------------------------------------------------------------
    def _set_name(self, item: skinned_alive.Item, name: str) -> None:
        """
        Names an item, adding a number if another has the name.

        Args:
            item: The item.
            name: The name in the file, which may be empty.

        """
        if not name:
            return

        unique_name = convert.unique_name(name=name, taken=self._taken_names)
        if unique_name != name:
            self._renamed.append(unique_name)
        item.set_name(unique_name)

    # -- Meshes
    # ------------------------------------------------------------------------------------------------------------------
    def _build_mesh(self, node: fbx.FbxNode, item: skinned_alive.Item) -> None:
        """
        Gives a mesh item its shape, normals, uvs and materials.

        Args:
            node: The node of the mesh.
            item: The mesh item.

        """
        mesh = node.GetMesh()
        self._note_what_is_left_out(mesh=mesh)

        # -- A node can move its shape without moving its children, which we have
        # -- nowhere to keep, so the vertices are moved instead
        offset = self._geometric_offset(node=node)

        data = MeshData()
        positions = convert.rows_from_sdk(vectors=mesh.GetControlPoints(), size=3) * self._centimetres
        data.positions = positions @ offset[:3, :3].T + offset[:3, 3]

        counts = np.array(
            [
                mesh.GetPolygonSize(face_id)
                for face_id in range(mesh.GetPolygonCount())
            ],
            dtype=np.int64,
        )
        corner_vertices = np.array(mesh.GetPolygonVertices() or [], dtype=np.int64)
        corner_faces = np.repeat(np.arange(len(counts)), counts)

        normals = self._corner_values(
            element=mesh.GetElementNormal(0),
            size=3,
            corner_vertices=corner_vertices,
            corner_faces=corner_faces,
        )

        # -- A normal has to stay at a right angle to the surface, which an uneven
        # -- scale would tilt it from
        normals = normals @ np.linalg.inv(offset[:3, :3])
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.divide(normals, lengths, out=np.full_like(normals, np.nan), where=lengths > 1e-12)

        uv_sets = self._uv_sets(
            mesh=mesh,
            corner_vertices=corner_vertices,
            corner_faces=corner_faces,
        )
        face_materials = self._build_materials(
            node=node,
            item=item,
            face_count=len(counts),
        )

        kept_faces = self._usable_faces(
            counts=counts,
            corner_vertices=corner_vertices,
            corner_faces=corner_faces,
            vertex_count=len(positions),
        )
        dropped_count = len(counts) - int(kept_faces.sum())
        if dropped_count:
            self.messages.append(
                f"{convert.name_of(item=item)}: {dropped_count} face(s) were left out, as they have fewer than "
                f"three corners or use a vertex twice",
            )

        kept_corners = kept_faces[corner_faces]
        data.face_vertex_counts = counts[kept_faces]
        data.face_vertex_indices = corner_vertices[kept_corners]
        data.face_material_indices = face_materials[kept_faces]
        data.corner_normals = normals[kept_corners]
        data.uv_sets = {
            name: uvs[kept_corners]
            for name, uvs in uv_sets.items()
        }
        item.set_mesh_data(data)

    # ------------------------------------------------------------------------------------------------------------------
    def _geometric_offset(self, node: fbx.FbxNode) -> NDArray[np.float64]:
        """
        Gives how a node moves its shape, which does not move its children.

        Args:
            node: The node.

        Returns:
            A (4, 4) matrix, in centimetres.

        """
        pivot_set = fbx.FbxNode.EPivotSet.eSourcePivot
        return convert.matrix_from_sdk(
            matrix=fbx.FbxAMatrix(
                node.GetGeometricTranslation(pivot_set),
                node.GetGeometricRotation(pivot_set),
                node.GetGeometricScaling(pivot_set),
            ),
            centimetres=self._centimetres,
        ).raw()

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _usable_faces(
        counts: NDArray[np.int64],
        corner_vertices: NDArray[np.int64],
        corner_faces: NDArray[np.int64],
        vertex_count: int,
    ) -> NDArray[np.bool_]:
        """
        Finds the faces which a mesh item will take.

        Args:
            counts: The number of corners of each face.
            corner_vertices: The vertex of each corner.
            corner_faces: The face of each corner.
            vertex_count: How many vertices there are.

        Returns:
            One bool per face, False for one with fewer than three corners, the
            same vertex twice, or a vertex which does not exist.

        """
        usable = counts >= 3
        usable[corner_faces[(corner_vertices < 0) | (corner_vertices >= vertex_count)]] = False

        # -- In order of face and then vertex, a repeated one is next to itself
        order = np.lexsort((corner_vertices, corner_faces))
        faces, vertices = corner_faces[order], corner_vertices[order]
        repeated = (faces[1:] == faces[:-1]) & (vertices[1:] == vertices[:-1])
        usable[faces[1:][repeated]] = False
        return usable

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _corner_values(
        element: Any,
        size: int,
        corner_vertices: NDArray[np.int64],
        corner_faces: NDArray[np.int64],
    ) -> NDArray[np.float64]:
        """
        Reads normals or uvs, giving one for each corner however the file has
        them.

        Args:
            element: The SDK layer element, or None if there is none.
            size: How many numbers each value has.
            corner_vertices: The vertex of each corner.
            corner_faces: The face of each corner.

        Returns:
            A (corners, size) array, with NaN where there is no value.

        """
        result = MeshData.unset(count=len(corner_vertices), size=size)
        if element is None:
            return result

        # -- What each value belongs to
        mapping = element.GetMappingMode()
        modes = fbx.FbxLayerElement.EMappingMode
        if mapping == modes.eByPolygonVertex:
            indices = np.arange(len(corner_vertices))
        elif mapping == modes.eByControlPoint:
            indices = corner_vertices
        elif mapping == modes.eByPolygon:
            indices = corner_faces
        elif mapping == modes.eAllSame:
            indices = np.zeros(len(corner_vertices), dtype=np.int64)
        else:
            return result

        found = np.ones(len(indices), dtype=bool)
        values = convert.rows_from_sdk(
            vectors=convert.values_of(array=element.GetDirectArray()),
            size=size,
        )

        # -- The values may be looked up through a list of indices
        if element.GetReferenceMode() != fbx.FbxLayerElement.EReferenceMode.eDirect:
            lookup = np.array(convert.values_of(array=element.GetIndexArray()), dtype=np.int64)
            found &= (indices >= 0) & (indices < len(lookup))
            looked_up = np.full(len(indices), -1, dtype=np.int64)
            looked_up[found] = lookup[indices[found]]
            indices = looked_up

        found &= (indices >= 0) & (indices < len(values))
        result[found] = values[indices[found]]
        return result

    # ------------------------------------------------------------------------------------------------------------------
    def _uv_sets(
        self,
        mesh: fbx.FbxMesh,
        corner_vertices: NDArray[np.int64],
        corner_faces: NDArray[np.int64],
    ) -> dict[str, NDArray[np.float64]]:
        """
        Reads every uv set of a mesh.

        Args:
            mesh: The mesh.
            corner_vertices: The vertex of each corner.
            corner_faces: The face of each corner.

        Returns:
            A dict of the name of each set and its uvs, one per corner.

        """
        uv_sets = {}
        taken = set()
        for index in range(mesh.GetElementUVCount()):
            element = mesh.GetElementUV(index)
            name = convert.unique_name(name=element.GetName() or "map1", taken=taken)
            uv_sets[name] = self._corner_values(
                element=element,
                size=2,
                corner_vertices=corner_vertices,
                corner_faces=corner_faces,
            )
        return uv_sets

    # -- Materials
    # ------------------------------------------------------------------------------------------------------------------
    def _build_materials(self, node: fbx.FbxNode, item: skinned_alive.Item, face_count: int) -> NDArray[np.int64]:
        """
        Gives a mesh a slot for each material of its node.

        Args:
            node: The node of the mesh.
            item: The mesh item.
            face_count: How many faces the file has.

        Returns:
            The slot of each face.

        """
        for index in range(node.GetMaterialCount()):
            item.add_material(self._material(sdk_material=node.GetMaterial(index)))

        # -- A mesh can also have some which do not say what they belong to
        mesh = node.GetMesh()
        elements = [
            mesh.GetElementMaterial(index)
            for index in range(mesh.GetElementMaterialCount())
        ]
        element = next(
            (
                element
                for element in elements
                if element.GetMappingMode() != fbx.FbxLayerElement.EMappingMode.eNone
            ),
            None,
        )

        slots = np.zeros(face_count, dtype=np.int64)
        if element is None or not node.GetMaterialCount():
            return slots

        indices = np.array(convert.values_of(array=element.GetIndexArray()), dtype=np.int64)
        if element.GetMappingMode() == fbx.FbxLayerElement.EMappingMode.eByPolygon:
            slots[:len(indices)] = indices[:face_count]
        elif len(indices):
            slots[:] = indices[0]

        # -- A face with no material gets an empty slot, not the first material
        has_none = (slots < 0) | (slots >= node.GetMaterialCount())
        if has_none.any():
            slots[has_none] = item.add_material(None)
        return slots

    # ------------------------------------------------------------------------------------------------------------------
    def _material(self, sdk_material: fbx.FbxSurfaceMaterial) -> skinned_alive.Item | None:
        """
        Gives the item of a material, making it the first time it is used.

        Args:
            sdk_material: The SDK material, which several meshes may share.

        Returns:
            The material item, or None if there is no material.

        """
        if sdk_material is None:
            return None

        material_id = sdk_material.GetUniqueID()
        if material_id in self._materials:
            return self._materials[material_id]

        item = self._scene.add_item("material")
        self._materials[material_id] = item
        self._set_name(item=item, name=sdk_material.GetName())

        item.set_diffuse_texture(self._texture_path(sdk_material=sdk_material, texture="diffuse"))
        item.set_normal_texture(self._texture_path(sdk_material=sdk_material, texture="normal"))
        item.set_specular_texture(self._texture_path(sdk_material=sdk_material, texture="specular"))
        return item

    # ------------------------------------------------------------------------------------------------------------------
    def _texture_path(self, sdk_material: fbx.FbxSurfaceMaterial, texture: str) -> str:
        """
        Finds the file of one of the textures of a material.

        Args:
            sdk_material: The SDK material.
            texture: Which one, a key of TEXTURE_PROPERTIES.

        Returns:
            The path, or an empty string if there is no texture.

        """
        for property_name in TEXTURE_PROPERTIES[texture]:
            sdk_property = sdk_material.FindProperty(property_name)
            if not sdk_property.IsValid():
                continue

            sdk_texture = _file_texture(source=sdk_property)
            if sdk_texture is None:
                continue

            # -- The full path is often from another computer, in which case the
            # -- one relative to the file may still be right
            path = sdk_texture.GetFileName()
            relative = os.path.normpath(os.path.join(self._folder, sdk_texture.GetRelativeFileName()))
            return relative if not os.path.isfile(path) and os.path.isfile(relative) else path
        return ""

    # -- Deformers
    # ------------------------------------------------------------------------------------------------------------------
    def _deformer_stack(self, item: skinned_alive.Item) -> skinned_alive.Item:
        """
        Gives the deformer stack of a mesh, making it the first time.

        Args:
            item: The mesh item.

        Returns:
            The deformer stack item.

        """
        for child in item.children():
            if child.has_trait("deformer_stack"):
                return child

        stack = self._scene.add_item("deformer_stack")
        stack_name = f"{convert.name_of(item=item)}_deformers"
        stack.set_name(convert.unique_name(name=stack_name, taken=self._taken_names))
        item.add_child(stack)
        return stack

    # -- Blendshapes
    # ------------------------------------------------------------------------------------------------------------------
    def _build_blendshapes(self, node: fbx.FbxNode) -> None:
        """
        Gives a mesh its blendshapes, with a target for each channel.

        Args:
            node: The node of the mesh.

        """
        mesh = node.GetMesh()
        item = self._items[node.GetUniqueID()]
        blendshape_type = fbx.FbxDeformer.EDeformerType.eBlendShape
        sdk_blendshapes = [
            mesh.GetDeformer(index, blendshape_type)
            for index in range(mesh.GetDeformerCount(blendshape_type))
        ]
        if not sdk_blendshapes:
            return

        # -- Every shape is compared with the same points, so read them once
        rest_points = convert.rows_from_sdk(vectors=mesh.GetControlPoints(), size=3)
        to_offsets = self._geometric_offset(node=node)[:3, :3].T * self._centimetres

        left_out = []
        for sdk_blendshape in sdk_blendshapes:
            channels = [
                sdk_blendshape.GetBlendShapeChannel(index)
                for index in range(sdk_blendshape.GetBlendShapeChannelCount())
            ]
            if not channels:
                continue

            blendshape = self._deformer_stack(item=item).create_deformer("blendshape")
            blendshape_name = f"{convert.name_of(item=item)}_blendshape"
            blendshape.set_name(convert.unique_name(name=blendshape_name, taken=self._taken_names))

            taken = set()
            for channel in channels:
                name = _target_name(sdk_blendshape=sdk_blendshape, channel=channel)
                try:
                    self._add_target(
                        blendshape=blendshape,
                        name=convert.unique_name(name=name, taken=taken),
                        channel=channel,
                        rest_points=rest_points,
                        to_offsets=to_offsets,
                    )
                except ValueError:
                    left_out.append(name)

        if left_out:
            self.messages.append(
                f"{convert.name_of(item=item)}: some blendshape targets were left out, as their shapes do not fit "
                f"the mesh: {convert.listed(names=left_out)}",
            )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _add_target(
        blendshape: skinned_alive.Item,
        name: str,
        channel: fbx.FbxBlendShapeChannel,
        rest_points: NDArray[np.float64],
        to_offsets: NDArray[np.float64],
    ) -> None:
        """
        Adds the target of one channel, raising ValueError if it does not fit.

        Args:
            blendshape: The blendshape item.
            name: The name of the target.
            channel: The channel, which has a shape for each in-between.
            rest_points: The points of the mesh, as they are in the file.
            to_offsets: What a difference between points in the file is multiplied
                by, to be an offset in the space of the mesh item.

        """
        # -- Every shape has a point for each of the mesh, moved or not
        shapes = [
            convert.rows_from_sdk(vectors=channel.GetTargetShape(index).GetControlPoints(), size=3)
            for index in range(channel.GetTargetShapeCount())
        ]
        point_counts = {
            len(shape)
            for shape in shapes
        }
        if point_counts != {len(rest_points)}:
            raise ValueError(f"The shapes of {name!r} do not have the points of the mesh")

        # -- The file has percentages
        blendshape.add_target(
            target_name=name,
            offsets=(np.stack(shapes) - rest_points) @ to_offsets,
            full_amounts=[
                percent / 100.0
                for percent in channel.GetTargetShapeFullWeights()[:len(shapes)]
            ],
            amount=channel.DeformPercent.Get() / 100.0,
        )

    # -- Skins
    # ------------------------------------------------------------------------------------------------------------------
    def _build_skins(self, node: fbx.FbxNode) -> None:
        """
        Gives a mesh its skins.

        Args:
            node: The node of the mesh.

        """
        mesh = node.GetMesh()
        item = self._items[node.GetUniqueID()]

        for sdk_skin in self._skins(mesh=mesh):
            found_clusters = self._clusters(mesh=mesh, skin=sdk_skin)
            clusters = [
                cluster
                for cluster in found_clusters
                if cluster.GetLink().GetUniqueID() in self._items
            ]
            if len(clusters) != len(found_clusters):
                self.messages.append(f"{convert.name_of(item=item)}: some bones of the skin are not in the file")
            if not clusters:
                continue

            skin = self._deformer_stack(item=item).create_deformer("skin")
            skin.set_name(convert.unique_name(name=f"{convert.name_of(item=item)}_skin", taken=self._taken_names))
            self._note_skinning_type(item=item, sdk_skin=sdk_skin, clusters=clusters)
            self._bind(
                node=node,
                skin=skin,
                clusters=clusters,
                vertex_count=mesh.GetControlPointsCount(),
            )

    # ------------------------------------------------------------------------------------------------------------------
    def _bind(
        self,
        node: fbx.FbxNode,
        skin: skinned_alive.Item,
        clusters: list[fbx.FbxCluster],
        vertex_count: int,
    ) -> None:
        """
        Adds the bones of a skin and sets its base layer.

        Args:
            node: The node of the mesh.
            skin: The skin item.
            clusters: The clusters of the skin.
            vertex_count: How many vertices the mesh has.

        """
        columns = []
        for cluster in clusters:
            link_id = cluster.GetLink().GetUniqueID()
            mesh_world, bone_world = self._cluster_worlds(cluster=cluster)

            # -- The base layers are the bind pose, so a bone is bound at those. Only
            # -- one which another skin bound elsewhere needs a matrix of its own.
            is_at_base = (
                convert.matrices_match(first=bone_world, second=self._bind_worlds[link_id])
                and convert.matrices_match(first=mesh_world, second=self._bind_worlds[node.GetUniqueID()])
            )
            columns.append(
                skin.add_bone(
                    bone=self._items[link_id],
                    bind_matrix=None if is_at_base else bone_world.inverse() @ mesh_world,
                ),
            )

        # -- Two clusters can share a bone, so weights are added up
        weights = np.zeros((vertex_count, len(skin.bones())), dtype=np.float32)
        for column, cluster in zip(columns, clusters):
            vertices = np.array(cluster.GetControlPointIndices(), dtype=np.int64)
            values = np.array(cluster.GetControlPointWeights(), dtype=np.float32)
            usable = (vertices >= 0) & (vertices < vertex_count) & (values > 0.0)
            np.add.at(weights, (vertices[usable], column), values[usable])

        # -- Every bone is kept. The App says so if that is more than the limit.
        skin.set_weights_array(
            weights=weights,
            layer_name="base",
            can_exceed_influence_limit=True,
        )

    # -- Messages
    # ------------------------------------------------------------------------------------------------------------------
    def _note_skinning_type(
        self,
        item: skinned_alive.Item,
        sdk_skin: fbx.FbxSkin,
        clusters: list[fbx.FbxCluster],
    ) -> None:
        """
        Adds a message if a skin does not deform in the way ours does.

        Args:
            item: The mesh item.
            sdk_skin: The SDK skin.
            clusters: Its clusters.

        """
        types = fbx.FbxSkin.EType
        if sdk_skin.GetSkinningType() in (types.eDualQuaternion, types.eBlend):
            self.messages.append(f"{convert.name_of(item=item)}: the skin uses dual quaternions, it was read as linear")

        is_additive = any(
            cluster.GetLinkMode() == fbx.FbxCluster.ELinkMode.eAdditive
            for cluster in clusters
        )
        if is_additive:
            self.messages.append(f"{convert.name_of(item=item)}: the skin is additive, it was read as linear")

    # ------------------------------------------------------------------------------------------------------------------
    def _note_what_is_left_out(self, mesh: fbx.FbxMesh) -> None:
        """
        Notes what a mesh has which is not imported.

        Args:
            mesh: The mesh.

        """
        if mesh.GetElementVertexColorCount():
            self._left_out.add("vertex colours")
        if mesh.GetElementSmoothingCount():
            self._left_out.add("smoothing groups")

    # ------------------------------------------------------------------------------------------------------------------
    def _add_summary_messages(self) -> None:
        """
        Adds the messages which are about the whole file.

        """
        for sdk_class, label in (
            (fbx.FbxAnimCurve, "animation"),
            (fbx.FbxConstraint, "constraints"),
        ):
            if self._sdk_scene.GetSrcObjectCount(fbx.FbxCriteria.ObjectType(sdk_class.ClassId)):
                self._left_out.add(label)

        if self._left_out:
            self.messages.append(f"Left out, as they are not supported: {', '.join(sorted(self._left_out))}")

        if self._moved:
            self.messages.append("The file was saved in a pose, it was opened at its bind pose")

        if self._renamed:
            self.messages.append(
                f"{len(self._renamed)} name(s) were already used, so were given a number: "
                f"{convert.listed(names=self._renamed)}",
            )


# ----------------------------------------------------------------------------------------------------------------------
def _target_name(sdk_blendshape: fbx.FbxBlendShape, channel: fbx.FbxBlendShapeChannel) -> str:
    """
    Gives the name of a channel as its application shows it.

    Args:
        sdk_blendshape: The SDK blendshape the channel is in.
        channel: The channel.

    Returns:
        The name. Maya puts the name of the blendshape in front, as in
        "blendShape1.smile", which is taken off. Any other dot is left, as Blender
        has names such as "smile.001".

    """
    name = channel.GetName()
    return name.removeprefix(f"{sdk_blendshape.GetName()}.") or "target"


# ----------------------------------------------------------------------------------------------------------------------
def _file_texture(source: Any) -> fbx.FbxFileTexture | None:
    """
    Finds the file texture connected to something, looking inside a layered
    texture for its first.

    Args:
        source: A property of a material, or a layered texture.

    Returns:
        The texture, or None if there is none.

    """
    criteria = fbx.FbxCriteria.ObjectType(fbx.FbxFileTexture.ClassId)
    if source.GetSrcObjectCount(criteria):
        return source.GetSrcObject(criteria, 0)

    criteria = fbx.FbxCriteria.ObjectType(fbx.FbxLayeredTexture.ClassId)
    if source.GetSrcObjectCount(criteria):
        return _file_texture(source=source.GetSrcObject(criteria, 0))
    return None

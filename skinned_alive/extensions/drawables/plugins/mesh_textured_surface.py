"""
Shows a mesh with the diffuse textures of its materials.

A mesh is drawn all at once however many materials it has, so the images of them all
are put in one texture with a layer for each, and every triangle knows which is its.
"""
import logging
import weakref
from collections.abc import Sequence
from typing import Any

import numpy as np
import pygfx as gfx
from numpy.typing import NDArray
from pygfx.renderers.wgpu import GfxSampler, GfxTextureView
from Qt import QtCore, QtGui

import skinned_alive.viewport
from skinned_alive import preferences, resources
from skinned_alive.lib import MeshData
from skinned_alive.lib.types.mesh import triangulate

log = logging.getLogger(__name__)

# -- The largest side of a layer in pixels, and how much memory all the layers of a mesh
# -- can take. Images are made smaller to fit.
MOST_PIXELS = 4096
MOST_BYTES = 512 * 1024 ** 2

# -- How many layers every graphics card has room for
MOST_LAYERS = 256

# -- The texture for each set of images which is in use, so that meshes share them
TEXTURES = weakref.WeakValueDictionary()

# -- The size of a texel is worked out here, as the uvs jump from one triangle to the next.
# -- The first row of an image is the top, while a v of 0 is the bottom.
COLOUR = """
    let texture_triangle = i32(varyings.pick_idx);
    let texture_corners = load_s_triangles(texture_triangle);
    let texture_layer = load_s_layers(texture_triangle);
    let texture_across = dpdx(varyings.pick_coords);
    let texture_down = dpdy(varyings.pick_coords);
    var texture_uv = vec2<f32>(0.0);
    var texture_uv_across = vec2<f32>(0.0);
    var texture_uv_down = vec2<f32>(0.0);
    for (var c = 0; c < 3; c++) {
        let corner_uv = load_s_uvs(i32(texture_corners[c])) * vec2<f32>(1.0, -1.0);
        texture_uv += corner_uv * varyings.pick_coords[c];
        texture_uv_across += corner_uv * texture_across[c];
        texture_uv_down += corner_uv * texture_down[c];
    }
    var physical_albedo = diffuse_color.rgb;
    if (texture_layer >= 0) {
        physical_albedo = srgb2physical(textureSampleGrad(
            t_images, s_images, texture_uv, texture_layer, texture_uv_across, texture_uv_down,
        ).rgb);
    }
"""


# ----------------------------------------------------------------------------------------------------------------------
def read_image(path: str) -> QtGui.QImage | None:
    """
    Reads an image file, no larger than there is room for.

    Args:
        path: The path of the file.

    Returns:
        The image, or None if it could not be read, which is logged.

    """
    reader = QtGui.QImageReader(path)

    # -- What is in the file counts, as some have the wrong extension
    reader.setDecideFormatFromContent(True)
    size = reader.size()
    if size.isValid() and max(size.width(), size.height()) > MOST_PIXELS:
        reader.setScaledSize(size.scaled(MOST_PIXELS, MOST_PIXELS, QtCore.Qt.KeepAspectRatio))

    image = reader.read()
    if image.isNull():
        log.warning("The texture '%s' could not be read: %s", path, reader.errorString())
        return None
    return image


# ----------------------------------------------------------------------------------------------------------------------
def layered_texture(images: Sequence[QtGui.QImage]) -> gfx.Texture:
    """
    Puts images in the layers of one texture. They are all stretched to the size of the
    largest, which does not show, as uvs go from 0 to 1 whatever the size is.

    Args:
        images: The images, of which there is at least one.

    Returns:
        The texture.

    """
    width, height = np.max(
        [
            (image.width(), image.height())
            for image in images
        ],
        axis=0,
    ).clip(max=MOST_PIXELS).tolist()
    while width * height * 4 * len(images) > MOST_BYTES:
        width, height = max(width // 2, 1), max(height // 2, 1)

    layers = np.empty((len(images), height, width, 4), dtype=np.uint8)
    for layer, image in zip(layers, images):
        image = image.convertToFormat(QtGui.QImage.Format_RGBA8888)
        if (image.width(), image.height()) != (width, height):
            image = image.scaled(width, height, QtCore.Qt.IgnoreAspectRatio, QtCore.Qt.SmoothTransformation)

            # -- Qt gives back whichever format it is quickest to scale in
            image = image.convertToFormat(QtGui.QImage.Format_RGBA8888)
        layer[:] = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(height, width, 4)

    return gfx.Texture(
        layers,
        dim=2,
        size=(width, height, len(images)),
        generate_mipmaps=True,
    )


# ----------------------------------------------------------------------------------------------------------------------
class TexturedMaterial(skinned_alive.viewport.pixel_materials.PixelMaterial):
    """
    Shows the layers of a texture, and the plain colour of the material on triangles
    which have none.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self) -> None:
        """
        Makes the material, with no textures.

        """
        super().__init__()
        self.set_triangles(
            uvs=np.zeros((1, 2)),
            layers=np.full(1, -1),
        )
        self.set_texture(texture=None)

    # ------------------------------------------------------------------------------------------------------------------
    def set_texture(self, texture: gfx.Texture | None) -> None:
        """
        Changes the images.

        Args:
            texture: The texture from layered_texture, or None to have none.

        """
        if texture is None:
            texture = gfx.Texture(np.full((1, 1, 1, 4), 255, dtype=np.uint8), dim=2, size=(1, 1, 1))
        self._store.images = texture

    # ------------------------------------------------------------------------------------------------------------------
    def set_triangles(self, uvs: NDArray, layers: NDArray) -> None:
        """
        Changes where the images are on the mesh.

        Args:
            uvs: The uv of each corner.
            layers: The layer each triangle shows, or -1 for the plain colour.

        """
        self.write_buffer(name="corner_uvs", rows=np.asarray(uvs, dtype=np.float32))
        self.write_buffer(name="triangle_layers", rows=np.asarray(layers, dtype=np.int32))

    # ------------------------------------------------------------------------------------------------------------------
    def bindings(self) -> dict[str, Any]:
        """
        Gives what the shader reads.

        Returns:
            {name in the shader: the resource}.

        """
        return {
            "s_uvs": self._store.corner_uvs,
            "s_layers": self._store.triangle_layers,
            "s_images": ("sampler/filtering", GfxSampler("linear, linear, linear", "repeat, repeat")),
            "t_images": ("texture/auto", GfxTextureView(self._store.images, view_dim="2d-array")),
        }

    # ------------------------------------------------------------------------------------------------------------------
    def code(self) -> tuple[str, str]:
        """
        Gives the WGSL of the material.

        Returns:
            (what goes before the shader of a pixel, what gives the colour in it).

        """
        return "", COLOUR


# ----------------------------------------------------------------------------------------------------------------------
class TexturedSurface(skinned_alive.viewport.Drawable):
    """
    Colours a mesh with the diffuse textures of its materials, lit by the scene. Where
    there is no material, texture or uv it has the plain colour of the untextured one.

    Files are read when the surface is shown. To see one which was changed on disk, go
    to another surface and back.
    """
    identifier = "mesh.shaded_textured"
    label = "Shaded Textured"
    icon = resources.icon("surface_textured")
    order = 1
    slot = "mesh.surface"
    priority = 0
    default = False
    required_drawables = ["mesh"]

    # ------------------------------------------------------------------------------------------------------------------
    def connect(self) -> None:
        """
        Follows the faces, uvs and materials of the mesh, and the colour it has where
        there is no texture.

        """
        self.material = TexturedMaterial()

        # -- The images which are shown, as the paths of the files which could be read
        self._paths: list[str] | None = None
        self._layer_of_path: dict[str, int] = {}

        # -- The materials and textures which are being followed
        self._followed: weakref.WeakSet = weakref.WeakSet()

        self.watch(self.item().trait("mesh").changed)
        self.watch(self.drawable("mesh").topology_changed)
        self.watch(preferences.Preferences.changed)

    # ------------------------------------------------------------------------------------------------------------------
    def update(self) -> None:
        """
        Shows the textures.

        """
        mesh = self.item().trait("mesh")
        paths = [
            self._path_of(material=material)
            for material in mesh.materials()
        ]
        self._read(paths=paths)

        layers = [
            self._layer_of_path.get(path, -1)
            for path in paths
        ]
        uvs, triangle_layers = self._triangles(
            mesh_data=mesh.get_mesh_data(),
            slot_layers=layers,
            uv_set=mesh.default_uv_set,
        )
        self.material.set_triangles(
            uvs=uvs,
            layers=triangle_layers,
        )
        self.material.color = preferences.get_preference(preference_id="viewport.mesh.colour")
        self.drawable("mesh").set_material(material=self.material)

    # ------------------------------------------------------------------------------------------------------------------
    def destroy(self) -> None:
        """
        Leaves the mesh without a surface, for whichever surface comes next.

        """
        mesh = self.drawable("mesh")
        if mesh is not None:
            mesh.clear_surface()

    # ------------------------------------------------------------------------------------------------------------------
    def _path_of(self, material: Any) -> str:
        """
        Finds the diffuse texture of a material, and follows both from now on.

        Args:
            material: The material item, or None for an empty slot.

        Returns:
            The path of the file, or an empty string if there is none.

        """
        if material is None:
            return ""

        texture = material.diffuse_texture()
        for item, trait in ((material, "material"), (texture, "texture")):
            if item is not None and item not in self._followed:
                self._followed.add(item)
                self.watch(item.trait(trait).changed)
        return texture.filepath() if texture is not None else ""

    # ------------------------------------------------------------------------------------------------------------------
    def _read(self, paths: list[str]) -> None:
        """
        Reads the images, if they are not those which are already shown.

        Args:
            paths: The path of each slot, which is empty if it has none.

        """
        wanted = sorted(filter(None, set(paths)))[:MOST_LAYERS]
        if wanted == self._paths:
            return
        self._paths = wanted

        # -- The time is part of it, so a file which has changed is read again
        found = {
            path: QtCore.QFileInfo(path).lastModified().toMSecsSinceEpoch()
            for path in wanted
            if QtCore.QFileInfo(path).isFile()
        }
        for path in wanted:
            if path not in found:
                log.warning("The texture '%s' was not found", path)

        key = tuple(found.items())
        texture = TEXTURES.get(key)
        if texture is None:
            images = {}
            for path in found:
                image = read_image(path=path)
                if image is not None:
                    images[path] = image
            if images:
                texture = layered_texture(images=list(images.values()))
                texture.layer_of_path = {
                    path: layer
                    for layer, path in enumerate(images)
                }
                TEXTURES[key] = texture

        self._layer_of_path = texture.layer_of_path if texture is not None else {}
        self.material.set_texture(texture=texture)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _triangles(
        mesh_data: MeshData,
        slot_layers: list[int],
        uv_set: str,
    ) -> tuple[NDArray[np.float32], NDArray[np.int32]]:
        """
        Works out what each corner and triangle shows.

        Args:
            mesh_data: The MeshData of the mesh.
            slot_layers: The layer of each material slot, or -1 for one with none.
            uv_set: The uv set to use, if the mesh has it. Otherwise it is the first.

        Returns:
            (the uv of each corner, the layer of each triangle, or -1 for one which has
            no texture or is missing a uv).

        """
        sets = mesh_data.uv_sets
        uvs = sets.get(uv_set, next(iter(sets.values()), None))
        triangles = triangulate(mesh_data=mesh_data)
        if uvs is None or not len(triangles) or not slot_layers:
            return np.zeros((1, 2), dtype=np.float32), np.full(max(len(triangles), 1), -1, dtype=np.int32)

        # -- A face can be given a slot which the mesh does not have
        slots = np.asarray(mesh_data.face_material_indices)
        layers = np.append(np.array(slot_layers, dtype=np.int32), np.int32(-1))
        face_layers = layers[np.where(slots < len(slot_layers), slots, len(slot_layers))]
        triangle_counts = np.maximum(np.asarray(mesh_data.face_vertex_counts) - 2, 0)
        triangle_layers = np.repeat(face_layers, triangle_counts)

        is_missing = np.isnan(uvs).any(axis=1)
        triangle_layers[is_missing[triangles].any(axis=1)] = -1
        return np.nan_to_num(uvs).astype(np.float32), triangle_layers

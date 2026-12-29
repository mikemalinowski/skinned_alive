"""
A pygfx material whose colour is worked out for every pixel by some WGSL, the language
of pygfx shaders, and is then lit as any other. It knows nothing of what is shown.

The code is put into the mesh shader of pygfx, and this is the one place that depends
on how that is written. It says so if it no longer fits.
"""
from typing import Any

import numpy as np
import pygfx as gfx
from numpy.typing import NDArray
from pygfx.renderers.wgpu import Binding, register_wgpu_render_function
from pygfx.renderers.wgpu.shaders.meshshader import MeshPhongShader

# -- Where the code of a material goes in the shader of pygfx
ALBEDO = "let physical_albedo = diffuse_color.rgb;"
FRAGMENT = "@fragment"


# ----------------------------------------------------------------------------------------------------------------------
class PixelMaterial(gfx.MeshPhongMaterial):
    """
    A material for MeshObject.set_material. Subclass it, and give what the shader reads
    in bindings and its code in code.

    As well as those, the code can use everything the mesh shader of pygfx has, and:

        load_s_triangles(i32(varyings.pick_idx))    The three corners of the triangle
        load_s_vertex_ids(corner)                   The vertex of the mesh a corner is
        varyings.pick_coords                        How near the pixel is to each corner
    """

    # ------------------------------------------------------------------------------------------------------------------
    def bindings(self) -> dict[str, gfx.Buffer | tuple[str, Any]]:
        """
        Gives what the shader reads. Keep each on self._store, so that the shader is
        set up again when it is replaced.

        Returns:
            {name in the shader: a buffer, or the pygfx type of binding and its
            resource}. A buffer called s_values is read with load_s_values(index).

        """
        raise NotImplementedError()

    # ------------------------------------------------------------------------------------------------------------------
    def code(self) -> tuple[str, str]:
        """
        Gives the WGSL of the material.

        Returns:
            (functions to go before the shader of a pixel, what goes in it). The last
            has to set physical_albedo, the colour before it is lit.

        """
        raise NotImplementedError()

    # ------------------------------------------------------------------------------------------------------------------
    def write_buffer(self, name: str, rows: NDArray, spare: float = 0.0) -> None:
        """
        Changes a buffer on self._store. It is only made again when it is too small, as
        the shader has to be set up again for that.

        Args:
            name: The name of the buffer.
            rows: What to put in it.
            spare: How much larger than this to make it, as a part of its size.

        """
        existing = self._store.get(name)
        fits = existing is not None and (
            len(rows) <= existing.nitems if spare else len(rows) == existing.nitems
        )
        if fits:
            existing.data[:len(rows)] = rows
            if len(rows):
                existing.update_range(0, len(rows))
            return

        data = np.zeros((max(int(len(rows) * (1.0 + spare)), 1), *rows.shape[1:]), dtype=rows.dtype)
        data[:len(rows)] = rows
        setattr(self._store, name, gfx.Buffer(data))


# ----------------------------------------------------------------------------------------------------------------------
@register_wgpu_render_function(gfx.Mesh, PixelMaterial)
class PixelShader(MeshPhongShader):
    """
    The shader of pygfx for a lit mesh, with the colour of each pixel from a material.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, wobject: gfx.Mesh):
        """
        Reads the code of the material.

        Args:
            wobject: The mesh.

        """
        super().__init__(wobject)
        self._code = wobject.material.code()

        # -- pygfx takes shaders with the same variables to be the same shader, so this
        # -- is what tells the materials apart
        self["pixel_code"] = "".join(self._code)

    # ------------------------------------------------------------------------------------------------------------------
    def get_bindings(self, wobject: gfx.Mesh, shared: Any, scene: Any) -> dict:
        """
        Adds what the material reads to what the shader has.

        Args:
            wobject: The mesh.
            shared: What pygfx shares between shaders.
            scene: The pygfx scene.

        Returns:
            {group: {index: binding}}.

        """
        groups = super().get_bindings(wobject, shared, scene)
        resources = {
            "s_triangles": wobject.geometry.indices,
            "s_vertex_ids": wobject.geometry.vertex_ids,
            **wobject.material.bindings(),
        }
        group = max(groups) + 1
        groups[group] = {}
        for index, (name, resource) in enumerate(resources.items()):
            kind = "buffer/read_only_storage"
            if isinstance(resource, tuple):
                kind, resource = resource
            groups[group][index] = Binding(name, kind, resource, "FRAGMENT")
        self.define_bindings(group, groups[group])
        return groups

    # ------------------------------------------------------------------------------------------------------------------
    def get_code(self) -> str:
        """
        Puts the code of the material into that of the shader.

        Returns:
            The WGSL.

        """
        code = super().get_code()
        if code.count(ALBEDO) != 1 or code.count(FRAGMENT) != 1:
            raise RuntimeError(
                f"The mesh shader of pygfx {gfx.__version__} has changed, so pixel_materials.py needs to follow it"
            )
        before, colour = self._code
        return code.replace(ALBEDO, colour).replace(FRAGMENT, f"{before}\n{FRAGMENT}")

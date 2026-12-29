from typing import Any

import numpy as np

import skinned_alive.viewport
from skinned_alive import resources


# ----------------------------------------------------------------------------------------------------------------------
class BoneColoursSurface(skinned_alive.viewport.Drawable):
    """
    Colours a skinned mesh by its bones. Each bone is given a colour, and each
    vertex is the blend of the colours of the bones which move it, by weight.
    Where one bone hands over to another the colours fade between them, so the
    reach of every bone can be seen at once.

    Only the first skin of the mesh is shown. Bone colours come from the guid
    of the bone, so a bone keeps its colour between sessions.
    """
    identifier = "mesh.bone_colours"
    label = "All Bones"
    icon = resources.icon("surface_all_bones")
    order = 2
    slot = "mesh.surface"
    priority = 10
    default = False
    required_drawables = ["mesh"]
    required_libraries = ["skinning"]

    # -- The colour of a vertex no bone moves
    unweighted_colour = (0.15, 0.15, 0.15)

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def can_bind(cls, item: Any, viewport: Any) -> bool:
        """
        Only a mesh with a skin has bone colours to show.

        Args:
            item: The item to check.
            viewport: The viewport which would draw it.

        Returns:
            True if a skin deforms the item.

        """
        return bool(skinned_alive.library("skinning").evaluated_skins(mesh=item))

    # ------------------------------------------------------------------------------------------------------------------
    def connect(self) -> None:
        """
        Follows the weights and bones of the skin, the faces of the mesh, and
        skins being added to or removed from its stacks.

        """
        item = self.item()
        self.watch(self.drawable("mesh").topology_changed)

        for skin in skinned_alive.library("skinning").evaluated_skins(mesh=item):
            self.watch(skin.changed)

        # -- Without a skin this drawable can no longer be used
        for stack in skinned_alive.viewport.queries.deformer_stacks_of(item=item):
            self.watch(stack.trait("deformer_stack").changed, rebind=True)

    # ------------------------------------------------------------------------------------------------------------------
    def update(self) -> None:
        """
        Works out the colour of every vertex from the weights.

        """
        mesh = self.drawable("mesh")
        skins = skinned_alive.library("skinning").evaluated_skins(mesh=self.item())
        if not skins:
            return

        skin = skins[0]
        weights = np.asarray(skin.resolved_weights_array(), dtype=np.float64)
        bone_colours = np.array(
            [
                self.bone_colour(bone=bone)
                for bone in skin.bones()
            ],
            dtype=np.float64,
        ).reshape(-1, 3)

        # -- The weights of a vertex add up to one, so this blends the colours
        # -- of its bones
        colours = weights @ bone_colours

        # -- Vertices no bone moves would otherwise be black
        unweighted = weights.sum(axis=1) < 1e-6
        colours[unweighted] = self.unweighted_colour

        mesh.set_vertex_colours(colours=np.clip(colours, 0.0, 1.0))

    # ------------------------------------------------------------------------------------------------------------------
    def destroy(self) -> None:
        """
        Leaves the mesh without a surface, for whichever surface comes next.

        """
        mesh = self.drawable("mesh")
        if mesh is not None:
            mesh.clear_surface()

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def bone_colour(cls, bone: Any) -> tuple[float, float, float]:
        """
        Gives the colour of a bone: a bright hue picked from its guid, so it is
        the same every time.

        Args:
            bone: The bone item, or None for a bone which no longer exists.

        Returns:
            The colour as (r, g, b), from 0.0 to 1.0.

        """
        if bone is None:
            return cls.unweighted_colour
        return skinned_alive.library("skinning").bone_colour(bone=bone)

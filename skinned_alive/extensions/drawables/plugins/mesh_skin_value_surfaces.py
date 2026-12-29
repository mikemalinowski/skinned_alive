"""
Surfaces which show a skin: the weights of the selected bone, those of every bone, and
the mask of the active layer. They show the first skin of a mesh.

The looks which are more than a colour per vertex are drawn by the weight_shading
library. Each is a surface here with a few lines of WGSL, and the library says what
those can use.
"""
from typing import Any

import numpy as np
import pygfx as gfx

import skinned_alive.viewport
from skinned_alive import preferences, resources


# -- How many colours the heat ramp is drawn with
RAMP_STEPS = 256

# -- Lines between the steps of the weight, on a mesh which is tinted with the bone. The
# -- line at half is bold, and there is a white one around everything the bone moves.
CONTOURS = """
fn value_style(weight: f32, change: f32) -> vec3<f32> {
    var colour = mix(CLAY, u_material.color.rgb, 0.85 * weight);
    colour = mix(colour, vec3<f32>(0.07, 0.08, 0.11), 0.75 * step_cover(weight, change, 0.7));
    colour = mix(colour, vec3<f32>(0.05), line_cover(weight, change, 0.5, 2.0));
    return mix(colour, vec3<f32>(1.0), line_cover(weight, change, 0.01, 1.1));
}
"""

# -- One flat colour for each step of the weight, and grey where there is none. They go
# -- from the second colour of the ramp, as the first is for no weight.
BANDS = """
fn value_style(weight: f32, change: f32) -> vec3<f32> {
    let steps = u_material.steps;
    let at = weight * steps;
    let next = clamp((fract(at) - 1.0) / max(change * steps, 1e-5) + 1.0, 0.0, 1.0);
    let band = min(floor(at) + next, steps - 1.0);
    var colour = heat(mix(1.0 / 3.0, 1.0, band / (steps - 1.0)));
    colour = mix(colour, colour * 0.45, step_cover(weight, change, 0.6));
    colour = mix(colour, vec3<f32>(0.02), line_cover(weight, change, 0.5, 2.0));
    return mix(CLAY * 0.45, colour, over_cover(weight, change, 0.01));
}
"""

# -- Red round every vertex the bone has any weight on, and navy round the others. The edge
# -- is halfway between them, as sharp as those of the bands and with the same line.
ANY_WEIGHT = """
fn value_style(has_weight: f32, change: f32) -> vec3<f32> {
    let colour = mix(vec3<f32>(0.04, 0.07, 0.27), vec3<f32>(0.86, 0.10, 0.09), over_cover(has_weight, change, 0.5));
    return mix(colour, colour * 0.45, line_cover(has_weight, change, 0.5, 0.6));
}
"""

# -- The bone with the most weight, paler where it has less of it, and a line where it
# -- is another
TERRITORIES = """
fn bones_style() -> vec3<f32> {
    let first = entries[0];
    let change = length(first.change);
    var colour = mix(CLAY * 1.15, bone_colour(first.bone), clamp((first.weight - 0.3) / 0.65, 0.12, 1.0));
    let inner = max(line_cover(first.weight, change, 0.75, 0.6), line_cover(first.weight, change, 0.95, 0.6));
    colour = mix(colour, colour * 0.5, 0.8 * inner);
    if (entry_count > 1) {
        let lead = first.weight - entries[1].weight;
        let edge = line_cover(lead, length(first.change - entries[1].change), 0.0, 2.0);
        colour = mix(colour, vec3<f32>(0.03), edge);
    }
    return colour;
}
"""

# -- Dots of every other bone on the one with the most weight, as large as their share
SHARE_DOTS = """
fn bones_style(at: Pattern) -> vec3<f32> {
    sort_for_dot(at);
    var colour = vec3<f32>(0.0);
    for (var t = 0; t < 4; t++) {
        let tap = TAPS[t];
        colour += 0.25 * bone_colour(bone_in_dot(from_dot(tapped(at, tap)), tap));
    }
    return colour;
}
"""

# -- A pattern for each bone. They are never mixed: where bones share the weight there
# -- are large dots of one pattern in the other, by their shares.
BONE_PATTERNS = """
const DOT_SIZE = 3.0;

fn bones_style(at: Pattern) -> vec3<f32> {
    let dots = Pattern(at.position / DOT_SIZE, at.across / DOT_SIZE, at.down / DOT_SIZE);
    sort_for_dot(dots);
    var colour = vec3<f32>(0.0);
    for (var t = 0; t < 4; t++) {
        let tap = TAPS[t];
        let bone = bone_in_dot(from_dot(tapped(dots, tap)), tap);
        let base = bone_colour(bone);
        let light = pattern_of(bone, tapped(at, tap));
        colour += 0.25 * mix(base * 0.45, mix(base, vec3<f32>(1.0), 0.2), light);
    }
    return colour;
}
"""


# ----------------------------------------------------------------------------------------------------------------------
class _SkinValues:
    """
    What the surfaces which show a value of a skin have in common.
    """

    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def can_bind(cls, item: Any, viewport: Any) -> bool:
        """
        Only a mesh with a skin has weights to show.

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
        Follows the skin, the faces of the mesh, and skins being added to or
        removed from its stacks.

        """
        item = self.item()
        self.watch(self.drawable("mesh").topology_changed)

        for skin in skinned_alive.library("skinning").evaluated_skins(mesh=item):
            self.watch(skin.changed)

        # -- Without a skin this drawable can no longer be used
        for stack in skinned_alive.viewport.queries.deformer_stacks_of(item=item):
            self.watch(stack.trait("deformer_stack").changed, rebind=True)

    # ------------------------------------------------------------------------------------------------------------------
    def destroy(self) -> None:
        """
        Leaves the mesh without a surface, for whichever surface comes next.

        """
        mesh = self.drawable("mesh")
        if mesh is not None:
            mesh.clear_surface()


# ----------------------------------------------------------------------------------------------------------------------
class _SelectedBone(_SkinValues):
    """
    What the surfaces which show the weights of the selected bone have in common.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def connect(self) -> None:
        """
        Follows which bone is selected as well.

        """
        super().connect()
        self.watch(self.item().scene().selection().changed)

    # ------------------------------------------------------------------------------------------------------------------
    def bone_values(self) -> tuple[Any, np.ndarray]:
        """
        Gives the weights of the bone which was selected last.

        Returns:
            (the bone, the weight of each vertex with every layer combined). With no
            bone selected it is None, with no weights.

        """
        item = self.item()
        bone = skinned_alive.library("skinning").last_selected_bone(selection=item.scene().selection())
        skins = skinned_alive.library("skinning").evaluated_skins(mesh=item)
        if bone is None or not skins:
            return None, np.zeros(0, dtype=np.float32)
        return bone, skins[0].weights_for(
            vertices=np.arange(item.trait("mesh").vertex_count()),
            bones=[bone],
            resolved=True,
        )[:, 0]


# ----------------------------------------------------------------------------------------------------------------------
class _Styled:
    """
    What the surfaces drawn by the weight_shading library have in common.
    """
    slot = "mesh.surface"
    priority = 5
    default = False
    required_drawables = ["mesh"]
    required_libraries = ["skinning", "weight_shading"]

    # ------------------------------------------------------------------------------------------------------------------
    def connect(self) -> None:
        """
        Makes the material, and follows the preferences which it uses as well.

        """
        super().connect()
        self.material = self.create_material()
        self.watch(preferences.Preferences.changed, callback=self._on_preference_changed)

    # ------------------------------------------------------------------------------------------------------------------
    def create_material(self) -> Any:
        """
        Makes the material to draw with.

        Returns:
            A material of the weight_shading library.

        """
        raise NotImplementedError()

    # ------------------------------------------------------------------------------------------------------------------
    def _on_preference_changed(self, preference_id: str, *args: Any) -> None:
        """
        Shows a change to how weights are drawn.

        Args:
            preference_id: The id of the preference which changed.
            *args: Anything else the signal passes, which is not used.

        """
        if skinned_alive.library("weight_shading").is_preference(preference_id=preference_id):
            self.material.read_preferences()


# ----------------------------------------------------------------------------------------------------------------------
class SelectedBoneWeightsSurface(_SelectedBone, skinned_alive.viewport.Drawable):
    """
    Shows how much the bone selected last moves each vertex, with every layer
    combined, in the colours of the heat ramp in the preferences. With no bone
    selected, or one which the skin does not use, it all has the colour for zero.
    """
    identifier = "mesh.selected_bone_weights"
    label = "Selected Bone"
    icon = resources.icon("surface_selected_bone")
    order = 3
    slot = "mesh.surface"
    priority = 5
    default = False
    required_drawables = ["mesh"]
    required_libraries = ["skinning"]

    # -- Whether the lights of the viewport shade the colours
    is_lit = True

    # ------------------------------------------------------------------------------------------------------------------
    def connect(self) -> None:
        """
        Follows the colours of the ramp as well.

        """
        super().connect()
        self._ramp: gfx.TextureMap | None = None
        self.watch(preferences.Preferences.changed, callback=self._on_preference_changed)

    # ------------------------------------------------------------------------------------------------------------------
    def update(self) -> None:
        """
        Shows the weights of the bone.

        """
        if not skinned_alive.library("skinning").evaluated_skins(mesh=self.item()):
            return

        # -- Vertices with no value are given the low end of the range
        _, values = self.bone_values()

        # -- Kept, as this is run for every step of a brush stroke
        if self._ramp is None:
            self._ramp = self._create_ramp()
        self.drawable("mesh").set_vertex_scalars(
            values=values,
            ramp=self._ramp,
            is_lit=self.is_lit,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _create_ramp() -> gfx.TextureMap:
        """
        Makes the ramp to draw with.

        Returns:
            The pygfx TextureMap.

        """
        colours = skinned_alive.library("skinning").heat_colours(values=np.linspace(0.0, 1.0, RAMP_STEPS))
        return gfx.TextureMap(
            gfx.Texture(colours, dim=1),
            filter="nearest",
            wrap="clamp",
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _on_preference_changed(self, preference_id: str, *args: Any) -> None:
        """
        Forgets the ramp when one of its colours changes, so it is made again.

        Args:
            preference_id: The id of the preference which changed.
            *args: Anything else the signal passes, which is not used.

        """
        if skinned_alive.library("skinning").is_heat_ramp_preference(preference_id=preference_id):
            self._ramp = None


# ----------------------------------------------------------------------------------------------------------------------
class SelectedBoneWeightsConstantSurface(SelectedBoneWeightsSurface):
    """
    Shows the same as the Selected Bone surface with no lighting, so that each colour
    is exactly that of the heat ramp from wherever it is looked at.
    """
    identifier = "mesh.selected_bone_weights_constant"
    label = "Selected Bone (Constant)"
    icon = resources.icon("surface_selected_bone_constant")
    order = 4
    is_lit = False


# ----------------------------------------------------------------------------------------------------------------------
class WeightContoursSurface(_Styled, _SelectedBone, skinned_alive.viewport.Drawable):
    """
    Shows the weights of the bone selected last as the lines of a map. There is a thin
    line for every step, a bold one at half, and a white one around everything the bone
    moves. The closer the lines are, the faster the weight changes.
    """
    identifier = "mesh.weight_contours"
    label = "Contours"
    icon = resources.icon("surface_contours")
    order = 5
    style = CONTOURS

    # ------------------------------------------------------------------------------------------------------------------
    def create_material(self) -> Any:
        """
        Makes the material to draw with.

        Returns:
            A material of the weight_shading library.

        """
        return skinned_alive.library("weight_shading").value_material(style=self.style)

    # ------------------------------------------------------------------------------------------------------------------
    def update(self) -> None:
        """
        Shows the weights of the bone.

        """
        bone, weights = self.bone_values()
        values = self.shown_values(weights=weights)

        # -- The shader reads a weight for every vertex, so there is always one
        count = max(self.item().trait("mesh").vertex_count(), 1)
        self.material.set_values(values=values if len(values) else np.zeros(count, dtype=np.float32))
        if bone is not None:
            self.material.set_colour(colour=skinned_alive.library("skinning").bone_colour(bone=bone))
        self.drawable("mesh").set_material(material=self.material)

    # ------------------------------------------------------------------------------------------------------------------
    def shown_values(self, weights: np.ndarray) -> np.ndarray:
        """
        Gives what the style is given for each vertex, which is the weight itself.

        Args:
            weights: The weight of the bone on each vertex.

        Returns:
            A value for each.

        """
        return weights


# ----------------------------------------------------------------------------------------------------------------------
class WeightBandsSurface(WeightContoursSurface):
    """
    Shows the weights of the bone selected last with one flat colour of the heat ramp
    for each step, and a bold line at half. Where the bone has no weight it is grey.
    """
    identifier = "mesh.weight_bands"
    label = "Stepped Bands"
    icon = resources.icon("surface_bands")
    order = 6
    style = BANDS


# ----------------------------------------------------------------------------------------------------------------------
class AnyBoneWeightSurface(WeightContoursSurface):
    """
    Shows which vertices the bone selected last has any weight on, however little, in
    flat red. The others are navy, as is everything when no bone is selected.
    """
    identifier = "mesh.any_bone_weight"
    label = "Any Weight"
    icon = resources.icon("surface_any_weight")
    order = 7
    style = ANY_WEIGHT

    # ------------------------------------------------------------------------------------------------------------------
    def shown_values(self, weights: np.ndarray) -> np.ndarray:
        """
        Gives whether each vertex has weight, so that the least of it shows as much as
        all of it.

        Args:
            weights: The weight of the bone on each vertex.

        Returns:
            1 for each vertex with weight, and 0 for each without.

        """
        return (weights > 0.0).astype(np.float32)


# ----------------------------------------------------------------------------------------------------------------------
class BoneTerritoriesSurface(_Styled, _SkinValues, skinned_alive.viewport.Drawable):
    """
    Shows which bone has the most weight everywhere, as the countries of a map. The
    colour is paler where the bone has less of it, with thin lines at three quarters
    and nearly all.
    """
    identifier = "mesh.bone_territories"
    label = "Territories"
    icon = resources.icon("surface_territories")
    order = 8
    style = TERRITORIES
    has_pattern = False

    # ------------------------------------------------------------------------------------------------------------------
    def connect(self) -> None:
        """
        Forgets how the bones looked.

        """
        super().connect()
        self._bones: list | None = None
        self._rest: Any = None

    # ------------------------------------------------------------------------------------------------------------------
    def create_material(self) -> Any:
        """
        Makes the material to draw with.

        Returns:
            A material of the weight_shading library.

        """
        return skinned_alive.library("weight_shading").bones_material(
            style=self.style,
            has_pattern=self.has_pattern,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def update(self) -> None:
        """
        Shows the weights of every bone.

        """
        skinning = skinned_alive.library("skinning")
        skins = skinning.evaluated_skins(mesh=self.item())
        if not skins:
            return

        # -- The skin holds no vertices until it is given weights
        mesh = self.item().trait("mesh")
        weights = skins[0].resolved_weights_array()
        missing = mesh.vertex_count() - len(weights)
        if missing > 0:
            weights = np.pad(weights, ((0, missing), (0, 0)))

        # -- How bones look is kept while painting, or they would swap patterns as
        # -- they come to share vertices
        bones = skins[0].bones()
        if bones and bones != self._bones:
            colours = [
                skinning.bone_colour(bone=bone) if bone is not None else (0.42, 0.42, 0.42)
                for bone in bones
            ]
            colours, patterns = skinned_alive.library("weight_shading").bone_looks(
                colours=colours,
                weights=weights,
            )
            self.material.set_bones(
                colours=colours,
                patterns=patterns,
            )
            self._bones = bones

        rest = mesh.get_mesh_data().positions
        if self.has_pattern and rest is not self._rest and len(rest):
            self.material.set_rest_positions(positions=rest)
            self._rest = rest

        self.material.set_weights(weights=weights)
        self.drawable("mesh").set_material(material=self.material)


# ----------------------------------------------------------------------------------------------------------------------
class BoneShareDotsSurface(BoneTerritoriesSurface):
    """
    Shows how the weight is shared, with no colours mixed. The bone with the most is
    all around, and the others are dots on it, whose areas are their shares.
    """
    identifier = "mesh.bone_share_dots"
    label = "Share Dots"
    icon = resources.icon("surface_share_dots")
    order = 9
    style = SHARE_DOTS
    has_pattern = True


# ----------------------------------------------------------------------------------------------------------------------
class BonePatternsSurface(BoneTerritoriesSurface):
    """
    Shows each bone with a pattern as well as a colour, so that they can be told apart
    by more than the hue. Where bones share the weight there are large dots of one
    pattern in the other, whose areas are their shares.
    """
    identifier = "mesh.bone_patterns"
    label = "Bone Patterns"
    icon = resources.icon("surface_patterns")
    order = 10
    style = BONE_PATTERNS
    has_pattern = True


# ----------------------------------------------------------------------------------------------------------------------
class LayerMaskSurface(_SkinValues, skinned_alive.viewport.Drawable):
    """
    Shows the mask of the active layer, from black where the layer is hidden to
    white where all of it shows. The base layer has no mask, and so is white.
    """
    identifier = "mesh.layer_mask"
    label = "Layer Mask"
    icon = resources.icon("surface_layer_mask")
    order = 11
    slot = "mesh.surface"
    priority = 5
    default = False
    required_drawables = ["mesh"]
    required_libraries = ["skinning"]

    # ------------------------------------------------------------------------------------------------------------------
    def update(self) -> None:
        """
        Shows the mask.

        """
        skins = skinned_alive.library("skinning").evaluated_skins(mesh=self.item())
        if not skins:
            return

        # -- The skin holds no vertices until it is given weights, and those it
        # -- does not hold are not hidden
        mask = skins[0].layer_mask()
        values = np.ones(max(self.item().trait("mesh").vertex_count(), len(mask)), dtype=np.float32)
        values[:len(mask)] = mask
        self.drawable("mesh").set_vertex_scalars(
            values=values,
            ramp=gfx.cm.gray,
        )

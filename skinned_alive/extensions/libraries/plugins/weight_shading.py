"""
Draws weights on a mesh with more than a colour per vertex: lines, bands, dots and
patterns, which are worked out for every pixel.

A surface makes a material here with a few lines of WGSL, which is the language of
pygfx shaders, gives it the weights, and hands it to MeshDraw.set_material. There are
two kinds. A value material shows one weight per vertex, and its WGSL holds:

    fn value_style(weight: f32, change: f32) -> vec3<f32>

where change is how much the weight differs from one pixel to the next. A bones
material shows the weights of every bone, and its WGSL holds:

    fn bones_style(at: Pattern) -> vec3<f32>

where the bones of the pixel are in entries, from 0 to entry_count, with the most
weight first. Both give the colour before it is lit, as sRGB. What they can use is in
HELPERS, BONES and PATTERNS below.

How the code gets into the shader of pygfx is in skinned_alive.viewport.pixel_materials.
"""
from typing import Any

import numpy as np
import pygfx as gfx

import skinned_alive.viewport
from skinned_alive import preferences

LINE_WIDTH = "viewport.weights.line_width"
STEPS = "viewport.weights.steps"
PATTERN_SIZE = "viewport.weights.pattern_size"

# -- Weights up to this are not drawn
LEAST_WEIGHT = 1e-4

# -- How many bones can share one pixel, from all three vertices of its triangle. The
# -- last place is for all of those there is no room for, which are the smallest and are
# -- shown as one grey share. More makes every pixel slower, even where it is not used.
MOST_BONES = 12

# -- How finely weights are kept, as steps from 0 to 1
WEIGHT_STEPS = 2 ** 20 - 1

# -- How many patterns the shader has
PATTERN_COUNT = 7

HELPERS = """
const UNWEIGHTED = vec3<f32>(0.42, 0.42, 0.42);
const CLAY = vec3<f32>(0.62, 0.63, 0.66);

// How many pixels of the screen buffer there are to one of the user interface
fn pixel_ratio() -> f32 {
    return u_stdinfo.physical_size.x / u_stdinfo.logical_size.x;
}

// How much of the pixel is covered by the line where a value is at a level. The width
// is in pixels, before the preference for it.
fn line_cover(value: f32, change: f32, level: f32, width: f32) -> f32 {
    if (change < 1e-5) { return 0.0; }
    let half_width = 0.5 * max(width * u_material.line_width * pixel_ratio(), 1.0);
    return 1.0 - smoothstep(half_width - 0.5, half_width + 0.5, abs(value - level) / change);
}

// How much of the pixel is where a value is over a level
fn over_cover(value: f32, change: f32, level: f32) -> f32 {
    return clamp((value - level) / max(change, 1e-5) + 0.5, 0.0, 1.0);
}

// The lines between the steps of a weight, which fade out where they would run together
fn step_cover(weight: f32, change: f32, width: f32) -> f32 {
    let steps = u_material.steps;
    let level = round(weight * steps) / steps;
    if (level < 0.5 / steps || level > 1.0 - 0.5 / steps) { return 0.0; }
    let gap = 1.0 / (steps * max(change, 1e-5) * pixel_ratio());
    return clamp((gap - 3.0) / 5.0, 0.0, 1.0) * line_cover(weight, change, level, width);
}

// The colour of the heat ramp for a weight
fn heat(weight: f32) -> vec3<f32> {
    let at = clamp(weight, 0.0, 1.0) * 3.0;
    if (at < 1.0) { return mix(u_material.heat_1.rgb, u_material.heat_2.rgb, at); }
    if (at < 2.0) { return mix(u_material.heat_2.rgb, u_material.heat_3.rgb, at - 1.0); }
    return mix(u_material.heat_3.rgb, u_material.heat_4.rgb, at - 2.0);
}
"""

BONES = """
// A bone which moves the pixel. The change is that of its weight to the next pixel
// across and down. The bone is -1 for all those which there was no room for.
struct Entry {
    bone: i32,
    weight: f32,
    change: vec2<f32>,
};
var<private> entries: array<Entry, MOST_BONES>;
var<private> entry_count: i32;

fn bone_colour(bone: i32) -> vec3<f32> {
    if (bone < 0) { return UNWEIGHTED; }
    return load_s_bones(bone).rgb;
}

fn add_entry(bone: i32, weight: f32, change: vec2<f32>) {
    for (var i = 0; i < entry_count; i++) {
        if (entries[i].bone == bone) {
            entries[i].weight += weight;
            entries[i].change += change;
            return;
        }
    }
    if (entry_count < MOST_BONES - 1) {
        entries[entry_count] = Entry(bone, weight, change);
        entry_count++;
    } else if (entry_count == MOST_BONES - 1) {
        entries[entry_count] = Entry(-1, weight, change);
        entry_count++;
    } else {
        entries[MOST_BONES - 1].weight += weight;
        entries[MOST_BONES - 1].change += change;
    }
}

fn read_entries(corners: vec3<i32>, near: vec3<f32>, across: vec3<f32>, down: vec3<f32>) {
    entry_count = 0;
    var first = vec3<i32>(0);
    var count = vec3<i32>(0);
    for (var c = 0; c < 3; c++) {
        first[c] = i32(load_s_offsets(corners[c]));
        count[c] = i32(load_s_offsets(corners[c] + 1)) - first[c];
    }

    // The largest of every vertex come first, so any left out are the smallest
    let most = max(count.x, max(count.y, count.z));
    for (var rank = 0; rank < most; rank++) {
        for (var c = 0; c < 3; c++) {
            if (rank < count[c]) {
                let entry = load_s_weights(first[c] + rank);
                add_entry(i32(entry.x), entry.y * near[c], entry.y * vec2<f32>(across[c], down[c]));
            }
        }
    }
}

// What a bone is sorted by. With a lean, some bones count as very slightly more, so that
// all the pixels of a dot agree on two with the same weight in spite of rounding.
fn sort_weight(entry: Entry, away: vec2<f32>, lean: f32) -> f32 {
    return entry.weight + dot(entry.change, away) + lean * fract(f32(entry.bone) * 0.618034);
}

// Puts those with the most weight first, as it is some pixels away from here
fn sort_entries(away: vec2<f32>, lean: f32) {
    for (var i = 1; i < entry_count; i++) {
        let entry = entries[i];
        let weight = sort_weight(entry, away, lean);
        var j = i - 1;
        while (j >= 0 && sort_weight(entries[j], away, lean) < weight) {
            entries[j + 1] = entries[j];
            j--;
        }
        entries[j + 1] = entry;
    }
}
"""

PATTERNS = """
// Where the pixel is on the squares which patterns are drawn on, and how far that is
// from the next pixel across and down
struct Pattern {
    position: vec2<f32>,
    across: vec2<f32>,
    down: vec2<f32>,
};

// Four places in the pixel, which are drawn and averaged for smooth edges
const TAPS = array<vec2<f32>, 4>(
    vec2<f32>(-0.125, -0.375),
    vec2<f32>(0.375, -0.125),
    vec2<f32>(0.125, 0.375),
    vec2<f32>(-0.375, 0.125),
);

fn tapped(at: Pattern, tap: vec2<f32>) -> vec2<f32> {
    return at.position + at.across * tap.x + at.down * tap.y;
}

// From the middle of the nearest dot, with every other row moved along by half
fn from_dot(position: vec2<f32>) -> vec2<f32> {
    let row = floor(position.y);
    let shift = 0.5 * (row - 2.0 * floor(row * 0.5));
    return vec2<f32>(fract(position.x + shift), fract(position.y)) - 0.5;
}

// Sorts the bones by their weights in the middle of the dot, so that all of a dot
// agrees on which bone it is on
fn sort_for_dot(at: Pattern) {
    let area = at.across.x * at.down.y - at.across.y * at.down.x;
    if (abs(area) < 1e-9) { return; }
    let to = -from_dot(at.position);
    sort_entries(vec2<f32>(
        (to.x * at.down.y - to.y * at.down.x) / area,
        (to.y * at.across.x - to.x * at.across.y) / area,
    ), 0.005);
}

// The bone at a place in a dot. The area each has is its share of the weight, with the
// smallest in the middle and the largest all around.
fn bone_in_dot(offset: vec2<f32>, tap: vec2<f32>) -> i32 {
    var total = 0.0;
    for (var i = 0; i < entry_count; i++) {
        total += max(entries[i].weight + dot(entries[i].change, tap), 0.0);
    }
    let share = min(dot(offset, offset) * 3.14159265, 1.0) * total;
    var sum = 0.0;
    for (var i = entry_count - 1; i > 0; i--) {
        sum += max(entries[i].weight + dot(entries[i].change, tap), 0.0);
        if (share < sum) { return entries[i].bone; }
    }
    return entries[0].bone;
}

// Whether a place is on the light part of the pattern of a bone
fn pattern_of(bone: i32, position: vec2<f32>) -> f32 {
    if (bone < 0) { return 0.5; }
    let square = fract(position);
    switch (i32(load_s_bones(bone).w)) {
        case 0: { return step(0.5, fract(position.x + position.y)); }
        case 1: { return step(length(from_dot(position)), 0.3); }
        case 2: { return step(0.5, square.y); }
        case 3: { return abs(step(0.5, square.x) - step(0.5, square.y)); }
        case 4: { return step(0.5, fract(position.x - position.y)); }
        case 5: { return max(step(0.72, square.x), step(0.72, square.y)); }
        default: { return step(0.5, fract(position.y + 0.7 * abs(square.x - 0.5))); }
    }
}
"""

# -- pick_coords says how near the pixel is to each corner of its triangle
READ_VALUE = """
    let weight_corners = load_s_triangles(i32(varyings.pick_idx));
    var weight_here = 0.0;
    var weight_change = vec2<f32>(0.0);
    let weight_across = dpdx(varyings.pick_coords);
    let weight_down = dpdy(varyings.pick_coords);
    for (var c = 0; c < 3; c++) {
        let value = load_s_values(i32(load_s_vertex_ids(i32(weight_corners[c]))));
        weight_here += value * varyings.pick_coords[c];
        weight_change += value * vec2<f32>(weight_across[c], weight_down[c]);
    }
    let physical_albedo = srgb2physical(value_style(weight_here, length(weight_change)));
"""

READ_BONES = """
    let weight_corners = load_s_triangles(i32(varyings.pick_idx));
    var weight_vertices = vec3<i32>(0);
    for (var c = 0; c < 3; c++) {
        weight_vertices[c] = i32(load_s_vertex_ids(i32(weight_corners[c])));
    }
    let weight_across = dpdx(varyings.pick_coords);
    let weight_down = dpdy(varyings.pick_coords);
    read_entries(weight_vertices, varyings.pick_coords, weight_across, weight_down);
    sort_entries(vec2<f32>(0.0), 0.0);
    var weight_colour = UNWEIGHTED;
"""

STYLE_PLAIN = """
    if (entry_count > 0) { weight_colour = bones_style(); }
    let physical_albedo = srgb2physical(weight_colour);
"""

# -- Patterns are drawn on the mesh at rest, so that they stay where they are on it when
# -- it is posed. They are doubled or halved to stay about as large on the screen, and one
# -- size fades into the next.
STYLE_PATTERN = """
    var rest = vec3<f32>(0.0);
    var rest_across = vec3<f32>(0.0);
    var rest_down = vec3<f32>(0.0);
    for (var c = 0; c < 3; c++) {
        let corner = load_s_rest(weight_vertices[c]);
        rest += corner * varyings.pick_coords[c];
        rest_across += corner * weight_across[c];
        rest_down += corner * weight_down[c];
    }

    // Flat on whichever plane the surface is closest to at rest
    let facing = abs(cross(rest_across, rest_down));
    var pattern = Pattern(rest.xy, rest_across.xy, rest_down.xy);
    if (facing.x > facing.y && facing.x > facing.z) {
        pattern = Pattern(rest.zy, rest_across.zy, rest_down.zy);
    } else if (facing.y > facing.z) {
        pattern = Pattern(rest.xz, rest_across.xz, rest_down.xz);
    }

    let pattern_clip = u_stdinfo.projection_transform * u_stdinfo.cam_transform * vec4<f32>(varyings.world_pos, 1.0);
    let pixels_per_unit = abs(u_stdinfo.projection_transform[1][1]) * 0.5 * u_stdinfo.logical_size.y
        * length(u_wobject.world_transform[0].xyz) / max(abs(pattern_clip.w), 1e-6);
    let pattern_level = log2(max(pixels_per_unit / u_material.pattern_size, 1e-6));
    let pattern_scale = exp2(floor(pattern_level));
    let pattern_fade = smoothstep(0.85, 1.0, fract(pattern_level));
    if (entry_count > 0) {
        let coarse = Pattern(
            pattern.position * pattern_scale, pattern.across * pattern_scale, pattern.down * pattern_scale,
        );
        weight_colour = bones_style(coarse);
        if (pattern_fade > 0.0) {
            let fine = Pattern(coarse.position * 2.0, coarse.across * 2.0, coarse.down * 2.0);
            weight_colour = mix(weight_colour, bones_style(fine), pattern_fade);
        }
    }
    let physical_albedo = srgb2physical(weight_colour);
"""


# ----------------------------------------------------------------------------------------------------------------------
class WeightMaterial(skinned_alive.viewport.pixel_materials.PixelMaterial):
    """
    What both kinds of material have in common, which is the settings the user has.
    Make one with the library.
    """
    uniform_type = dict(
        gfx.MeshPhongMaterial.uniform_type,
        line_width="f4",
        steps="f4",
        pattern_size="f4",
        heat_1="4xf4",
        heat_2="4xf4",
        heat_3="4xf4",
        heat_4="4xf4",
    )

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, style: str):
        """
        Makes the material.

        Args:
            style: The WGSL of the style.

        """
        super().__init__(specular="#222222", shininess=20)
        self.style = style
        self.read_preferences()

    # ------------------------------------------------------------------------------------------------------------------
    def read_preferences(self) -> None:
        """
        Uses the preferences as they are now.

        """
        uniforms = self.uniform_buffer
        uniforms.data["line_width"] = max(preferences.get_preference(preference_id=LINE_WIDTH), 0.0)
        uniforms.data["steps"] = min(max(int(preferences.get_preference(preference_id=STEPS)), 2), 100)
        uniforms.data["pattern_size"] = max(preferences.get_preference(preference_id=PATTERN_SIZE), 2.0)
        for number, colour in enumerate(skinned_alive.library("skinning").heat_ramp(), start=1):
            uniforms.data[f"heat_{number}"] = colour
        uniforms.update_full()


# ----------------------------------------------------------------------------------------------------------------------
class ValueMaterial(WeightMaterial):
    """
    Shows one weight per vertex, such as that of the selected bone.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, style: str):
        """
        Makes the material, with no weight anywhere.

        Args:
            style: The WGSL of the style, which holds value_style.

        """
        super().__init__(style=style)
        self.set_values(values=np.zeros(1, dtype=np.float32))

    # ------------------------------------------------------------------------------------------------------------------
    def set_values(self, values: np.ndarray) -> None:
        """
        Changes the weights.

        Args:
            values: The weight of each vertex.

        """
        self.write_buffer(name="weight_values", rows=np.asarray(values, dtype=np.float32))

    # ------------------------------------------------------------------------------------------------------------------
    def set_colour(self, colour: Any) -> None:
        """
        Changes the colour of the material, which the style can read as
        u_material.color.

        Args:
            colour: The colour, as red, green and blue from 0 to 1.

        """
        self.color = tuple(colour)

    # ------------------------------------------------------------------------------------------------------------------
    def bindings(self) -> dict[str, gfx.Buffer]:
        """
        Gives what the shader reads.

        Returns:
            {name in the shader: the buffer}.

        """
        return {"s_values": self._store.weight_values}

    # ------------------------------------------------------------------------------------------------------------------
    def code(self) -> tuple[str, str]:
        """
        Gives the WGSL of the material.

        Returns:
            (what goes before the shader of a pixel, what gives the colour in it).

        """
        return HELPERS + self.style, READ_VALUE


# ----------------------------------------------------------------------------------------------------------------------
class BonesMaterial(WeightMaterial):
    """
    Shows the weights of every bone. Each vertex has a list of only the bones which
    move it, so there is no limit on how many that is.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, style: str, has_pattern: bool):
        """
        Makes the material, with no weight anywhere.

        Args:
            style: The WGSL of the style, which holds bones_style.
            has_pattern: True if it draws a pattern. Then bones_style is given a
                Pattern, and set_rest_positions must be used. Otherwise it is given
                nothing.

        """
        super().__init__(style=style)
        self.has_pattern = has_pattern
        self.set_weights(weights=np.zeros((1, 0), dtype=np.float32))
        self.set_bones(colours=np.zeros((1, 3)), patterns=np.zeros(1))
        self.set_rest_positions(positions=np.zeros((1, 3)))

    # ------------------------------------------------------------------------------------------------------------------
    def set_weights(self, weights: np.ndarray) -> None:
        """
        Changes the weights.

        Args:
            weights: An array with a row for each vertex and a column for each bone.

        """
        rows, bones = np.nonzero(weights > LEAST_WEIGHT)
        found = np.clip(weights[rows, bones], 0.0, 1.0)

        # -- By vertex, and then with the largest first. All of it goes in one number,
        # -- as sorting those is many times faster than sorting by two things.
        lightness = WEIGHT_STEPS - np.rint(found * float(WEIGHT_STEPS)).astype(np.int64)
        keys = np.sort((rows.astype(np.int64) << 40) | (lightness << 20) | bones)
        entries = np.empty((len(keys), 2), dtype=np.float32)
        entries[:, 0] = keys & 0xFFFFF
        entries[:, 1] = (WEIGHT_STEPS - ((keys >> 20) & 0xFFFFF)) / WEIGHT_STEPS
        offsets = np.zeros(len(weights) + 1, dtype=np.uint32)
        offsets[1:] = np.cumsum(np.bincount(rows, minlength=len(weights)))
        self.write_buffer(name="weight_offsets", rows=offsets)
        self.write_buffer(name="weight_entries", rows=entries, spare=0.5)

    # ------------------------------------------------------------------------------------------------------------------
    def set_bones(self, colours: np.ndarray, patterns: np.ndarray) -> None:
        """
        Changes how the bones look.

        Args:
            colours: The red, green and blue of each bone, from 0 to 1.
            patterns: The number of the pattern of each, below PATTERN_COUNT.

        """
        self.write_buffer(name="bone_looks", rows=np.column_stack([colours, patterns]).astype(np.float32))

    # ------------------------------------------------------------------------------------------------------------------
    def set_rest_positions(self, positions: np.ndarray) -> None:
        """
        Changes where the vertices are at rest, which patterns are drawn on.

        Args:
            positions: The position of each vertex, in the space of the mesh.

        """
        self.write_buffer(name="rest_positions", rows=np.asarray(positions, dtype=np.float32))

    # ------------------------------------------------------------------------------------------------------------------
    def bindings(self) -> dict[str, gfx.Buffer]:
        """
        Gives what the shader reads.

        Returns:
            {name in the shader: the buffer}.

        """
        found = {
            "s_offsets": self._store.weight_offsets,
            "s_weights": self._store.weight_entries,
            "s_bones": self._store.bone_looks,
        }
        if self.has_pattern:
            found["s_rest"] = self._store.rest_positions
        return found

    # ------------------------------------------------------------------------------------------------------------------
    def code(self) -> tuple[str, str]:
        """
        Gives the WGSL of the material.

        Returns:
            (what goes before the shader of a pixel, what gives the colour in it).

        """
        before = HELPERS + BONES.replace("MOST_BONES", str(MOST_BONES))
        if self.has_pattern:
            before += PATTERNS
        return before + self.style, READ_BONES + (STYLE_PATTERN if self.has_pattern else STYLE_PLAIN)


# ----------------------------------------------------------------------------------------------------------------------
class WeightShadingLibrary(skinned_alive.Library):
    """
    Makes the materials which draw weights as lines, bands, dots and patterns. See the
    top of this file for how to write a style.
    """
    identifier = "weight_shading"
    required_libraries = ["skinning"]

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=LINE_WIDTH,
            label="Weight Line Width",
            default_value=1.0,
            ui_type="float",
        ),
        skinned_alive.preferences.Preference(
            preference_id=STEPS,
            label="Weight Steps",
            default_value=10,
            ui_type="int",
        ),
        skinned_alive.preferences.Preference(
            preference_id=PATTERN_SIZE,
            label="Weight Pattern Size",
            default_value=10.0,
            ui_type="float",
        ),
    ]

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def value_material(style: str) -> ValueMaterial:
        """
        Makes a material which shows one weight per vertex.

        Args:
            style: The WGSL of the style, which holds value_style.

        Returns:
            The material. Give it weights with set_values and set_colour.

        """
        return ValueMaterial(style=style)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def bones_material(style: str, has_pattern: bool = False) -> BonesMaterial:
        """
        Makes a material which shows the weights of every bone.

        Args:
            style: The WGSL of the style, which holds bones_style.
            has_pattern: True if it draws a pattern on the surface.

        Returns:
            The material. Give it weights with set_weights and set_bones, and with a
            pattern set_rest_positions.

        """
        return BonesMaterial(
            style=style,
            has_pattern=has_pattern,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def is_preference(preference_id: str) -> bool:
        """
        Says whether a preference changes how the materials look.

        Args:
            preference_id: The id of the preference.

        Returns:
            True if read_preferences should be used on them.

        """
        return (
            preference_id in (LINE_WIDTH, STEPS, PATTERN_SIZE)
            or skinned_alive.library("skinning").is_heat_ramp_preference(preference_id=preference_id)
        )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def bone_looks(colours: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Tells bones which share vertices apart. Each is given a pattern which those
        around it do not have, as far as there are enough. One with nearly the same
        hue as another beside it is made darker or paler.

        Args:
            colours: The red, green and blue of each bone, from 0 to 1.
            weights: An array with a row for each vertex and a column for each bone.

        Returns:
            (the colour of each bone, the number of the pattern of each).

        """
        colours = np.array(colours, dtype=np.float64).reshape(-1, 3)
        used = (weights > LEAST_WEIGHT).astype(np.float32)
        shares = (used.T @ used) > 0
        variants = np.stack([colours, colours * 0.5, colours * 0.45 + 0.55], axis=1)
        patterns = np.zeros(len(colours), dtype=np.int64)
        totals = np.zeros(PATTERN_COUNT, dtype=np.int64)

        for bone in range(len(colours)):
            beside = np.flatnonzero(shares[bone, :bone])
            taken = np.bincount(patterns[beside], minlength=PATTERN_COUNT)

            # -- The least used by those beside it, and then by any
            patterns[bone] = np.lexsort((totals, taken))[0]
            totals[patterns[bone]] += 1

            if len(beside):
                apart = np.linalg.norm(variants[bone][:, None] - colours[beside][None], axis=2).min(axis=1)
                if apart[0] < 0.35:
                    colours[bone] = variants[bone][int(np.argmax(apart))]
        return colours, patterns

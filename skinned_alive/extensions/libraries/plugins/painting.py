"""
What the painting tools share: the settings of the paint, the maths of each mode, and
the strokes which put it on a skin. It also spreads weight along several bones, which
the tools for gradients share.
"""
from collections.abc import Iterable
from typing import Any, NamedTuple

import numpy as np
from scipy import sparse

import skinned_alive
from skinned_alive import preferences

# -- What the paint does to a weight, or to a mask
REPLACE = "replace"
ADD = "add"
REMOVE = "remove"
SCALE = "scale"
SMOOTH = "smooth"

# -- What is painted
WEIGHTS = "weights"
MASK = "mask"

# -- A value which would change by no more than this is left alone
EPSILON = 1e-6

# -- What a gradient does with the weight a vertex has on other bones
BLEND_REPLACE = "replace"
BLEND_WITHIN = "within"

# -- A vertex with no more than this on the bones of a gradient has nothing to share
# -- out within them
NO_WEIGHT = 1e-9

# -- {value: (what the user sees it called, how much the later of two bones has by how
# -- far it is from the earlier one, which is 0 there and 1 at the later)}
CURVES = {
    "linear": ("Linear", lambda u: u),
    "smooth": ("Smooth", lambda u: u ** 2 * (3.0 - 2.0 * u)),
    "smoother": ("Smoother", lambda u: u ** 3 * (u * (6.0 * u - 15.0) + 10.0)),
    "ease_in": ("Ease In", lambda u: u ** 3),
    "ease_out": ("Ease Out", lambda u: 1.0 - (1.0 - u) ** 3),
    "step": ("Step", lambda u: np.where(u < 0.5, 0.0, 1.0)),
}


# ----------------------------------------------------------------------------------------------------------------------
class PaintSettings(NamedTuple):
    """
    What the paint does. Get those the user chose from PaintingLibrary.settings.
    """
    target: str = WEIGHTS
    mode: str = REPLACE
    strength: float = 1.0
    value: float = 1.0
    factor: float = 0.5


# ----------------------------------------------------------------------------------------------------------------------
class PaintStroke:
    """
    Paint going on to the active layer of one skin. Each dab is shown but not
    recorded, and the whole stroke is one edit once it is committed:

        stroke = library.stroke(skin=skin, bone=bone, target="weights")
        stroke.dab(vertices=vertices, falloff=falloff, settings=settings)
        stroke.commit()

    The bones and the layers of the skin must not change until it is over. Make one
    with PaintingLibrary.stroke.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, skin: Any, bone: Any, target: str, averages: sparse.csr_array):
        """
        Notes the skin as it is.

        Args:
            skin: The skin trait.
            bone: The bone to paint, or None when only smoothing or painting a mask.
            target: What is painted, WEIGHTS or MASK.
            averages: What PaintingLibrary.neighbour_averages gives for the mesh.

        """
        self.skin = skin
        self._layer_name = skin.active_layer()
        self._bone = bone
        self._averages = averages
        self._skinning = skinned_alive.library("skinning")
        self._touched = np.zeros(averages.shape[0], dtype=bool)
        self._held_back = np.zeros(averages.shape[0], dtype=bool)

        self._mask = None
        self._preview = None
        if target == MASK:
            self._mask = self._padded_mask()
            return

        self._preview = self._skinning.preview(
            skin=skin,
            bones=[bone] if bone is not None else [],
        )
        self._bones = [
            each
            for each in skin.bones()
            if each is not None
        ]
        self._sums_to_one = skin.layer_sums_to_one(self._layer_name)

        # -- The weights of the layers below show through a vertex which this layer
        # -- has no weights on yet, so those are what it is painted from. They stay as
        # -- they were at the start until the vertex is painted.
        self._see_through = None
        if self._sums_to_one and self._layer_name != skin.base_layer:
            self._see_through = skin.resolved_weights_array()

    # ------------------------------------------------------------------------------------------------------------------
    def dab(self, vertices: np.ndarray, falloff: float | np.ndarray, settings: PaintSettings) -> np.ndarray:
        """
        Puts paint on some vertices, on top of what this stroke already did.

        Args:
            vertices: The vertex ids, each given once.
            falloff: How much of the strength they get, from 0.0 to 1.0, either for
                all of them or one per vertex.
            settings: What the paint does.

        Returns:
            The vertices which were held back from having what was asked for.

        """
        amounts = np.broadcast_to(np.asarray(falloff, dtype=np.float32) * settings.strength, len(vertices))
        reached = amounts > 0.0
        vertices, amounts = np.asarray(vertices, dtype=np.int64)[reached], amounts[reached]
        if not len(vertices):
            return vertices

        with skinned_alive.undo_suspended():
            if self._mask is not None:
                changed, held_back = self._dab_mask(vertices=vertices, amounts=amounts, settings=settings)
            elif settings.mode == SMOOTH:
                changed, held_back = self._smooth_weights(vertices=vertices, amounts=amounts)
            else:
                changed, held_back = self._dab_bone(vertices=vertices, amounts=amounts, settings=settings)

        self._touched[changed] = True
        self._held_back[changed] = False
        self._held_back[held_back] = True
        return held_back

    # ------------------------------------------------------------------------------------------------------------------
    def commit(self) -> tuple[int, int]:
        """
        Ends the stroke and records it. Do this for each skin inside one undo chunk.

        Returns:
            How many vertices were painted, and how many of them were held back by
            the last dab on them.

        """
        vertices = np.flatnonzero(self._touched)
        counts = len(vertices), int(np.count_nonzero(self._held_back))
        if self._mask is not None:
            values = self._padded_mask()[vertices]
            self.cancel()
            if len(vertices):
                self.skin.edit_layer_mask(
                    vertices=vertices,
                    values=values,
                    layer_name=self._layer_name,
                )
            return counts

        rows = self.skin.weights_for(
            vertices=vertices,
            bones=self._bones,
            layer_name=self._layer_name,
        )
        self.cancel()
        if len(vertices):
            self._write(vertices=vertices, rows=rows)
        return counts

    # ------------------------------------------------------------------------------------------------------------------
    def cancel(self) -> None:
        """
        Puts the skin back as it was before the stroke, recording nothing.

        """
        if self._preview is not None:
            self._preview.finish()
            return

        vertices = np.flatnonzero(self._touched)
        with skinned_alive.undo_suspended():
            self.skin.edit_layer_mask(
                vertices=vertices,
                values=self._mask[vertices],
                layer_name=self._layer_name,
            )

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _padded_mask(self) -> np.ndarray:
        """
        Gives the mask of the layer for every vertex of the mesh.

        Returns:
            The values, with 1.0 for a vertex the skin does not hold yet.

        """
        mask = self.skin.layer_mask(layer_name=self._layer_name)
        return np.pad(mask, (0, max(self._averages.shape[0] - len(mask), 0)), constant_values=1.0)

    # ------------------------------------------------------------------------------------------------------------------
    def _write(self, vertices: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """
        Gives some vertices all of their weights. Only bones with something to
        change are given, as there may be hundreds which are nowhere near.

        Args:
            vertices: The vertex ids.
            rows: The weights, with a column for each bone.

        Returns:
            The vertices which were held back.

        """
        before = self.skin.weights_for(
            vertices=vertices,
            bones=self._bones,
            layer_name=self._layer_name,
        )
        is_used = rows.any(axis=0) | before.any(axis=0)
        return self.skin.edit_weights(
            vertices=vertices,
            bones=[
                bone
                for bone, used in zip(self._bones, is_used)
                if used
            ],
            weights=rows[:, is_used],
            layer_name=self._layer_name,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _rows(self, vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Gives the weights to paint from.

        Args:
            vertices: The vertex ids.

        Returns:
            The weights with a column for each bone, and whether each vertex had
            none on the layer, so that they came from the layers below.

        """
        rows = self.skin.weights_for(
            vertices=vertices,
            bones=self._bones,
            layer_name=self._layer_name,
        )
        is_empty = ~rows.any(axis=1)
        if self._see_through is not None and is_empty.any():
            # -- The preview added its bone at the end, so the columns are the same
            columns = [
                self.skin.bone_index(bone=bone)
                for bone in self._bones
            ]
            held = is_empty & (vertices < len(self._see_through))
            rows[held] = self._see_through[vertices[held]][:, columns]
        return rows, is_empty

    # ------------------------------------------------------------------------------------------------------------------
    def _dab_mask(self, vertices: np.ndarray, amounts: np.ndarray, settings: PaintSettings) -> tuple:
        """
        Puts paint on the mask.

        Args:
            vertices: The vertex ids.
            amounts: The strength on each.
            settings: What the paint does.

        Returns:
            The vertices it was for, and those which were held back.

        """
        mask = self._padded_mask()
        if settings.mode == SMOOTH:
            values = mask[vertices] + amounts * (self._averages[vertices] @ mask - mask[vertices])
        else:
            values = painted_values(values=mask[vertices], amounts=amounts, settings=settings)

        changes = np.abs(values - mask[vertices]) > EPSILON
        return vertices[changes], self.skin.edit_layer_mask(
            vertices=vertices[changes],
            values=np.clip(values[changes], 0.0, 1.0),
            layer_name=self._layer_name,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _dab_bone(self, vertices: np.ndarray, amounts: np.ndarray, settings: PaintSettings) -> tuple:
        """
        Puts paint on the weights of the painted bone. What it gains or loses is
        shared with the others by the skin.

        Args:
            vertices: The vertex ids.
            amounts: The strength on each.
            settings: What the paint does.

        Returns:
            The vertices it was for, and those which were held back.

        """
        rows, is_empty = self._rows(vertices=vertices)
        before = rows[:, self._bones.index(self._bone)]
        values = painted_values(values=before, amounts=amounts, settings=settings)

        # -- A vertex which would stay the same is not brought on to the layer
        changes = np.abs(values - before) > EPSILON
        vertices, rows, values = vertices[changes], rows[changes], values[changes]
        is_empty = is_empty[changes] & rows.any(axis=1)
        if is_empty.any():
            self._write(vertices=vertices[is_empty], rows=rows[is_empty])

        return vertices, self.skin.edit_weights(
            vertices=vertices,
            bones=[self._bone],
            weights=values[:, np.newaxis],
            layer_name=self._layer_name,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _smooth_weights(self, vertices: np.ndarray, amounts: np.ndarray) -> tuple:
        """
        Moves the weights of some vertices toward the average of them and their
        neighbours, all read from before any are changed.

        Args:
            vertices: The vertex ids.
            amounts: How far to move each.

        Returns:
            The vertices it was for, and those which were held back.

        """
        # -- Only read the vertices and their neighbours
        averages = self._averages[vertices].tocoo()
        region, columns = np.unique(np.concatenate([vertices, averages.col]), return_inverse=True)
        rows, _ = self._rows(vertices=region)
        before = rows[columns[:len(vertices)]]
        average = sparse.csr_array(
            (averages.data, (averages.row, columns[len(vertices):])),
            shape=(len(vertices), len(region)),
        ) @ rows
        after = before + amounts[:, np.newaxis] * (average - before)

        # -- An even area stays exactly as it is
        changes = (np.abs(after - before) > EPSILON).any(axis=1)
        vertices, after = vertices[changes], after[changes]
        if self._sums_to_one:
            vertices, after = self._fitted(vertices=vertices, rows=after)
        return vertices, self._write(vertices=vertices, rows=after)

    # ------------------------------------------------------------------------------------------------------------------
    def _fitted(self, vertices: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Makes smoothed weights fit round the locked ones and the influence limit, so
        that smoothing is never held back.

        Args:
            vertices: The vertex ids.
            rows: The smoothed weights.

        Returns:
            The vertices which can move, and their weights.

        """
        is_locked = self.skin.locked_weights_for(vertices=vertices, bones=self._bones)
        stored = self.skin.weights_for(
            vertices=vertices,
            bones=self._bones,
            layer_name=self._layer_name,
        )
        locked = np.where(is_locked, stored, 0.0)
        free = np.where(is_locked, 0.0, rows)

        # -- Keep the largest there is room for beside the locked ones
        room = np.maximum(self.skin.influence_limit() - np.count_nonzero(locked, axis=1), 0)
        if (np.count_nonzero(free, axis=1) > room).any():
            order = np.argsort(-free, axis=1, kind="stable")
            ranks = np.empty_like(order)
            np.put_along_axis(ranks, order, np.arange(free.shape[1])[np.newaxis], axis=1)
            free[ranks >= room[:, np.newaxis]] = 0.0

        totals = free.sum(axis=1)
        remaining = np.maximum(1.0 - locked.sum(axis=1), 0.0)
        can_move = (totals > EPSILON) & (remaining > EPSILON)
        free = free[can_move] * (remaining[can_move] / totals[can_move])[:, np.newaxis]
        return vertices[can_move], (free + locked[can_move]).astype(np.float32)


# ----------------------------------------------------------------------------------------------------------------------
def painted_values(values: np.ndarray, amounts: np.ndarray, settings: PaintSettings) -> np.ndarray:
    """
    Works out what every mode but smooth does to some weights, or to a mask.

    Args:
        values: The values now, from 0.0 to 1.0.
        amounts: The strength on each, with any falloff.
        settings: What the paint does.

    Returns:
        The new values, from 0.0 to 1.0.

    """
    if settings.mode == REPLACE:
        result = values + amounts * (settings.value - values)
    elif settings.mode == ADD:
        result = values + amounts * settings.value
    elif settings.mode == REMOVE:
        result = values - amounts * settings.value
    elif settings.mode == SCALE:
        result = values * (1.0 - amounts * (1.0 - settings.factor))
    else:
        raise ValueError(f"There is no paint mode {settings.mode!r} which works on one value at a time")
    return np.clip(result, 0.0, 1.0).astype(np.float32)


# ----------------------------------------------------------------------------------------------------------------------
class GradientResult(NamedTuple):
    """
    What PaintingLibrary.write_gradient did, as a number of vertices.
    """

    # -- Those which were given weights, and how many of them did not get just what
    # -- was asked for
    written: int
    held_back: int

    # -- Those left alone, as they have no weight on the bones to share out
    unweighted: int


# ----------------------------------------------------------------------------------------------------------------------
def gradient_shares(places: np.ndarray, bone_count: int, curve: str) -> np.ndarray:
    """
    Shares weight between bones which are evenly spaced along a line. No more than
    two have any at each place.

    Args:
        places: How far along the line each vertex is, from 0.0 to 1.0. Those
            beyond an end are taken to be at it.
        bone_count: How many bones there are, which is at least two.
        curve: One of CURVES.

    Returns:
        The weights, with a row for each place and a column for each bone.

    """
    along = np.clip(np.asarray(places, dtype=np.float64), 0.0, 1.0) * (bone_count - 1)
    earlier = np.minimum(np.floor(along).astype(np.int64), bone_count - 2)
    _, function = CURVES[curve]
    later_shares = function(along - earlier)

    each = np.arange(len(along))
    shares = np.zeros((len(along), bone_count))
    shares[each, earlier] = 1.0 - later_shares
    shares[each, earlier + 1] = later_shares
    return shares


# ----------------------------------------------------------------------------------------------------------------------
class PaintingLibrary(skinned_alive.Library):
    """
    Holds the settings which every painting tool uses, so that a brush and a flood
    do the same thing, and puts paint on skins.
    """
    identifier = "painting"
    required_libraries = ["skinning"]

    # -- The preferences which hold the settings
    TARGET = "internal.painting.target"
    MODE = "internal.painting.mode"
    STRENGTH = "internal.painting.strength"
    VALUE = "internal.painting.value"
    FACTOR = "internal.painting.factor"

    # -- {value: what the user sees it called}
    TARGETS = {
        WEIGHTS: "Weights",
        MASK: "Mask",
    }
    MODES = {
        REPLACE: "Replace",
        ADD: "Add",
        REMOVE: "Remove",
        SCALE: "Scale",
        SMOOTH: "Smooth",
    }

    # -- The modes which use the value. Scale has the factor, and smooth neither.
    VALUE_MODES = (REPLACE, ADD, REMOVE)
    FACTOR_MODES = (SCALE,)

    # -- What a gradient can be, for the settings of the tools which make them. Each
    # -- keeps its own.
    CURVES = {
        value: label
        for value, (label, _) in CURVES.items()
    }
    BLENDS = {
        BLEND_REPLACE: "Replace",
        BLEND_WITHIN: "Within Chosen Bones",
    }

    preferences = [
        skinned_alive.preferences.Preference(
            preference_id=TARGET,
            label="Paint Target",
            default_value=WEIGHTS,
            ui_type="string",
        ),
        skinned_alive.preferences.Preference(
            preference_id=MODE,
            label="Paint Mode",
            default_value=REPLACE,
            ui_type="string",
        ),
        skinned_alive.preferences.Preference(
            preference_id=STRENGTH,
            label="Paint Strength",
            default_value=1.0,
            ui_type="float",
        ),
        skinned_alive.preferences.Preference(
            preference_id=VALUE,
            label="Paint Value",
            default_value=1.0,
            ui_type="float",
        ),
        skinned_alive.preferences.Preference(
            preference_id=FACTOR,
            label="Paint Factor",
            default_value=0.5,
            ui_type="float",
        ),
    ]

    # -- Settings
    # ------------------------------------------------------------------------------------------------------------------
    def settings(self) -> PaintSettings:
        """
        Gives the settings the user chose.

        Returns:
            The settings.

        """
        return PaintSettings(
            target=preferences.get_preference(preference_id=self.TARGET),
            mode=preferences.get_preference(preference_id=self.MODE),
            strength=float(preferences.get_preference(preference_id=self.STRENGTH)),
            value=float(preferences.get_preference(preference_id=self.VALUE)),
            factor=float(preferences.get_preference(preference_id=self.FACTOR)),
        )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def smoothing(settings: PaintSettings) -> PaintSettings:
        """
        Gives settings which smooth, and are otherwise the same.

        Args:
            settings: The settings.

        Returns:
            The new settings.

        """
        return settings._replace(mode=SMOOTH)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def inverted(settings: PaintSettings) -> PaintSettings:
        """
        Gives settings which do the opposite. Adding and removing swap, and
        replacing goes to one minus the value. The others have no opposite.

        Args:
            settings: The settings.

        Returns:
            The new settings.

        """
        if settings.mode == REPLACE:
            return settings._replace(value=1.0 - settings.value)
        return settings._replace(mode={ADD: REMOVE, REMOVE: ADD}.get(settings.mode, settings.mode))

    # -- Painting
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def refusal(skins: Iterable[Any], bone: Any, settings: PaintSettings) -> str:
        """
        Says why nothing can be painted.

        Args:
            skins: The skin traits.
            bone: The bone to paint, or None.
            settings: What the paint does.

        Returns:
            The reason, or an empty string when it can be painted.

        """
        skins = list(skins)
        if not skins:
            return "There is no visible skinned mesh to paint"

        if settings.target == MASK:
            has_mask = any(
                skin.active_layer() != skin.base_layer
                for skin in skins
            )
            return "" if has_mask else "The base layer has no mask, so make another skin layer active"

        if bone is None and settings.mode != SMOOTH:
            return "Select a bone to paint"
        return ""

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def can_paint(skin: Any, settings: PaintSettings) -> bool:
        """
        Says whether one of several skins can be painted, once refusal has said that
        something can.

        Args:
            skin: The skin trait.
            settings: What the paint does.

        Returns:
            False for the mask of a base layer.

        """
        return settings.target != MASK or skin.active_layer() != skin.base_layer

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def neighbour_averages(mesh: Any) -> sparse.csr_array:
        """
        Gives a matrix which averages values over each vertex and its neighbours,
        which are those it shares the edge of a polygon with. Multiply it by values
        with one row per vertex. It takes a while on a dense mesh, so keep it for
        as long as the faces stay the same.

        Args:
            mesh: The mesh item.

        Returns:
            The matrix, with a row and a column for each vertex.

        """
        count = mesh.trait("mesh").vertex_count()
        edges = skinned_alive.library("skinning").mesh_edges(mesh=mesh)
        each = np.arange(count)
        rows = np.concatenate([edges[:, 0], edges[:, 1], each])
        columns = np.concatenate([edges[:, 1], edges[:, 0], each])
        shares = 1.0 / np.bincount(rows, minlength=count)
        return sparse.csr_array(
            (shares[rows].astype(np.float32), (rows, columns)),
            shape=(count, count),
        )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def stroke(skin: Any, bone: Any, target: str, averages: sparse.csr_array) -> PaintStroke:
        """
        Begins painting a skin.

        Args:
            skin: The skin trait.
            bone: The bone to paint, or None when only smoothing or painting a mask.
            target: What is painted, one of TARGETS.
            averages: What neighbour_averages gives for its mesh.

        Returns:
            The PaintStroke, which must be committed or cancelled.

        """
        return PaintStroke(
            skin=skin,
            bone=bone,
            target=target,
            averages=averages,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def stroke_message(text: str, held_back: int, settings: PaintSettings) -> dict:
        """
        Makes what a painting tool says once it is done, for Tool.send_message.

        Args:
            text: What was done.
            held_back: How many vertices did not get what was asked for.
            settings: What the paint did.

        Returns:
            The text and the kind of the message.

        """
        if settings.target != MASK:
            return skinned_alive.library("skinning").edit_message(text=text, held_back=held_back)

        warnings = [f"{held_back:,} held back by locks"] if held_back else []
        return skinned_alive.library("skinning").edit_message(text=text, warnings=warnings)

    # -- Gradients
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def gradient_shares(places: np.ndarray, bone_count: int, curve: str) -> np.ndarray:
        """
        Shares weight between bones which are evenly spaced along a line.

        Args:
            places: How far along the line each vertex is, from 0.0 to 1.0.
            bone_count: How many bones there are, which is at least two.
            curve: One of CURVES.

        Returns:
            The weights, with a row for each place and a column for each bone.

        """
        return gradient_shares(
            places=places,
            bone_count=bone_count,
            curve=curve,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def write_gradient(
        skin: Any,
        vertices: np.ndarray,
        bones: list,
        places: np.ndarray,
        curve: str,
        blend: str,
    ) -> GradientResult:
        """
        Weights some vertices with bones spread along a line, on the active layer.

        Args:
            skin: The skin trait.
            vertices: The vertex ids, each given once.
            bones: The bones from the start of the line to its end, at least two.
            places: How far along the line each vertex is, from 0.0 to 1.0.
            curve: How one bone gives way to the next, one of CURVES.
            blend: What happens to the weight on other bones, one of BLENDS.

        Returns:
            How many vertices were written, held back and left alone.

        """
        skinning = skinned_alive.library("skinning")
        vertices = np.asarray(vertices, dtype=np.int64)
        shares = gradient_shares(
            places=places,
            bone_count=len(bones),
            curve=curve,
        )
        if blend == BLEND_REPLACE:
            held_back = skinning.write_rows(
                skin=skin,
                vertices=vertices,
                bones=bones,
                rows=shares,
            )
            return GradientResult(written=len(vertices), held_back=len(held_back), unweighted=0)

        used, rows = skinning.resolved_rows(skin=skin, vertices=vertices)
        is_chosen = np.array(
            [
                bone in bones
                for bone in used
            ],
            dtype=bool,
        )
        rows = rows.astype(np.float64)
        totals = rows[:, is_chosen].sum(axis=1)
        has_weight = totals > NO_WEIGHT
        others = [
            bone
            for bone, chosen in zip(used, is_chosen)
            if not chosen
        ]
        held_back = skinning.write_rows(
            skin=skin,
            vertices=vertices[has_weight],
            bones=[*bones, *others],
            rows=np.column_stack([shares * totals[:, np.newaxis], rows[:, ~is_chosen]])[has_weight],
        )
        return GradientResult(
            written=int(np.count_nonzero(has_weight)),
            held_back=len(held_back),
            unweighted=int(np.count_nonzero(~has_weight)),
        )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def bones_text(bones: list, skins: Iterable[Any] = ()) -> str:
        """
        Lists bones in order, saying which are locked.

        Args:
            bones: The bones.
            skins: The skin traits they may be locked on.

        Returns:
            Such as "spine_01, spine_02 (locked)", or "none".

        """
        locked = {
            bone
            for skin in skins
            for bone in skin.locked_bones()
        }
        names = [
            f"{bone.name() or 'an unnamed bone'}{' (locked)' if bone in locked else ''}"
            for bone in bones
        ]
        return ", ".join(names) or "none"

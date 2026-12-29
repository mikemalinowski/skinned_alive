"""
What the plugins for skinning share.
"""
import colorsys
import contextlib
import hashlib
from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np

import skinned_alive
from skinned_alive import constants, preferences

# -- Weights closer than this are taken to be equal
EPSILON = 1e-6

# -- The heat ramp shows a weight as a colour, in the viewport and in the Weight
# -- Editor. Its colours are spread evenly from no weight to all of it. The ids are
# -- numbered as the preferences panel sorts by them.
HEAT_RAMP_PREFERENCES = [
    skinned_alive.preferences.Preference(
        preference_id=f"skin.heat_ramp.colour_{number}",
        label=label,
        default_value=colour,
        ui_type="rgba",
    )
    for number, label, colour in (
        (1, "Zero", [0.03, 0.06, 0.28, 1.0]),
        (2, "One Third", [1.0, 0.86, 0.1, 1.0]),
        (3, "Two Thirds", [1.0, 0.48, 0.04, 1.0]),
        (4, "Full", [0.85, 0.05, 0.05, 1.0]),
    )
]


# ----------------------------------------------------------------------------------------------------------------------
class WeightsPreview:
    """
    Lets a tool show weights while the user is still dragging, without any of it
    being recorded. Every update starts from the weights as they were at the
    press, and the edit is made for real, once, at the end:

        preview = library.preview(skin=skin, bones=bones)     # the press
        with preview.showing(vertices):                       # each move
            library.write_rows(skin, vertices, bones, rows)
        preview.finish()                                      # the release
        library.write_rows(skin, vertices, bones, rows)

    Make one with SkinningLibrary.preview.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, skin: Any, bones: list):
        """
        Notes the weights as they are.

        Args:
            skin: The skin trait, whose active layer will be changed.
            bones: The bones which may be given weight. Those the skin does not
                use are added for now, as adding one later would change the
                shape of what was noted.

        """
        used = set(skin.bones())
        self.skin = skin
        self._added = [
            bone
            for bone in bones
            if bone not in used
        ]
        with skinned_alive.undo_suspended():
            for bone in self._added:
                skin.add_bone(bone=bone)
        self.snapshot = skin.weights_snapshot()

    # ------------------------------------------------------------------------------------------------------------------
    @contextlib.contextmanager
    def showing(self, vertices: np.ndarray | None = None) -> Iterator[None]:
        """
        Puts the weights back and then records nothing which is done inside it.

        Args:
            vertices: The vertices to put back, or None for all of them.

        """
        with skinned_alive.undo_suspended():
            self.skin.restore_weights(
                snapshot=self.snapshot,
                vertices=vertices,
            )
            yield

    # ------------------------------------------------------------------------------------------------------------------
    def finish(self) -> None:
        """
        Puts the skin back exactly as it was when this was made.

        """
        with self.showing():
            for bone in self._added:
                self.skin.remove_bone(bone=bone)
        self._added = []


# ----------------------------------------------------------------------------------------------------------------------
class SkinningLibrary(skinned_alive.Library):
    """
    Finds the skins to work on, and holds the operations which the skinning
    tools share, such as smoothing. Skins are found by the identifier of their
    trait, so this does not import the skin plugin.

    There are two ways to ask for the skins of a mesh. To edit weights, use
    skins_on_mesh or skins_in_selection. To show what the mesh looks like, use
    evaluated_skins, which gives the same skins in the order they are run.
    """
    identifier = "skinning"
    preferences = list(HEAT_RAMP_PREFERENCES)

    # -- The heat ramp
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def heat_ramp() -> list[list[float]]:
        """
        Gives the colours which show a weight, from the preferences.

        Returns:
            Each colour as red, green, blue and alpha, spread evenly from no weight to
            all of it.

        """
        return [
            preferences.get_preference(preference_id=preference.preference_id)
            for preference in HEAT_RAMP_PREFERENCES
        ]

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def is_heat_ramp_preference(preference_id: str) -> bool:
        """
        Says whether a preference is one of the colours of the heat ramp.

        Args:
            preference_id: The id of the preference.

        Returns:
            True if it is.

        """
        return any(
            preference.preference_id == preference_id
            for preference in HEAT_RAMP_PREFERENCES
        )

    # ------------------------------------------------------------------------------------------------------------------
    def heat_colours(self, values: np.ndarray) -> np.ndarray:
        """
        Gives the colour of the heat ramp for each of some weights.

        Args:
            values: The weights, from 0 to 1.

        Returns:
            A row of red, green and blue for each of them.

        """
        ramp = np.asarray(self.heat_ramp(), dtype=np.float32)[:, :3]
        stops = np.linspace(0.0, 1.0, len(ramp))
        return np.column_stack(
            [
                np.interp(values, stops, channel)
                for channel in ramp.T
            ],
        ).astype(np.float32)

    # -- Finding skins
    # ------------------------------------------------------------------------------------------------------------------
    def skins_on_mesh(self, mesh: Any) -> list[Any]:
        """
        Gives every skin which is in a deformer stack of a mesh.

        Args:
            mesh: The mesh item.

        Returns:
            The skin traits, in the order their items joined the scene.

        """
        return self._skins_by_mesh(scene=mesh.scene()).get(mesh, [])

    # ------------------------------------------------------------------------------------------------------------------
    def evaluated_skins(self, mesh: Any) -> list[Any]:
        """
        Gives the skins which the deformer stacks of a mesh run.

        Args:
            mesh: The mesh item. Any other item gives an empty list.

        Returns:
            The skin traits, in the order they are run.

        """
        return [
            deformer.trait("skin")
            for stack in skinned_alive.viewport.queries.deformer_stacks_of(item=mesh)
            for deformer in stack.trait("deformer_stack").deformers()
            if deformer.has_trait("skin")
        ]

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def add_skin(mesh: Any) -> Any:
        """
        Adds a skin to the deformers of a mesh, after any others.

        Args:
            mesh: The mesh item.

        Returns:
            The skin trait, which has no bones yet.

        """
        transforms = skinned_alive.library("transforms")
        scene = mesh.scene()
        name = mesh.name() or "mesh"
        stacks = skinned_alive.viewport.queries.deformer_stacks_of(item=mesh)
        if stacks:
            stack = stacks[-1]
        else:
            stack = scene.add_item("deformer_stack")
            if not stack.set_name(name=f"{name}_deformers"):
                stack.set_name(name=transforms.free_name(scene=scene, name=f"{name}_deformers", first=2))
            stack.set_parent(parent=mesh)
        item = stack.trait("deformer_stack").create_deformer("skin")
        if not item.set_name(name=f"{name}_skin"):
            item.set_name(name=transforms.free_name(scene=scene, name=f"{name}_skin", first=2))
        return item.trait("skin")

    # ------------------------------------------------------------------------------------------------------------------
    def skins_in_selection(self, selection: Any, everything_when_empty: bool = False) -> list[tuple]:
        """
        Gives every skin whose mesh has selected vertices, with those vertices.
        A skin which has not been given any weights yet is included, so that a
        tool can start giving it some.

        Args:
            selection: The selection of a scene.
            everything_when_empty: With no vertex of a skinned mesh selected,
                give every skin in the scene with all of its vertices.

        Returns:
            A list of (skin trait, sorted vertex ids), in selection order, or
            in scene order when giving everything.

        """
        skins_by_mesh = self._skins_by_mesh(scene=selection.scene())
        found = []

        for mesh, selected in selection.get("vertices").items():
            for skin in skins_by_mesh.get(mesh, []):
                vertices = np.unique(np.asarray(selected, dtype=np.int64))
                vertices = vertices[(vertices >= 0) & (vertices < self._vertex_count(mesh=mesh, skin=skin))]
                if len(vertices):
                    found.append((skin, vertices))

        if found or not everything_when_empty:
            return found

        for mesh, skins in skins_by_mesh.items():
            for skin in skins:
                vertex_count = self._vertex_count(mesh=mesh, skin=skin)
                if vertex_count:
                    found.append((skin, np.arange(vertex_count, dtype=np.int64)))

        return found

    # ------------------------------------------------------------------------------------------------------------------
    def selected_or_visible_skins(self, scene: Any) -> list[tuple]:
        """
        Gives what a tool which works on everything unless vertices are selected is to
        change.

        Args:
            scene: The scene.

        Returns:
            A list of (skin trait, vertex ids). With vertices selected it is only those,
            and is empty if they have no skin. Otherwise it is every vertex of the skins
            which can be seen.

        """
        selection = scene.selection()

        # -- Vertices which have no skin are not a reason to change everything
        if any(map(len, selection.get("vertices").values())):
            return self.skins_in_selection(selection=selection)
        return [
            (skin, np.arange(len(skin.weights_array()), dtype=np.int64))
            for _, skins in self.visible_skins(scene=scene)
            for skin in skins
            if len(skin.weights_array())
        ]

    # ------------------------------------------------------------------------------------------------------------------
    def influence_limit_warning(self, scene: Any, known: Iterable = ()) -> str:
        """
        Says which meshes of a scene have vertices with more bones than the influence
        limit, once the layers are combined.

        Args:
            scene: The scene.
            known: Items to leave out, such as those from before a file was added.

        Returns:
            What to tell the user, or an empty string if there are none.

        """
        known = set(known)
        meshes, count, limit = [], 0, 0
        for mesh, skins in self._skins_by_mesh(scene=scene).items():
            over = [
                skin.vertices_over_influence_limit(resolved=True)
                for skin in skins
                if skin.item() not in known
            ]
            vertices = np.unique(np.concatenate(over)) if over else []
            if len(vertices):
                meshes.append(mesh)
                count += len(vertices)
                limit = skins[0].influence_limit()
        if not meshes:
            return ""

        names = skinned_alive.library("transforms").names_text(items=meshes)
        return (
            f"{count:,} {'vertex has' if count == 1 else 'vertices have'} more than "
            f"{limit} {'bone' if limit == 1 else 'bones'}, on {names}. The weights were not changed."
        )

    # ------------------------------------------------------------------------------------------------------------------
    def visible_skins(self, scene: Any) -> list[tuple]:
        """
        Gives the skins of every mesh which is drawn.

        Args:
            scene: The scene.

        Returns:
            A list of (mesh item, its skin traits), in scene order.

        """
        return [
            (mesh, skins)
            for mesh, skins in self._skins_by_mesh(scene=scene).items()
            if mesh.trait(constants.DEFAULT_TRAIT).is_drawable()
        ]

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def last_selected_bone(selection: Any) -> Any:
        """
        Gives the bone which painting and the views of weights are about.

        Args:
            selection: The selection of a scene.

        Returns:
            The bone item, or None when no bone is selected.

        """
        bones = selection.items("bones")
        return bones[-1] if bones else None

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def bone_colour(bone: Any) -> tuple[float, float, float]:
        """
        Gives the colour which stands for a bone where several are shown at once. It
        is a bright hue picked from its guid, so it is the same every time.

        Args:
            bone: The bone item.

        Returns:
            The colour as (r, g, b), from 0.0 to 1.0.

        """
        digest = hashlib.md5(str(bone.guid() or id(bone)).encode("utf-8")).digest()
        hue = int.from_bytes(digest[:4], "little") / 2 ** 32
        return colorsys.hsv_to_rgb(hue, 0.7, 0.95)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def rest_positions(mesh: Any) -> np.ndarray:
        """
        Gives where the vertices of a mesh are in the world at rest, which is
        without deformers and with only the base layers of transforms. Nothing
        changes when the bones are posed.

        Args:
            mesh: The mesh item.

        Returns:
            The positions, shape (V, 3).

        """
        positions = np.asarray(mesh.trait("mesh").get_vertex_positions(), dtype=np.float64).reshape(-1, 3)
        matrix = mesh.trait("transform").base_world_matrix().raw()
        return positions @ matrix[:3, :3].T + matrix[:3, 3]

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def preview(skin: Any, bones: list) -> WeightsPreview:
        """
        Begins showing weights which are not recorded yet.

        Args:
            skin: The skin trait, whose active layer will be changed.
            bones: The bones which may be given weight.

        Returns:
            The WeightsPreview, which must be finished.

        """
        return WeightsPreview(
            skin=skin,
            bones=bones,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def edit_message(text: str, held_back: int = 0, warnings: Iterable[str] = ()) -> dict:
        """
        Makes what a weight tool says once it is done, for Tool.send_message.

        Args:
            text: What was done.
            held_back: How many vertices were held back from having the weights
                which were asked for.
            warnings: Anything else the user should know, which was not quite
                what they asked for.

        Returns:
            The text and the kind of the message.

        """
        parts = list(warnings)
        if held_back:
            parts.append(f"{held_back:,} held back by locks or the influence limit")
        return {
            "text": ", ".join([text, *parts]),
            "kind": skinned_alive.MessageKind.PARTIAL if parts else skinned_alive.MessageKind.SUCCESS,
        }

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def removable_layers(skins: list) -> dict[str, list]:
        """
        Gives the layers of several skins by name, without the base layers.

        Args:
            skins: The skin traits.

        Returns:
            {layer name: the skins which have it}. The highest layers of the
            first skin are first.

        """
        by_name = {}
        for skin in skins:
            for layer_name in reversed(skin.layers()):
                if layer_name != skin.base_layer:
                    by_name.setdefault(layer_name, []).append(skin)
        return by_name

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    @skinned_alive.undo_chunk("Add skin layer")
    def add_layer(skins: list, layer_name: str, layer_type: str) -> list:
        """
        Adds a layer to several skins, and makes it active on them. A skin which
        already has a layer of that name is left as it is.

        Args:
            skins: The skin traits.
            layer_name: The name of the layer.
            layer_type: The type of the layer, one of the layer_types of a skin.

        Returns:
            The skins it was added to.

        """
        added_to = [
            skin
            for skin in skins
            if not skin.has_layer(layer_name)
        ]
        for skin in added_to:
            skin.add_layer(
                layer_name=layer_name,
                layer_type=layer_type,
            )
            skin.set_active_layer(layer_name)
        return added_to

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Remove skin layer")
    def remove_layer(self, skins: list, layer_name: str) -> None:
        """
        Removes the layer of a name from every one of these skins which has one.

        Args:
            skins: The skin traits.
            layer_name: The name of the layer, which can not be a base layer.

        """
        for skin in self.removable_layers(skins=skins).get(layer_name, []):
            skin.remove_layer(layer_name=layer_name)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def resolved_rows(skin: Any, vertices: np.ndarray) -> tuple[list, np.ndarray]:
        """
        Gives every weight of some vertices, as they move the mesh with every
        layer combined.

        Args:
            skin: The skin trait.
            vertices: The vertex ids.

        Returns:
            The bones, and their weights with one row per vertex and one column
            per bone.

        """
        bones = [
            bone
            for bone in skin.bones()
            if bone is not None
        ]
        return bones, skin.weights_for(
            vertices=vertices,
            bones=bones,
            resolved=True,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def write_rows(
        skin: Any,
        vertices: np.ndarray,
        bones: list,
        rows: np.ndarray,
        layer_name: str | None = None,
    ) -> np.ndarray:
        """
        Gives some vertices all of their weights at once, so a bone which is not
        given has none. This is how a tool should write weights it has worked
        out in full. Setting only one bone of a vertex which has no weights on
        the layer yet would give that bone all of it, as a vertex adds up to one.

        Args:
            skin: The skin trait.
            vertices: The vertex ids, each given once.
            bones: The bones the rows have a column for. One the skin does not
                use is added when it has weight.
            rows: The weights, one row per vertex and one column per bone.
            layer_name: The name of the layer, or None for the active layer.

        Returns:
            The vertices which were held back from having just these weights.

        """
        given = set(bones)
        others = [
            bone
            for bone in skin.bones()
            if bone is not None and bone not in given
        ]
        return skin.edit_weights(
            vertices=vertices,
            bones=[*bones, *others],
            weights=np.pad(
                np.asarray(rows, dtype=np.float32).reshape(len(vertices), len(bones)),
                ((0, 0), (0, len(others))),
            ),
            layer_name=layer_name,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def weight_move_problem(bone: Any, receiver: Any) -> str:
        """
        Says why the weight of a bone can not all be given to another.

        Args:
            bone: The bone.
            receiver: The bone to give it to, or None when there is none.

        Returns:
            The reason, or empty when it can.

        """
        for item in bone.scene().all_with_trait("skin"):
            skin = item.trait("skin")
            for layer_name in skin.layers():
                vertices = _weighted_vertices(skin=skin, bone=bone, layer_name=layer_name)
                if not len(vertices):
                    continue
                if receiver is None:
                    return "No bone above this one can take its weight, so paint it onto other bones first"
                if skin.locked_weights_for(vertices=vertices, bones=[bone, receiver]).any():
                    return "The weight of this bone can not all be moved to the bone above, so unlock it first"
        return ""

    # ------------------------------------------------------------------------------------------------------------------
    @skinned_alive.undo_chunk("Move weight")
    def move_weight(self, bone: Any, receiver: Any) -> None:
        """
        Gives all of the weight of a bone to another, on every layer of every skin.
        Ask weight_move_problem first.

        Args:
            bone: The bone, which is left with none.
            receiver: The bone to give it to.

        """
        self.move_weights(
            found=[
                (skin, np.arange(len(skin.weights_array()), dtype=np.int64))
                for skin in (
                    item.trait("skin")
                    for item in bone.scene().all_with_trait("skin")
                )
            ],
            bones=[bone],
            receiver=receiver,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def are_weights_to_move_locked(found: list[tuple], bones: list, receiver: Any) -> bool:
        """
        Says whether a lock would keep move_weights from moving some of the weights.

        Args:
            found: The (skin trait, vertex ids) pairs to change.
            bones: The bones to take the weights from.
            receiver: The bone to give them to.

        Returns:
            True if any of the weights, or the receiver where they would go, is locked.

        """
        for skin, vertices in found:
            for _, moving, weights in _weights_to_move(skin=skin, vertices=vertices, bones=bones):
                is_locked = skin.locked_weights_for(vertices=moving, bones=[*bones, receiver])
                if is_locked[:, -1].any() or (is_locked[:, :-1] & (weights > 0.0)).any():
                    return True
        return False

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    @skinned_alive.undo_chunk("Move weights to bone")
    def move_weights(found: list[tuple], bones: list, receiver: Any) -> tuple[int, int]:
        """
        Gives the weights which some bones have on some vertices to another bone, on
        every layer. It is added to what that bone has, and the rest keep their own.
        Ask are_weights_to_move_locked first.

        Args:
            found: The (skin trait, vertex ids) pairs to change.
            bones: The bones to take the weights from, without the receiver.
            receiver: The bone to give them to. A skin which does not use it has it
                added if it gains any weight.

        Returns:
            How many vertices had weight to move, and how many of those were held back.

        """
        moved, held_back = 0, 0
        for skin, vertices in found:
            changed, held = [], []
            for layer_name, moving, weights in _weights_to_move(skin=skin, vertices=vertices, bones=bones):
                total = weights.sum(axis=1) + skin.weights_for(
                    vertices=moving,
                    bones=[receiver],
                    layer_name=layer_name,
                )[:, 0]
                held.append(
                    skin.edit_weights(
                        vertices=moving,
                        bones=[*bones, receiver],
                        weights=np.column_stack([np.zeros_like(weights), np.minimum(total, 1.0)]),
                        layer_name=layer_name,
                    ),
                )
                changed.append(moving)
            if changed:
                moved += len(np.unique(np.concatenate(changed)))
                held_back += len(np.unique(np.concatenate(held)))
        return moved, held_back

    # ------------------------------------------------------------------------------------------------------------------
    def influence_counts(self, found: list[tuple]) -> dict[Any, int]:
        """
        Counts how many vertices each bone has weight on, over several skins.
        These are the weights which move the mesh, with every layer combined.

        Args:
            found: The (skin trait, vertex ids) pairs to look at, as given by
                skins_in_selection.

        Returns:
            {bone: number of vertices}, for every bone the skins use. One with
            no weight on these vertices has 0.

        """
        return {
            bone: count
            for bone, (count, _) in self.influences(found=found).items()
        }

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def influences(found: list[tuple]) -> dict[Any, tuple[int, float]]:
        """
        Finds how much each bone moves some vertices, over several skins. These are
        the weights which move the mesh, with every layer combined.

        Args:
            found: The (skin trait, vertex ids) pairs to look at, as given by
                skins_in_selection.

        Returns:
            {bone: (number of vertices, sum of its weights on them)}, for every bone
            the skins use. One with no weight on these vertices has 0 of both.

        """
        influences = {}
        for skin, vertices in found:
            bones = [
                bone
                for bone in skin.bones()
                if bone is not None
            ]
            weights = skin.weights_for(
                vertices=vertices,
                bones=bones,
                resolved=True,
            )
            counts = np.count_nonzero(weights > EPSILON, axis=0)
            totals = weights.sum(axis=0, dtype=np.float64)
            for bone, count, total in zip(bones, counts, totals):
                count_before, total_before = influences.get(bone, (0, 0.0))
                influences[bone] = (count_before + int(count), total_before + float(total))
        return influences

    # ------------------------------------------------------------------------------------------------------------------
    def smooth(
        self,
        skin: Any,
        vertices: np.ndarray,
        amounts: float | np.ndarray,
        edges: np.ndarray | None = None,
        layer_name: str | None = None,
    ) -> None:
        """
        Moves the weights of some vertices of a skin toward the average of
        their neighbours. This is an edit as any other, so locks are respected.

        Args:
            skin: The skin trait, which must be set to a mesh.
            vertices: The vertices to smooth, each given once.
            amounts: How far to move, from 0.0 (not at all) to 1.0 (all the way
                to the average), either for all of them or one per vertex.
            edges: The edges of the mesh as given by mesh_edges, or None to look
                them up. Give them when smoothing over and over, as a brush does.
            layer_name: The name of the layer, or None for the active layer.

        """
        vertices = np.asarray(vertices, dtype=np.int64)
        if not len(vertices):
            return

        if edges is None:
            edges = self.mesh_edges(mesh=skin.item().trait("deformer").mesh())

        # -- Only the vertices and their neighbours are looked at, so that a
        # -- small brush is quick on a large mesh
        is_smoothed = np.zeros(max(vertices.max(), edges.max(initial=0)) + 1, dtype=bool)
        is_smoothed[vertices] = True
        edges = edges[is_smoothed[edges].any(axis=1)]
        region = np.union1d(vertices, edges)

        bones = [
            bone
            for bone in skin.bones()
            if bone is not None
        ]
        weights = skin.weights_for(
            vertices=region,
            bones=bones,
            layer_name=layer_name,
        )

        # -- A bone with no weight anywhere near cannot gain any
        is_near = weights.any(axis=0)
        skin.edit_weights(
            vertices=vertices,
            bones=[
                bone
                for bone, near in zip(bones, is_near)
                if near
            ],
            weights=self.smoothed_weights(
                weights=weights[:, is_near],
                edges=np.searchsorted(region, edges),
                vertices=np.searchsorted(region, vertices),
                amounts=amounts,
            ),
            layer_name=layer_name,
        )

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def smoothed_weights(
        weights: np.ndarray,
        edges: np.ndarray,
        vertices: np.ndarray,
        amounts: float | np.ndarray,
    ) -> np.ndarray:
        """
        Works out the weights of some vertices moved toward the average of their
        neighbours. Use smooth to change a skin.

        Args:
            weights: The weights now, shape (V, N). Not changed.
            edges: The vertex pairs which are neighbours, shape (E, 2).
            vertices: The vertices to smooth, shape (S,).
            amounts: How far to move, from 0.0 to 1.0, for all or per vertex.

        Returns:
            The new weights of just those vertices, shape (S, N). A vertex with
            no neighbours keeps its weights.

        """
        # -- Sum the weights of every vertex's neighbours, walking each edge both ways
        neighbour_sums = np.zeros_like(weights)
        np.add.at(neighbour_sums, edges[:, 0], weights[edges[:, 1]])
        np.add.at(neighbour_sums, edges[:, 1], weights[edges[:, 0]])
        neighbour_counts = np.bincount(edges.ravel(), minlength=len(weights))[vertices]

        # -- A vertex with no neighbours has nothing to move toward
        amounts = np.where(neighbour_counts > 0, amounts, 0.0)
        averages = neighbour_sums[vertices] / np.maximum(neighbour_counts, 1)[:, np.newaxis]
        current = weights[vertices]
        smoothed = current + (averages - current) * amounts[:, np.newaxis]

        # -- Weights set by a script may add up to more than one, so keep their
        # -- proportions. A total under one is left, as on some layers it means something.
        return smoothed / np.maximum(smoothed.sum(axis=1, keepdims=True), 1.0)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def mesh_edges(mesh: Any) -> np.ndarray:
        """
        Gives the edges of a mesh as an array.

        Args:
            mesh: An item with a mesh trait.

        Returns:
            The pairs of vertex ids, shape (E, 2).

        """
        return np.array(mesh.trait("mesh").edges(), dtype=np.int64).reshape(-1, 2)

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _vertex_count(mesh: Any, skin: Any) -> int:
        """
        Gives how many vertices a skin can have weights for. It stores none
        until it is first given some, so the mesh is asked as well.

        Args:
            mesh: The mesh item.
            skin: The skin trait.

        Returns:
            The number of vertices.

        """
        return max(mesh.trait("mesh").vertex_count(), len(skin.weights_array()))

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _skins_by_mesh(scene: Any) -> dict[Any, list]:
        """
        Gathers the skins of a scene by the mesh they deform.

        Args:
            scene: The scene.

        Returns:
            {mesh item: skin traits}, both in scene order.

        """
        skins_by_mesh = {}
        for item in scene.all_with_trait("skin"):
            mesh = item.trait("deformer").mesh()
            if mesh is not None:
                skins_by_mesh.setdefault(mesh, []).append(item.trait("skin"))
        return skins_by_mesh


# ----------------------------------------------------------------------------------------------------------------------
def _weights_to_move(skin: Any, vertices: np.ndarray, bones: list) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """
    Finds the weights which some bones have on some vertices, on each layer.

    Args:
        skin: The skin trait.
        vertices: The vertex ids to look at.
        bones: The bones.

    Yields:
        The name of a layer, the vertices any of the bones has weight on there, and
        those weights with one row per vertex and one column per bone. A layer with
        none is left out.

    """
    for layer_name in skin.layers():
        on_layer = vertices[vertices < len(skin.weights_array(layer_name=layer_name))]
        weights = skin.weights_for(
            vertices=on_layer,
            bones=bones,
            layer_name=layer_name,
        )
        has_weight = (weights > 0.0).any(axis=1)
        if has_weight.any():
            yield layer_name, on_layer[has_weight], weights[has_weight]


# ----------------------------------------------------------------------------------------------------------------------
def _weighted_vertices(skin: Any, bone: Any, layer_name: str) -> np.ndarray:
    """
    Finds the vertices a bone has weight on.

    Args:
        skin: The skin trait.
        bone: The bone.
        layer_name: The name of the layer.

    Returns:
        The vertex ids.

    """
    vertices = np.arange(len(skin.weights_array(layer_name=layer_name)))
    weights = skin.weights_for(
        vertices=vertices,
        bones=[bone],
        layer_name=layer_name,
    )
    return np.flatnonzero(weights[:, 0] > 0.0)

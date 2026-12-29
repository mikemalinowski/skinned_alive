"""
Gives every vertex in a ring round a limb the same weights, for each of the selected
vertices. Select a line of them along the limb and every ring round it is rigid.
"""
import itertools
from collections import Counter
from typing import Any

import numpy as np
from Qt import QtWidgets

import skinned_alive
from skinned_alive import resources
from skinned_alive.ui.widgets import library
from skinned_alive.ui.widgets.supporting import theme


# ----------------------------------------------------------------------------------------------------------------------
class _Rings:
    """
    Finds the edge loops of a mesh which close on themselves. Each is only walked
    once, however many of its vertices are asked about.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, mesh: Any):
        """
        Walks nothing until it is asked about a vertex.

        Args:
            mesh: The mesh trait.

        """
        self._mesh = mesh
        self._topology = skinned_alive.library("topology")
        self._positions = np.asarray(mesh.get_vertex_positions(), dtype=np.float64).reshape(-1, 3)

        # -- {(from, to): the ring that step is on, or None}
        self._found: dict[tuple, tuple | None] = {}

    # ------------------------------------------------------------------------------------------------------------------
    def through(self, vertex: int) -> list[tuple]:
        """
        Gives the rings which go through a vertex.

        Args:
            vertex: The vertex.

        Returns:
            The vertices of each ring, of which there are at most two.

        """
        rings = []
        for neighbour in self._topology.neighbours(mesh=self._mesh, vertex=vertex):
            ring = self._walk(start=vertex, second=neighbour)
            if ring is not None and ring not in rings:
                rings.append(ring)
        return rings

    # ------------------------------------------------------------------------------------------------------------------
    def length(self, ring: tuple) -> float:
        """
        Measures a ring at rest.

        Args:
            ring: The vertices, in order.

        Returns:
            The length of all of its edges.

        """
        points = self._positions[list(ring)]
        return float(np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1).sum())

    # ------------------------------------------------------------------------------------------------------------------
    def _walk(self, start: int, second: int) -> tuple | None:
        """
        Follows the loop which begins with an edge.

        Args:
            start: The vertex to begin at.
            second: The next one.

        Returns:
            The vertices of the ring, or None if the loop ends or crosses itself.

        """
        if (start, second) in self._found:
            return self._found[start, second]

        path = [start]
        seen = {start}
        before, vertex = start, second
        while vertex is not None and vertex not in seen:
            path.append(vertex)
            seen.add(vertex)
            before, vertex = vertex, self._topology.next_along(mesh=self._mesh, before=before, vertex=vertex)

        # -- It must come back to where it began, and then go on the way it began
        ring = None
        if vertex == start:
            onward = self._topology.next_along(mesh=self._mesh, before=before, vertex=start)
            ring = tuple(path) if onward == second else None

        # -- Every other step along it has the same answer, in both directions
        steps = list(zip(path, path[1:]))
        if ring is not None:
            steps.append((path[-1], path[0]))
        for step in steps:
            self._found[step] = ring
            self._found[step[::-1]] = ring
        return ring


# ----------------------------------------------------------------------------------------------------------------------
class TubeSkinTool(skinned_alive.Tool):
    """
    Makes the rings round limbs, fingers, tails and straps rigid.
    """
    identifier = "tube_skin"
    required_libraries = ["skinning", "topology"]
    label = "Tube Skin"
    expose_to_domains = ["skinning"]
    order = 50

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, application: Any):
        """
        Registers what the user can choose keys for.

        Args:
            application: The App.

        """
        super().__init__(application)
        # -- With no keys until the user chooses some
        self.application().shortcuts.register_shortcut(
            identifier="tool.tube_skin.fill_rings",
            callable_object=self.fill_rings,
            label="Tube Skin",
        )

    # ------------------------------------------------------------------------------------------------------------------
    def fill_rings(self, *args: Any) -> None:
        """
        Gives the ring through each selected vertex the weights of that vertex,
        with every layer combined.

        Args:
            *args: Whatever a button passes, which is not used.

        """
        skinning = skinned_alive.library("skinning")
        found = skinning.skins_in_selection(selection=self.application().selection())
        if not found:
            self.send_message(
                text="Select a line of skinned vertices along the limb",
                kind=skinned_alive.MessageKind.REFUSAL,
            )
            return

        # -- A mesh with more than one skin has the same rings for each
        counts = Counter()
        chosen_by_mesh = {}
        edits = []
        for skin, vertices in found:
            mesh = skin.item().trait("deformer").mesh()
            if mesh not in chosen_by_mesh:
                chosen_by_mesh[mesh] = self._choose_rings(
                    mesh=mesh.trait("mesh"),
                    selected=vertices.tolist(),
                    counts=counts,
                )
                counts["rings"] += len(chosen_by_mesh[mesh])
                rings_of_vertices = Counter(itertools.chain.from_iterable(chosen_by_mesh[mesh]))
                counts["averaged"] += sum(
                    count > 1
                    for count in rings_of_vertices.values()
                )
            if chosen_by_mesh[mesh]:
                edits.append((skin, *self._rows(skin=skin, chosen=chosen_by_mesh[mesh])))

        notes = [
            f"{counts[name]:,} {text}"
            for name, text in (
                ("open", "on no closed ring"),
                ("both_held", "skipped as both of their loops hold selected vertices"),
                ("other_loop", "used the loop without other selected vertices"),
                ("shorter", "closed both ways, so used the shorter"),
                ("averaged", "on two rings, so averaged"),
            )
            if counts[name]
        ]
        if not edits:
            self.send_message(
                text=", ".join(["No rings were filled", *notes]),
                kind=skinned_alive.MessageKind.REFUSAL,
            )
            return

        count, held_back = 0, 0
        with skinned_alive.undo_chunk("Tube skin"):
            for skin, vertices, bones, rows in edits:
                count += len(vertices)
                held_back += len(
                    skinning.write_rows(
                        skin=skin,
                        vertices=vertices,
                        bones=bones,
                        rows=rows,
                    ),
                )

        rings = "1 ring" if counts["rings"] == 1 else f"{counts['rings']:,} rings"
        self.send_message(
            **skinning.edit_message(
                text=f"Filled {rings} of {count:,} vertices",
                held_back=held_back,
                warnings=notes,
            ),
        )

    # ------------------------------------------------------------------------------------------------------------------
    def ui(self, domain: type[skinned_alive.Domain] | None = None) -> QtWidgets.QWidget:
        """
        Builds the widget for this tool.

        Args:
            domain: The domain it is shown in, or None.

        Returns:
            The widget.

        """
        colour = theme.domain_colour([domain.identifier] if domain else self.expose_to_domains)
        container = library.tool_container(label="Tube", colour=colour)
        container.setProperty("skinned_alive_tooltip", "tube_skin")
        button = library.ColourButton(
            label="Tube Skin",
            colour=colour,
            icon_path=resources.icon("tube_skin"),
            tool_tip="Give the ring round the limb at each selected vertex the\nweights of that vertex",
        )
        button.setProperty("skinned_alive_tooltip", "tube_skin")
        button.clicked.connect(self.fill_rings)
        button.follow_shortcut(
            shortcuts=self.application().shortcuts,
            identifier="tool.tube_skin.fill_rings",
        )
        container.add_widget(button, label="Tube Skin")
        return container

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _choose_rings(mesh: Any, selected: list[int], counts: Counter) -> dict[tuple, list]:
        """
        Chooses a ring for each selected vertex. In a grid of quads there is a loop
        round the limb and one along it, and on a strap both may close. The line of
        selected vertices is along one of them, so the ring is the other.

        Args:
            mesh: The mesh trait.
            selected: The selected vertices.
            counts: Has one added for each vertex which something is said about.

        Returns:
            {ring: the selected vertices which chose it}.

        """
        rings = _Rings(mesh=mesh)
        others = set(selected)
        chosen = {}
        for vertex in selected:
            through = rings.through(vertex=vertex)
            if not through:
                counts["open"] += 1
                continue

            if len(through) > 1:
                through = [
                    ring
                    for ring in through
                    if len(others.intersection(ring)) == 1
                ]
                if not through:
                    counts["both_held"] += 1
                    continue

                # -- Two of the same length are told apart by their vertices, so that
                # -- the order of the selection never matters
                counts["other_loop" if len(through) == 1 else "shorter"] += 1
                through.sort(key=lambda ring: (round(rings.length(ring=ring), 6), sorted(ring)))
            chosen.setdefault(through[0], []).append(vertex)
        return chosen

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _rows(skin: Any, chosen: dict[tuple, list]) -> tuple[np.ndarray, list, np.ndarray]:
        """
        Works out the weights of the vertices of some rings.

        Args:
            skin: The skin trait.
            chosen: What _choose_rings gave.

        Returns:
            The vertices, the bones and the weights. A ring with several selected
            vertices has their average, as does a vertex on two rings.

        """
        skinning = skinned_alive.library("skinning")
        totals = {}
        bones = []
        for ring, sources in chosen.items():
            bones, rows = skinning.resolved_rows(skin=skin, vertices=np.array(sources))
            row = rows.mean(axis=0, dtype=np.float64)
            for vertex in ring:
                totals[vertex] = totals.get(vertex, 0.0) + row

        vertices = np.array(sorted(totals), dtype=np.int64)
        rows = np.array(
            [
                totals[vertex]
                for vertex in vertices.tolist()
            ],
        ).reshape(len(vertices), len(bones))
        return vertices, bones, rows / np.maximum(rows.sum(axis=1, keepdims=True), 1e-12)

"""
Works out which two sides something thick has, such as the outside and the lining of a
sleeve, and what is opposite each vertex.

Each polygon looks inwards for the first one in its way. Where that is close and faces the
other way, the two are on opposite sides. What finds nothing is the rim between the sides,
unless it only touches one of them.
"""
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from .rays import RayCaster

# -- How squarely two polygons have to face away from each other to be opposite, as a
# -- cosine. When that does not give two sides the next is tried, as the slopes of a rim
# -- which comes to an edge can pass the first.
OPPOSITE_FACINGS = (0.5, 0.8, 0.95)

# -- Two polygons which found nothing are only taken as one piece if they face nearly the
# -- same way, so that a rim is kept apart from the side it borders
SAME_PIECE_FACING = 0.7

# -- How much of the area may be opposite something on its own side before it is taken as
# -- having no two sides
MOST_CONFLICT = 0.1

# -- How many polygons are tried first, to find out about how far the others have to look,
# -- and how many times further than those they do
FIRST_TRIED = 500
MOST_REACH = 20.0

# -- What a polygon is until it is known to be on a side, and what it is on the rim
UNKNOWN, RIM = -1, -2


# ----------------------------------------------------------------------------------------------------------------------
class ThicknessError(ValueError):
    """
    Raised when the sides can not be told apart, with a reason the user can be given.
    """


# ----------------------------------------------------------------------------------------------------------------------
class Side(NamedTuple):
    """
    One of the two sides.
    """
    # -- The ids of its polygons and of its vertices, both sorted
    faces: np.ndarray
    vertices: np.ndarray

    # -- The point half way through from each vertex, in the world at rest, shape (V, 3)
    middles: np.ndarray

    # -- What is opposite each vertex, as Samples of the vertices of the mesh, and
    # -- whether there is anything. Those without take no notice of their sample.
    opposite: Any
    has_opposite: np.ndarray


# ----------------------------------------------------------------------------------------------------------------------
class Follow(NamedTuple):
    """
    Which place on one side each of some vertices goes with.
    """
    vertices: np.ndarray

    # -- Samples of the vertices of the mesh, all of which are on the side
    samples: Any


# ----------------------------------------------------------------------------------------------------------------------
class Sides(NamedTuple):
    """
    Both sides of the selected part of a mesh.
    """
    outer: Side
    inner: Side

    # -- The selected vertices which are on neither, such as those within the rim
    others: np.ndarray

    # -- How far through was looked
    depth: float

    # -- Prepares some of the polygons of the mesh, to look for the closest place on them
    source_of: Callable[[np.ndarray], Any]
    positions: np.ndarray

    # ------------------------------------------------------------------------------------------------------------------
    def following(self, lead: Side) -> Follow:
        """
        Finds the place on one side which every other selected vertex goes with, so that
        all of them can be given what is there.

        Args:
            lead: The outer or the inner side.

        Returns:
            The vertices and their places. What is opposite nothing goes with the closest
            place, and is left out if that is too far away.

        """
        other = self.inner if lead is self.outer else self.outer
        is_free = ~np.isin(other.vertices, lead.vertices)
        is_matched = is_free & other.has_opposite
        closest = np.union1d(other.vertices[is_free & ~other.has_opposite], self.others)

        found = self.source_of(lead.faces).nearest_surface(
            points=self.positions[closest],
            normals=None,
        ) if len(closest) else None
        parts = [_picked(samples=other.opposite, which=is_matched)]
        vertices = [other.vertices[is_matched]]
        if found is not None:
            is_near = found.distances <= self.depth
            parts.append(_picked(samples=found, which=is_near))
            vertices.append(closest[is_near])
        return Follow(
            vertices=np.concatenate(vertices),
            samples=type(parts[0])(*[
                np.concatenate(columns)
                for columns in zip(*parts)
            ]),
        )


# ----------------------------------------------------------------------------------------------------------------------
class ThicknessScan:
    """
    What is behind each selected polygon. Making one takes the time, and it can then be
    asked about any depth.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(
        self,
        positions: np.ndarray,
        triangles: np.ndarray,
        triangle_faces: np.ndarray,
        mesh_data: Any,
        vertices: np.ndarray,
        make_source: Callable,
    ):
        """
        Looks inwards from every polygon which has all of its vertices selected.

        Args:
            positions: Where the vertices of the mesh are, shape (V, 3).
            triangles: The vertices of its triangles, anticlockwise from the front.
            triangle_faces: The polygon each triangle is part of.
            mesh_data: The MeshData, for its polygons.
            vertices: The selected vertices.
            make_source: Makes a SurfaceSource from positions and triangles.

        """
        self._positions = positions
        self._make_source = make_source
        self.vertices = np.unique(vertices)

        is_selected = np.zeros(len(positions), dtype=bool)
        is_selected[self.vertices] = True
        counts = np.asarray(mesh_data.face_vertex_counts, dtype=np.int64)
        corners = np.asarray(mesh_data.face_vertex_indices, dtype=np.int64)
        corner_faces = np.repeat(np.arange(len(counts)), counts)
        missing = np.bincount(corner_faces, weights=~is_selected[corners], minlength=len(counts))

        # -- From here polygons are numbered by where they are in this
        self.faces = np.flatnonzero(missing == 0)
        numbers = np.full(len(counts), -1, dtype=np.int64)
        numbers[self.faces] = np.arange(len(self.faces))
        is_used = numbers[triangle_faces] >= 0
        self._triangles = triangles[is_used]
        self._triangle_faces = numbers[triangle_faces[is_used]]
        self._pairs = _shared_edges(
            corners=corners,
            counts=counts,
            corner_faces=numbers[corner_faces],
        )

        # -- The corners of the polygons, as (polygon, vertex)
        is_used = numbers[corner_faces] >= 0
        self._corner_faces, self._corner_vertices = numbers[corner_faces[is_used]], corners[is_used]

        self.centres, self.normals, self._areas = self.shape_of(positions=positions)
        self._look()

    # ------------------------------------------------------------------------------------------------------------------
    def shape_of(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Gives where the polygons are, also when the mesh is posed.

        Args:
            positions: Where the vertices of the mesh are.

        Returns:
            Their middles, the way they face and their areas.

        """
        corners = positions[self._triangles]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        areas = np.linalg.norm(normals, axis=1) * 0.5
        count = len(self.faces)
        totals = np.maximum(np.bincount(self._triangle_faces, weights=areas, minlength=count), 1e-300)
        centres = _summed(self._triangle_faces, corners.mean(axis=1) * areas[:, np.newaxis], count)
        return (
            centres / totals[:, np.newaxis],
            _normalised(vectors=_summed(self._triangle_faces, normals, count)),
            totals,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _look(self) -> None:
        """
        Finds the first polygon behind each one.

        """
        caster = RayCaster(
            corners=self._positions[self._triangles],
            groups=self._triangle_faces,
        )
        numbers = np.arange(len(self.faces))
        reach = np.inf
        if len(numbers) > FIRST_TRIED:
            tried = numbers[::len(numbers) // FIRST_TRIED]
            _, distances = caster.cast(
                origins=self.centres[tried],
                directions=-self.normals[tried],
                left_out=tried,
            )
            is_hit = np.isfinite(distances)
            if is_hit.any():
                reach = float(np.median(distances[is_hit])) * MOST_REACH
        found, distances = caster.cast(
            origins=self.centres,
            directions=-self.normals,
            left_out=numbers,
            reach=reach,
        )
        self._behind = np.where(found >= 0, self._triangle_faces[found] if len(self._triangle_faces) else -1, -1)
        self._facings = np.zeros(len(self.faces))
        if len(self.faces):
            self._facings = -np.einsum("fd,fd->f", self.normals, self.normals[self._behind])
        is_opposite = (self._behind >= 0) & (self._facings >= OPPOSITE_FACINGS[0])

        # -- How thick it is at each polygon, or infinity where nothing is opposite
        self.distances = np.where(is_opposite, distances, np.inf)

        # -- The usual thickness, which half of the area is thinner than
        self.usual = _middle(values=self.distances[is_opposite], weights=self._areas[is_opposite])

    # ------------------------------------------------------------------------------------------------------------------
    def sides(self, depth: float) -> Sides:
        """
        Divides the polygons between two sides.

        Args:
            depth: How far through to look.

        Returns:
            The sides. A ThicknessError is raised when there are not two.

        """
        if not len(self.faces):
            raise ThicknessError("Select every vertex of the polygons on both sides")
        if not (self.distances <= depth).any():
            raise ThicknessError("Nothing is opposite the selected polygons. Select both sides, or raise the depth")

        for facing in OPPOSITE_FACINGS:
            is_matched = (self.distances <= depth) & (self._facings >= facing)
            divided = self._divided(is_matched=is_matched)
            if divided is not None:
                break
        else:
            raise ThicknessError(
                "The selection does not divide into two sides. Try another depth, or leave the rim out of it",
            )
        colours, clusters = divided
        self._fill(colours=colours, clusters=clusters)

        # -- Going round a bend the outside is the larger one. Each separate piece is
        # -- judged on its own.
        areas = np.zeros((clusters.max() + 1, 2))
        is_known = is_matched & (colours >= 0)
        np.add.at(areas, (clusters[is_known], colours[is_known]), self._areas[is_known])
        is_swapped = areas[:, 1] > areas[:, 0] * (1.0 + 1e-9)
        is_side = colours >= 0
        colours[is_side] ^= is_swapped[clusters[is_side]]

        outer, inner = (
            self._side(
                is_here=colours == colour,
                is_opposite=colours == 1 - colour,
                is_matched=is_matched,
            )
            for colour in (0, 1)
        )
        return Sides(
            outer=outer,
            inner=inner,
            others=np.setdiff1d(self.vertices, np.union1d(outer.vertices, inner.vertices)),
            depth=depth,
            source_of=self._source_of,
            positions=self._positions,
        )

    # -- Internals
    # ------------------------------------------------------------------------------------------------------------------
    def _divided(self, is_matched: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """
        Gives polygons which are opposite each other different sides, and those which are
        joined the same one.

        Args:
            is_matched: Which polygons have something opposite.

        Returns:
            0 or 1 for the side of each polygon, or UNKNOWN, and a number for the separate
            piece it is part of. None if they do not divide.

        """
        count = len(self.faces)
        inside = self._pairs[is_matched[self._pairs].all(axis=1)]
        patch_count, patches = _pieces(pairs=inside, count=count)

        # -- How much area of each patch is opposite each other patch
        froms = np.flatnonzero(is_matched & is_matched[self._behind])
        opposite = sparse.coo_array(
            (self._areas[froms], (patches[froms], patches[self._behind[froms]])),
            shape=(patch_count, patch_count),
        ).tocsr()
        opposite = opposite + opposite.T
        between = opposite.copy()
        between.setdiag(0.0)
        between.eliminate_zeros()
        cluster_count, clusters = csgraph.connected_components(between, directed=False)

        # -- Out from the largest patch of each piece, by way of whatever has the most
        # -- opposite it, changing side each time
        tree = csgraph.minimum_spanning_tree(-between)
        sizes = np.bincount(patches, weights=self._areas * is_matched, minlength=patch_count)
        colours = np.zeros(patch_count, dtype=np.int64)
        for root in _largest(groups=clusters, sizes=sizes, count=cluster_count):
            if not between.indptr[root + 1] - between.indptr[root]:
                continue
            order, before = csgraph.breadth_first_order(tree, root, directed=False)
            for patch in order[1:]:
                colours[patch] = 1 - colours[before[patch]]

        # -- Where a side is opposite itself it was not divided, such as when the depth
        # -- reaches across the rim
        pairs = opposite.tocoo()
        total = pairs.data.sum()
        conflict = pairs.data[colours[pairs.row] == colours[pairs.col]].sum()
        if total <= 0.0 or conflict > total * MOST_CONFLICT:
            return None

        # -- A patch which nothing is opposite is as good as one which found nothing
        has_other = np.diff(between.indptr) > 0
        is_known = is_matched & has_other[patches]
        return np.where(is_known, colours[patches], UNKNOWN), clusters[patches]

    # ------------------------------------------------------------------------------------------------------------------
    def _fill(self, colours: np.ndarray, clusters: np.ndarray) -> None:
        """
        Puts polygons with nothing opposite on the side they are part of. Those which touch
        both sides are the rim.

        Args:
            colours: The side of each polygon, which is changed.
            clusters: The separate piece of each polygon, which is changed as well.

        """
        is_unknown = colours == UNKNOWN
        if not is_unknown.any():
            return
        first, second = self._pairs.T
        is_same = np.einsum("pd,pd->p", self.normals[first], self.normals[second]) >= SAME_PIECE_FACING
        inside = self._pairs[is_same & is_unknown[first] & is_unknown[second]]
        piece_count, pieces = _pieces(pairs=inside, count=len(colours))

        # -- Every pair both ways round, as (polygon in a piece, polygon beside it)
        borders = np.vstack([self._pairs, self._pairs[:, ::-1]])
        borders = borders[is_unknown[borders[:, 0]]]
        while True:
            open_borders = borders[(colours[borders[:, 0]] == UNKNOWN) & (colours[borders[:, 1]] >= 0)]
            if not len(open_borders):
                break
            inner, outside = open_borders.T
            sides = clusters[outside] * 2 + colours[outside]
            lowest = np.full(piece_count, np.iinfo(np.int64).max)
            highest = np.full(piece_count, -1)
            np.minimum.at(lowest, pieces[inner], sides)
            np.maximum.at(highest, pieces[inner], sides)
            is_touched = (highest[pieces] >= 0) & (colours == UNKNOWN)
            is_one = is_touched & (lowest[pieces] == highest[pieces])
            colours[is_touched] = RIM
            colours[is_one] = highest[pieces[is_one]] % 2
            clusters[is_one] = highest[pieces[is_one]] // 2

    # ------------------------------------------------------------------------------------------------------------------
    def _side(self, is_here: np.ndarray, is_opposite: np.ndarray, is_matched: np.ndarray) -> Side:
        """
        Finds what is opposite each vertex of a side.

        Args:
            is_here: Which polygons are on it.
            is_opposite: Which polygons are on the other.
            is_matched: Which polygons have something opposite.

        Returns:
            The side.

        """
        count = len(self._positions)
        is_corner = is_here[self._corner_faces]
        faces, corners = self._corner_faces[is_corner], self._corner_vertices[is_corner]
        vertices = np.unique(corners)

        # -- Only from this side, so that at the rim they are not turned towards it
        normals = _normalised(
            vectors=_summed(corners, self.normals[faces] * self._areas[faces, np.newaxis], count),
        )
        is_known = is_matched[faces]
        totals = np.bincount(corners[is_known], weights=self.distances[faces[is_known]], minlength=count)
        amounts = np.bincount(corners[is_known], minlength=count)
        thickness = np.divide(totals, amounts, out=np.full(count, np.nan), where=amounts > 0)
        thickness = self._spread(thickness=thickness, vertices=vertices, is_here=is_here)

        # -- On a corner it is further through than on the polygons round it
        slants = np.einsum("cd,cd->c", normals[corners], self.normals[faces])
        slants = np.bincount(corners, weights=slants, minlength=count) / np.maximum(
            np.bincount(corners, minlength=count),
            1,
        )
        reaches = (thickness / np.clip(slants, 0.5, 1.0))[vertices]
        points = self._positions[vertices]
        across = points - normals[vertices] * reaches[:, np.newaxis]

        # -- Looked for from where the other side should be, as another fold may be closer
        opposite = self._source_of(self.faces[is_opposite]).nearest_surface(points=across, normals=None)
        has_opposite = opposite.distances <= thickness[vertices] * 0.75
        places = np.einsum("pk,pkd->pd", opposite.factors, self._positions[opposite.vertices])
        return Side(
            faces=self.faces[is_here],
            vertices=vertices,
            middles=(points + np.where(has_opposite[:, np.newaxis], places, across)) * 0.5,
            opposite=opposite,
            has_opposite=has_opposite,
        )

    # ------------------------------------------------------------------------------------------------------------------
    def _spread(self, thickness: np.ndarray, vertices: np.ndarray, is_here: np.ndarray) -> np.ndarray:
        """
        Gives vertices whose thickness is not known that of those beside them, a step at a
        time.

        Args:
            thickness: How thick it is at each vertex of the mesh, or NaN.
            vertices: The vertices of the side.
            is_here: Which polygons are on it.

        Returns:
            How thick it is, for every vertex of the side.

        """
        thickness = thickness.copy()
        is_edge = is_here[self._edge_faces]
        edges = self._edges[is_edge]
        edges = np.vstack([edges, edges[:, ::-1]])
        while np.isnan(thickness[vertices]).any():
            into, out_of = edges[np.isnan(thickness[edges[:, 0]]) & ~np.isnan(thickness[edges[:, 1]])].T
            if not len(into):
                break
            totals = np.bincount(into, weights=thickness[out_of], minlength=len(thickness))
            amounts = np.bincount(into, minlength=len(thickness))
            thickness = np.where(amounts > 0, totals / np.maximum(amounts, 1), thickness)
        return np.where(np.isnan(thickness), self.usual, thickness)

    # ------------------------------------------------------------------------------------------------------------------
    @property
    def _edge_faces(self) -> np.ndarray:
        """
        Gives the polygon of each of the edges in _edges.

        Returns:
            The numbers of the polygons.

        """
        return self._corner_faces

    # ------------------------------------------------------------------------------------------------------------------
    @property
    def _edges(self) -> np.ndarray:
        """
        Gives the edges of every polygon, one after another.

        Returns:
            The pairs of vertices, shape (C, 2).

        """
        # -- The corners of a polygon are beside each other, and its last joins its first
        is_last = np.ones(len(self._corner_faces), dtype=bool)
        is_last[:-1] = self._corner_faces[1:] != self._corner_faces[:-1]
        firsts = np.searchsorted(self._corner_faces, self._corner_faces)
        following = np.minimum(np.arange(len(is_last)) + 1, max(len(is_last) - 1, 0))
        following = np.where(is_last, firsts, following)
        return np.column_stack([self._corner_vertices, self._corner_vertices[following]])

    # ------------------------------------------------------------------------------------------------------------------
    def _source_of(self, faces: np.ndarray) -> Any:
        """
        Prepares some of the polygons, to look for the closest place on them.

        Args:
            faces: Their ids.

        Returns:
            The SurfaceSource, with every vertex of the mesh.

        """
        return self._make_source(
            positions=self._positions,
            triangles=self._triangles[np.isin(self.faces[self._triangle_faces], faces)],
        )


# ----------------------------------------------------------------------------------------------------------------------
def _shared_edges(corners: np.ndarray, counts: np.ndarray, corner_faces: np.ndarray) -> np.ndarray:
    """
    Finds which polygons are beside each other.

    Args:
        corners: The vertex of each corner of the mesh.
        counts: How many corners each polygon has.
        corner_faces: The number of the polygon of each corner, or -1 to leave it out.

    Returns:
        The pairs of polygons which share an edge, shape (P, 2).

    """
    following = np.arange(len(corners)) + 1
    ends = np.cumsum(counts)
    has_corners = counts > 0
    following[ends[has_corners] - 1] = (ends - counts)[has_corners]
    edges = np.sort(np.column_stack([corners, corners[following]]), axis=1)
    is_used = corner_faces >= 0
    edges, faces = edges[is_used], corner_faces[is_used]
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    is_same = (edges[order][1:] == edges[order][:-1]).all(axis=1)
    return np.column_stack([faces[order][:-1][is_same], faces[order][1:][is_same]]).reshape(-1, 2)


# ----------------------------------------------------------------------------------------------------------------------
def _pieces(pairs: np.ndarray, count: int) -> tuple[int, np.ndarray]:
    """
    Groups things which are joined.

    Args:
        pairs: Which are joined to which, shape (P, 2).
        count: How many there are.

    Returns:
        How many groups there are, and the group of each.

    """
    joined = sparse.coo_array(
        (np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
        shape=(count, count),
    )
    return csgraph.connected_components(joined, directed=False)


# ----------------------------------------------------------------------------------------------------------------------
def _largest(groups: np.ndarray, sizes: np.ndarray, count: int) -> np.ndarray:
    """
    Finds the largest thing in each group.

    Args:
        groups: The group of each.
        sizes: How large each is.
        count: How many groups there are.

    Returns:
        One for each group.

    """
    order = np.lexsort((-sizes, groups))
    return order[np.searchsorted(groups[order], np.arange(count))]


# ----------------------------------------------------------------------------------------------------------------------
def _summed(groups: np.ndarray, vectors: np.ndarray, count: int) -> np.ndarray:
    """
    Adds up the vectors of each group.

    Args:
        groups: The group of each vector.
        vectors: The vectors, shape (N, 3).
        count: How many groups there are.

    Returns:
        One for each group, shape (count, 3).

    """
    return np.column_stack(
        [
            np.bincount(groups, weights=vectors[:, axis], minlength=count)
            for axis in range(3)
        ],
    )


# ----------------------------------------------------------------------------------------------------------------------
def _normalised(vectors: np.ndarray) -> np.ndarray:
    """
    Makes vectors one long.

    Args:
        vectors: The vectors, shape (N, 3).

    Returns:
        The vectors, where one with no length stays so.

    """
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, lengths, out=np.zeros_like(vectors), where=lengths > 0.0)


# ----------------------------------------------------------------------------------------------------------------------
def _middle(values: np.ndarray, weights: np.ndarray) -> float:
    """
    Finds the value which half of the weight is below.

    Args:
        values: The values.
        weights: How much each counts.

    Returns:
        The value, or 0 if there are none.

    """
    if not len(values):
        return 0.0
    order = np.argsort(values)
    totals = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(totals, totals[-1] * 0.5)])


# ----------------------------------------------------------------------------------------------------------------------
def _picked(samples: Any, which: np.ndarray) -> Any:
    """
    Keeps some of the points of Samples.

    Args:
        samples: The Samples.
        which: Whether to keep each point.

    Returns:
        The Samples of those.

    """
    return type(samples)(*[
        column[which]
        for column in samples
    ])

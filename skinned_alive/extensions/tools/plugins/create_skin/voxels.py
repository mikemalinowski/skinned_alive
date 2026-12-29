"""
Fills a grid of cells with a mesh, and measures distances through it.
"""
from collections.abc import Callable, Iterator

import numpy as np

EMPTY = 0
SURFACE = 1
INSIDE = 2

# -- About how many samples or cells are worked on at once
BLOCK_SIZE = 2_000_000

# -- While distances are measured, a cell which is not reached yet, and one which can not be
UNSEEN = -1
BLOCKED = -2


# ----------------------------------------------------------------------------------------------------------------------
class VoxelGrid:
    """
    Cubic cells, which are empty, on the surface of a mesh or inside it. There are always
    empty ones all the way round.
    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, origin: np.ndarray, cell_size: float, counts: np.ndarray):
        """
        Creates a grid where every cell is empty.

        Args:
            origin: The world position of its lowest corner.
            cell_size: How large each cell is.
            counts: How many cells there are along each axis.

        """
        self.origin = origin
        self.cell_size = cell_size
        self.states = np.zeros(tuple(counts), dtype=np.uint8)

    # ------------------------------------------------------------------------------------------------------------------
    def cells_at(self, points: np.ndarray) -> np.ndarray:
        """
        Finds which cells some points are in.

        Args:
            points: The world positions, shape (P, 3).

        Returns:
            The index of each in the flattened grid. A point outside it gives a cell at
            the edge, which is empty.

        """
        cells = np.floor((points - self.origin) / self.cell_size).astype(np.int64)
        cells = np.clip(cells, 0, np.array(self.states.shape) - 1)
        return np.ravel_multi_index(tuple(cells.T), self.states.shape)

    # ------------------------------------------------------------------------------------------------------------------
    def cells_between(self, first: np.ndarray, second: np.ndarray) -> np.ndarray:
        """
        Finds the cells to go through from some cells to others which only touch them at
        an edge or a corner, so that every step shares a face.

        Args:
            first: Indices in the flattened grid.
            second: As many again, each at most one cell away along each axis.

        Returns:
            The indices, where one may come more than once.

        """
        differs = first != second
        first = np.column_stack(np.unravel_index(first[differs], self.states.shape))
        second = np.column_stack(np.unravel_index(second[differs], self.states.shape))
        across = np.column_stack([second[:, 0], first[:, 1:]])
        along = np.column_stack([second[:, :2], first[:, 2]])
        return np.ravel_multi_index(tuple(np.concatenate([across, along]).T), self.states.shape)

    # ------------------------------------------------------------------------------------------------------------------
    def centres(self, cells: np.ndarray) -> np.ndarray:
        """
        Gives the middle of some cells.

        Args:
            cells: Their indices in the flattened grid.

        Returns:
            The world positions, shape (N, 3).

        """
        indices = np.column_stack(np.unravel_index(cells, self.states.shape))
        return self.origin + (indices + 0.5) * self.cell_size


# ----------------------------------------------------------------------------------------------------------------------
def build_grid(
    positions: np.ndarray,
    triangles: np.ndarray,
    resolution: int,
    report: Callable[[float], None],
) -> VoxelGrid:
    """
    Fills a grid with a mesh.

    Args:
        positions: Where its vertices are, which must not all be in one place.
        triangles: Its triangles, wound to face outwards.
        resolution: How many cells are along its longest side.
        report: Called with how much is done, from 0 to 1. It raises to stop.

    Returns:
        The grid.

    """
    low, high = positions.min(axis=0), positions.max(axis=0)
    cell_size = float((high - low).max()) / resolution
    grid = VoxelGrid(
        origin=low - cell_size,
        cell_size=cell_size,
        counts=np.floor((high - low) / cell_size).astype(np.int64) + 3,
    )

    cells, normals, weights = _surface_cells(
        grid=grid,
        corners=positions[triangles],
        report=lambda done: report(done * 0.5),
    )

    votes = np.zeros(grid.states.shape, dtype=np.uint8)
    for axis in range(3):
        # -- Which way the surface in each cell faces along this axis. One which is seen
        # -- edge on, or which has both sides in it, says nothing.
        facing = np.zeros(grid.states.shape, dtype=np.int8)
        says_something = np.abs(normals[:, axis]) > 0.1 * weights
        facing.reshape(-1)[cells[says_something]] = np.sign(normals[says_something, axis])
        _vote(
            facing=np.moveaxis(facing, axis, 2),
            votes=np.moveaxis(votes, axis, 2),
            report=lambda done, axis=axis: report(0.5 + (axis + done) / 6.0),
        )

    grid.states[(votes >= 2) & (grid.states == EMPTY)] = INSIDE
    return grid


# ----------------------------------------------------------------------------------------------------------------------
def distances_inside(
    grid: VoxelGrid,
    points: np.ndarray,
    segments: list[np.ndarray],
    report: Callable[[float], None],
) -> np.ndarray:
    """
    Measures how far points are from each joint, going only through cells which are not
    empty.

    Args:
        grid: The grid.
        points: The points, shape (P, 3).
        segments: The lines of each joint, whose first point is its head.
        report: Called with how much is done, from 0 to 1. It raises to stop.

    Returns:
        The distances, shape (P, number of joints), which are infinite where a joint does
        not reach.

    """
    states = grid.states.reshape(-1)
    filled = np.flatnonzero(states)
    is_filled = states != EMPTY
    template = np.where(is_filled, np.int32(UNSEEN), np.int32(BLOCKED))
    point_cells = grid.cells_at(points=points)
    to_centres = np.linalg.norm(points - grid.centres(cells=point_cells), axis=1)

    # -- The cells which share a face with one, in the flattened grid
    _, across, along = grid.states.shape
    neighbours = np.array([1, -1, along, -along, across * along, -across * along], dtype=np.int64)

    distances = np.full((len(points), len(segments)), np.inf, dtype=np.float32)
    for column, lines in enumerate(segments):
        starts = np.unique(grid.cells_at(points=_along_lines(lines=lines, spacing=grid.cell_size * 0.5)))
        starts = starts[is_filled[starts]]
        if not len(starts):
            offsets = grid.centres(cells=filled) - lines[0, 0]
            starts = filled[[np.argmin(np.einsum("ij,ij->i", offsets, offsets))]]

        steps = _flood(
            steps=template.copy(),
            starts=starts,
            neighbours=neighbours,
            report=lambda: report(column / len(segments)),
        )[point_cells]
        reached = steps >= 0
        distances[reached, column] = steps[reached] * grid.cell_size + to_centres[reached]
        report((column + 1) / len(segments))
    return distances


# ----------------------------------------------------------------------------------------------------------------------
def _surface_cells(
    grid: VoxelGrid,
    corners: np.ndarray,
    report: Callable[[float], None],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Marks the cells which triangles go through, by sampling them no more than half a cell
    apart. Those between samples are marked too, as a sheet which slopes would otherwise
    be in strips which only touch at their edges, and distances could not go across it.

    Args:
        grid: The grid.
        corners: The corners of each triangle, shape (T, 3, 3).
        report: Called with how much is done. It raises to stop.

    Returns:
        The cells with samples in, each given once, the sum of the normals in each by their
        area, and the sum of the areas.

    """
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    edges = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2)
    counts = np.maximum(np.ceil(edges.max(axis=1, initial=0.0) / (grid.cell_size * 0.5)), 1).astype(np.int64)

    states = grid.states.reshape(-1)
    found = []
    order = np.argsort(counts, kind="stable")
    done = 0
    for group in np.split(order, np.flatnonzero(np.diff(counts[order])) + 1):
        if not len(group):
            continue
        lattice, steps = _lattice(count=int(counts[group[0]]))
        size = max(BLOCK_SIZE // len(lattice), 1)
        for start in range(0, len(group), size):
            block = group[start:start + size]
            samples = np.einsum("sc,tcd->tsd", lattice, corners[block]).reshape(-1, 3)
            each = np.repeat(normals[block] / len(lattice), len(lattice), axis=0)
            cells = grid.cells_at(points=samples)
            states[cells] = SURFACE
            by_triangle = cells.reshape(len(block), -1)
            states[grid.cells_between(first=by_triangle[:, steps[0]], second=by_triangle[:, steps[1]])] = SURFACE
            found.append(
                _summed(
                    cells=cells,
                    values=np.column_stack([each, np.linalg.norm(each, axis=1)]),
                ),
            )
            done += len(block)
            report(done / len(corners))

    cells, sums = _summed(
        cells=np.concatenate([
            cells
            for cells, _ in found
        ]),
        values=np.concatenate([
            sums
            for _, sums in found
        ]),
    )
    return cells, sums[:, :3], sums[:, 3]


# ----------------------------------------------------------------------------------------------------------------------
def _summed(cells: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Adds up what is in the same cell.

    Args:
        cells: A cell for each row, where one may come more than once.
        values: The rows.

    Returns:
        The cells, each given once, and one row for each.

    """
    unique, indices = np.unique(cells, return_inverse=True)
    return unique, np.column_stack(
        [
            np.bincount(indices, weights=column, minlength=len(unique))
            for column in values.T
        ],
    )


# ----------------------------------------------------------------------------------------------------------------------
def _lattice(count: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Spreads samples evenly over a triangle, with its corners among them.

    Args:
        count: How many steps there are along each edge.

    Returns:
        How much of each corner each sample has, shape (S, 3), and the pairs of samples
        which are one step apart along two of the edges, shape (2, N).

    """
    first, second = np.indices((count + 1, count + 1)).reshape(2, -1)
    is_within = first + second <= count
    first, second = first[is_within], second[is_within]

    numbers = np.zeros((count + 1, count + 1), dtype=np.int64)
    numbers[first, second] = np.arange(len(first))
    has_next = first + second < count
    starts = numbers[first[has_next], second[has_next]]
    steps = np.stack(
        [
            np.concatenate([starts, starts]),
            np.concatenate(
                [
                    numbers[first[has_next] + 1, second[has_next]],
                    numbers[first[has_next], second[has_next] + 1],
                ],
            ),
        ],
    )
    return np.column_stack([count - first - second, first, second]) / count, steps


# ----------------------------------------------------------------------------------------------------------------------
def _vote(facing: np.ndarray, votes: np.ndarray, report: Callable[[float], None]) -> None:
    """
    Looks both ways along one axis from every cell to the nearest surface, and votes for
    the cell being inside if that is seen from behind.

    Args:
        facing: 1 where the surface faces up the axis, -1 where it faces down it and 0
            where there is none. The axis is the last one.
        votes: The votes, which are added to.
        report: Called with how much is done. It raises to stop.

    """
    places = np.arange(facing.shape[2], dtype=np.int32)
    size = max(BLOCK_SIZE // max(facing.shape[1] * facing.shape[2], 1), 1)
    for start in range(0, len(facing), size):
        block = facing[start:start + size]
        is_surface = block != 0
        far = 2 * len(places)

        # -- The last surface up to each cell, and the next one from it
        below = np.maximum.accumulate(np.where(is_surface, places, -far), axis=2)
        above = np.minimum.accumulate(np.where(is_surface, places, far)[:, :, ::-1], axis=2)[:, :, ::-1]
        to_below, to_above = places - below, above - places
        faces_down = np.take_along_axis(block, np.maximum(below, 0), axis=2) < 0
        faces_up = np.take_along_axis(block, np.minimum(above, len(places) - 1), axis=2) > 0
        votes[start:start + size] += (
            (faces_down & (below >= 0) & (to_below <= to_above))
            | (faces_up & (above < len(places)) & (to_above <= to_below))
        )
        report(min((start + size) / len(facing), 1.0))


# ----------------------------------------------------------------------------------------------------------------------
def _along_lines(lines: np.ndarray, spacing: float) -> np.ndarray:
    """
    Gives points along some lines, with both ends of each among them.

    Args:
        lines: The lines, shape (N, 2, 3).
        spacing: The furthest apart they may be.

    Returns:
        The points, shape (P, 3).

    """
    return np.concatenate(
        [
            np.linspace(start, end, int(np.ceil(np.linalg.norm(end - start) / spacing)) + 1)
            for start, end in lines
        ],
    )


# ----------------------------------------------------------------------------------------------------------------------
def _flood(
    steps: np.ndarray,
    starts: np.ndarray,
    neighbours: np.ndarray,
    report: Callable[[], None],
) -> np.ndarray:
    """
    Spreads out from some cells, breadth first.

    Args:
        steps: UNSEEN or BLOCKED for each cell, which is changed.
        starts: The cells to start from.
        neighbours: What to add to a cell to give each of those beside it.
        report: Called now and then. It raises to stop.

    Returns:
        How many steps away each cell is, which is still UNSEEN where it was not reached.

    """
    steps[starts] = 0
    for count, edge in enumerate(_edges(steps=steps, starts=starts, neighbours=neighbours), start=1):
        steps[edge] = count
        if count % 32 == 0:
            report()
    return steps


# ----------------------------------------------------------------------------------------------------------------------
def _edges(steps: np.ndarray, starts: np.ndarray, neighbours: np.ndarray) -> Iterator[np.ndarray]:
    """
    Gives the cells which are reached at each step of a flood.

    Args:
        steps: What is known so far. Whoever asks writes to it between steps.
        starts: The cells to start from.
        neighbours: What to add to a cell to give each of those beside it.

    Yields:
        The cells, each given once.

    """
    edge = starts
    while True:
        beside = (edge[:, np.newaxis] + neighbours).ravel()
        beside = beside[steps[beside] == UNSEEN]
        if not len(beside):
            return

        # -- One reached from several sides keeps only the last to write its own number,
        # -- which is quicker than sorting them
        numbers = np.arange(len(beside), dtype=np.int32)
        steps[beside] = numbers
        edge = beside[steps[beside] == numbers]
        yield edge
